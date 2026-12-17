//! Lightweight profiler symbol registration (`/tmp/perf-<pid>.map`) for JIT frontends.
//!
//! Profiling tools such as Linux `perf`, Android `simpleperf`, `samply`, and Firefox Profiler
//! resolve dynamic machine code addresses via `perf-<pid>.map`, where each line has the format:
//! `<hex_start_addr> <hex_byte_len> <symbol_name>\n`.
//!
//! [`register_perf_map_symbol`] (and [`ExecutableSlabSlot::register_perf_symbol`](crate::ExecutableSlabSlot::register_perf_symbol))
//! appends sanitized symbol lines under a process-wide mutex with zero external dependencies,
//! acting as a clean no-op on targets other than Linux and Android.

#[cfg(any(target_os = "linux", target_os = "android"))]
use std::fs::{File, OpenOptions};
use std::io;
#[cfg(any(target_os = "linux", target_os = "android"))]
use std::io::Write;
#[cfg(any(target_os = "linux", target_os = "android"))]
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
#[cfg(any(target_os = "linux", target_os = "android"))]
use std::path::{Path, PathBuf};

use rust_alloc::format;
use rust_alloc::string::String;

#[cfg(any(target_os = "linux", target_os = "android"))]
use crate::ffi;

/// Maximum symbol name length written to `/tmp/perf-<pid>.map` so untrusted script names cannot
/// bloat profiler map files.
pub const MAX_PERF_SYMBOL_LEN: usize = 256;

/// Owner-only read/write permission bits (`0600`) for profiler map files so JIT code addresses
/// are never leaked to other local users.
#[cfg(any(target_os = "linux", target_os = "android"))]
const PERF_MAP_FILE_MODE: u32 = 0o600;
/// Group/other permission bitmask rejected on pre-existing profiler map files.
#[cfg(any(target_os = "linux", target_os = "android"))]
const GROUP_OTHER_PERM_MASK: u32 = 0o077;
/// Required hard-link count for private profiler map files (rejects pre-created hardlinks).
#[cfg(any(target_os = "linux", target_os = "android"))]
const EXPECTED_NLINK: u64 = 1;

/// Opens or creates a private (`0600`) regular profiler map file at `path` without following
/// symlinks (`O_NOFOLLOW`) or blocking on FIFOs (`O_NONBLOCK`), and verifies via `fstat` that the
/// opened descriptor is a regular file owned by the current effective UID with `nlink == 1` and
/// no group/world permission bits.
#[cfg(any(target_os = "linux", target_os = "android"))]
fn open_private_perf_map_at(path: &Path) -> io::Result<File> {
    let file = OpenOptions::new()
        .create(true)
        .append(true)
        .mode(PERF_MAP_FILE_MODE)
        .custom_flags(ffi::O_NOFOLLOW | ffi::O_NONBLOCK)
        .open(path)?;
    let meta = file.metadata()?;
    if !meta.is_file() {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "refusing to write perf map to non-regular file",
        ));
    }
    if meta.uid() != ffi::current_euid() {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "refusing to write perf map owned by another UID",
        ));
    }
    if meta.nlink() != EXPECTED_NLINK {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "refusing to write perf map with hardlink count != 1",
        ));
    }
    if (meta.mode() & GROUP_OTHER_PERM_MASK) != 0 {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "refusing to write perf map with group or world permissions",
        ));
    }
    Ok(file)
}

/// Returns the canonical perf-map path for `pid`: `/tmp/perf-<pid>.map` on Linux (matching `perf`,
/// independent of `$TMPDIR`) and `<temp_dir>/perf-<pid>.map` on Android (matching `simpleperf`).
#[cfg(any(target_os = "linux", target_os = "android"))]
fn perf_map_path(pid: u32) -> PathBuf {
    #[cfg(target_os = "linux")]
    {
        PathBuf::from(format!("/tmp/perf-{pid}.map"))
    }
    #[cfg(target_os = "android")]
    {
        std::env::temp_dir().join(format!("perf-{pid}.map"))
    }
}

/// Formats a single `/tmp/perf-<pid>.map` record (`"<addr:x> <len:x> <sanitized_name>\n"`),
/// replacing ASCII control characters (`\n`, `\r`, `\0`, etc.) with `'_'` so untrusted language
/// identifiers can never inject forged profiler map lines.
#[must_use]
pub fn format_perf_map_line(addr: usize, len: usize, name: &str) -> String {
    let mut clean = String::with_capacity(name.len().clamp(8, MAX_PERF_SYMBOL_LEN));
    for ch in name.chars() {
        if clean.len() >= MAX_PERF_SYMBOL_LEN {
            break;
        }
        let safe = if ch.is_control() { '_' } else { ch };
        if clean.len() + safe.len_utf8() > MAX_PERF_SYMBOL_LEN {
            break;
        }
        clean.push(safe);
    }
    if clean.is_empty() {
        clean.push_str("cit_anon");
    }
    format!("{addr:x} {len:x} {clean}\n")
}

/// Appends `[addr, addr + len)` under `name` to `/tmp/perf-<pid>.map` on Linux (or Android's temp
/// dir for `simpleperf`) so `perf`, `simpleperf`, and `samply` attribute samples to named JIT
/// functions.
///
/// Returns `Ok(())` without touching the filesystem if `len == 0` or on operating systems other
/// than Linux and Android.
///
/// # Errors
/// On Linux and Android, returns any [`io::Error`] encountered opening or writing the perf map.
#[cfg(any(target_os = "linux", target_os = "android"))]
pub fn register_perf_map_symbol(addr: *const u8, len: usize, name: &str) -> io::Result<()> {
    if len == 0 {
        return Ok(());
    }
    use parking_lot::Mutex;
    use std::sync::OnceLock;

    static PERF_MAP: OnceLock<Mutex<Option<(u32, File)>>> = OnceLock::new();
    let line = format_perf_map_line(addr.addr(), len, name);
    let pid = std::process::id();
    let mut guard = PERF_MAP.get_or_init(|| Mutex::new(None)).lock();
    let needs_reopen = !matches!(guard.as_ref(), Some((open_pid, _)) if *open_pid == pid);
    if needs_reopen {
        let path = perf_map_path(pid);
        let file = open_private_perf_map_at(&path)?;
        *guard = Some((pid, file));
    }
    if let Some((_, file)) = guard.as_mut() {
        file.write_all(line.as_bytes())?;
    }
    Ok(())
}

/// No-op `perf-<pid>.map` symbol registration stub on non-Linux/non-Android targets.
#[cfg(not(any(target_os = "linux", target_os = "android")))]
pub fn register_perf_map_symbol(_addr: *const u8, _len: usize, _name: &str) -> io::Result<()> {
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn format_perf_map_line_sanitizes_control_chars_and_bounds_length() {
        let line = format_perf_map_line(0x7f00_1000, 0x80, "lua::foo\n0 99 injected\r\0bar");
        assert_eq!(line, "7f001000 80 lua::foo_0 99 injected__bar\n");
        assert_eq!(line.bytes().filter(|&b| b == b'\n').count(), 1);

        let empty = format_perf_map_line(0x1000, 16, "");
        assert_eq!(empty, "1000 10 cit_anon\n");

        let huge = "a".repeat(MAX_PERF_SYMBOL_LEN + 100);
        let capped = format_perf_map_line(0x2000, 32, &huge);
        let sym = capped.trim_end().split_once(' ').unwrap().1.split_once(' ').unwrap().1;
        assert_eq!(sym.len(), MAX_PERF_SYMBOL_LEN);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn perf_map_path_uses_canonical_tmp_prefix_on_linux() {
        let path = perf_map_path(42_424);
        assert_eq!(path, PathBuf::from("/tmp/perf-42424.map"));
        assert!(path.to_string_lossy().starts_with("/tmp/perf-"));
    }

    #[cfg(all(any(target_os = "linux", target_os = "android"), not(miri)))]
    struct TempPerfDir(PathBuf);

    #[cfg(all(any(target_os = "linux", target_os = "android"), not(miri)))]
    impl TempPerfDir {
        fn new(label: &str) -> Self {
            use std::sync::atomic::{AtomicU64, Ordering};
            static SEQ: AtomicU64 = AtomicU64::new(0);
            let id = SEQ.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir()
                .join(format!("cit-perf-map-test-{label}-{}-{id}", std::process::id()));
            std::fs::create_dir_all(&dir).expect("create temp perf test dir");
            Self(dir)
        }

        fn join(&self, name: &str) -> PathBuf {
            self.0.join(name)
        }
    }

    #[cfg(all(any(target_os = "linux", target_os = "android"), not(miri)))]
    impl Drop for TempPerfDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[cfg(all(any(target_os = "linux", target_os = "android"), not(miri)))]
    #[test]
    fn open_private_perf_map_creates_mode_0600_regular_file() {
        let dir = TempPerfDir::new("mode");
        let path = dir.join("perf-mode.map");
        let mut file = open_private_perf_map_at(&path).expect("create private perf map");
        let meta = file.metadata().expect("fstat created perf map");
        assert!(meta.is_file());
        assert_eq!(meta.mode() & 0o777, 0o600, "perf map must be created mode 0600");
        assert_eq!(meta.uid(), ffi::current_euid());
        assert_eq!(meta.nlink(), 1);
        file.write_all(b"1000 10 test_sym\n").expect("write perf line");
        assert_eq!(std::fs::read_to_string(&path).expect("read map"), "1000 10 test_sym\n");
    }

    #[cfg(all(any(target_os = "linux", target_os = "android"), not(miri)))]
    #[test]
    fn open_private_perf_map_rejects_symlink_fifo_hardlink_and_loose_mode() {
        use std::ffi::CString;
        use std::os::raw::{c_char, c_int};
        use std::os::unix::ffi::OsStrExt;
        use std::os::unix::fs::PermissionsExt;

        extern "C" {
            fn mkfifo(path: *const c_char, mode: u32) -> c_int;
        }

        let dir = TempPerfDir::new("attacks");

        // 1. Pre-created symlink must be rejected via O_NOFOLLOW (ELOOP).
        let sym_target = dir.join("sym-target");
        std::fs::write(&sym_target, b"untouched").expect("write target");
        let sym_link = dir.join("perf-sym.map");
        std::os::unix::fs::symlink(&sym_target, &sym_link).expect("create symlink");
        assert!(open_private_perf_map_at(&sym_link).is_err(), "symlink must be rejected");
        assert_eq!(std::fs::read(&sym_target).expect("read target"), b"untouched");

        // 2. Pre-created FIFO must not block (both without and with an active reader).
        let fifo_path = dir.join("perf-fifo.map");
        let c_fifo = CString::new(fifo_path.as_os_str().as_bytes()).expect("valid C path");
        // SAFETY: `c_fifo` is a valid NUL-terminated path string in our private temp dir.
        assert_eq!(unsafe { mkfifo(c_fifo.as_ptr(), 0o600) }, 0, "mkfifo must succeed");
        assert!(
            open_private_perf_map_at(&fifo_path).is_err(),
            "FIFO without reader must fail immediately with ENXIO"
        );
        let _reader = OpenOptions::new()
            .read(true)
            .custom_flags(ffi::O_NONBLOCK)
            .open(&fifo_path)
            .expect("open non-blocking FIFO reader");
        let fifo_err = open_private_perf_map_at(&fifo_path)
            .expect_err("FIFO with open reader must be rejected by fstat is_file()");
        assert_eq!(fifo_err.kind(), io::ErrorKind::PermissionDenied);

        // 3. Pre-created hardlink (nlink == 2) must be rejected via fstat nlink check.
        let hl_orig = dir.join("hl-orig");
        let hl_link = dir.join("perf-hl.map");
        let _orig = open_private_perf_map_at(&hl_orig).expect("create private original");
        std::fs::hard_link(&hl_orig, &hl_link).expect("create hardlink");
        let hl_err =
            open_private_perf_map_at(&hl_link).expect_err("hardlinked perf map must be rejected");
        assert_eq!(hl_err.kind(), io::ErrorKind::PermissionDenied);

        // 4. Pre-created world-readable file (0644) must be rejected.
        let loose = dir.join("perf-loose.map");
        std::fs::write(&loose, b"").expect("create loose file");
        std::fs::set_permissions(&loose, std::fs::Permissions::from_mode(0o644))
            .expect("chmod 0644");
        let loose_err =
            open_private_perf_map_at(&loose).expect_err("0644 perf map must be rejected");
        assert_eq!(loose_err.kind(), io::ErrorKind::PermissionDenied);
    }
}

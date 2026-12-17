//! Dirfd-pinned, symlink-free scoped filesystem helpers for `IoStorage::ScopedDir`.
//!
//! Eliminates check-then-use path TOCTOU races on Linux/Android by anchoring all operations on an
//! `OwnedFd` opened for the configured root directory and resolving paths via
//! `openat2(RESOLVE_BENEATH | RESOLVE_NO_SYMLINKS)` (with component-by-component
//! `openat(..., O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC)` fallback on `ENOSYS` or Android),
//! `unlinkat`, and `renameat`.

#[cfg(all(
    not(target_family = "wasm"),
    not(all(
        any(target_os = "linux", target_os = "android"),
        any(
            target_arch = "x86_64",
            target_arch = "x86",
            target_arch = "aarch64",
            target_arch = "arm",
            target_arch = "riscv64",
            target_arch = "powerpc",
            target_arch = "powerpc64",
            target_arch = "s390x"
        )
    ))
))]
use std::path::Component;
#[cfg(not(target_family = "wasm"))]
use std::path::{Path, PathBuf};
#[cfg(all(
    any(target_os = "linux", target_os = "android"),
    any(
        target_arch = "x86_64",
        target_arch = "x86",
        target_arch = "aarch64",
        target_arch = "arm",
        target_arch = "riscv64",
        target_arch = "powerpc",
        target_arch = "powerpc64",
        target_arch = "s390x"
    )
))]
use std::sync::Arc;

#[cfg(not(target_family = "wasm"))]
use super::{ParsedMode, ERRNO_EACCES, ERRNO_EINVAL, ERRNO_EIO, ERRNO_ENOENT};

/// Linux/Android `O_NOFOLLOW` matches `cit/src/ffi/std_os.rs`: `0o100_000` (`0x8000`) on ARM/ARM64/PPC
/// where `0x10000` is `O_DIRECT`, and `0o400_000` (`0x20000`) on `asm-generic` arches (`x86_64`,
/// `x86`, `riscv64`, `s390x`).
#[cfg(all(
    any(target_os = "linux", target_os = "android"),
    any(
        target_arch = "aarch64",
        target_arch = "arm",
        target_arch = "powerpc",
        target_arch = "powerpc64"
    )
))]
pub(super) const O_NOFOLLOW_FLAG: i32 = 0o100_000;
#[cfg(any(
    all(
        any(target_os = "linux", target_os = "android"),
        not(any(
            target_arch = "aarch64",
            target_arch = "arm",
            target_arch = "powerpc",
            target_arch = "powerpc64"
        ))
    ),
    target_os = "illumos",
    target_os = "solaris"
))]
pub(super) const O_NOFOLLOW_FLAG: i32 = 0o400_000;
#[cfg(any(
    target_os = "macos",
    target_os = "ios",
    target_os = "freebsd",
    target_os = "openbsd",
    target_os = "netbsd",
    target_os = "dragonfly"
))]
pub(super) const O_NOFOLLOW_FLAG: i32 = 0x0000_0100;

/// True when this target uses dirfd-pinned Linux/Android `openat2`/`openat`/`unlinkat`/`renameat`.
#[cfg(all(
    test,
    any(target_os = "linux", target_os = "android"),
    any(
        target_arch = "x86_64",
        target_arch = "x86",
        target_arch = "aarch64",
        target_arch = "arm",
        target_arch = "riscv64",
        target_arch = "powerpc",
        target_arch = "powerpc64",
        target_arch = "s390x"
    )
))]
pub(super) const HAS_DIRFD_SCOPED_FS: bool = true;

#[cfg(all(
    any(target_os = "linux", target_os = "android"),
    any(
        target_arch = "x86_64",
        target_arch = "x86",
        target_arch = "aarch64",
        target_arch = "arm",
        target_arch = "riscv64",
        target_arch = "powerpc",
        target_arch = "powerpc64",
        target_arch = "s390x"
    )
))]
mod linux_dirfd {
    use std::ffi::{CString, OsStr};
    use std::fs::{File, OpenOptions};
    use std::io;
    use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
    use std::os::unix::ffi::OsStrExt;
    use std::os::unix::fs::OpenOptionsExt;
    use std::path::{Component, Path, PathBuf};
    use std::sync::Arc;

    use super::{ParsedMode, ERRNO_EACCES, ERRNO_EINVAL, ERRNO_EIO, ERRNO_ENOENT, O_NOFOLLOW_FLAG};

    const O_RDONLY: i32 = 0;
    const O_WRONLY: i32 = 1;
    const O_RDWR: i32 = 2;
    const O_CREAT: i32 = 0o100;
    const O_EXCL: i32 = 0o200;
    const O_TRUNC: i32 = 0o1000;
    const O_APPEND: i32 = 0o2000;
    const O_NONBLOCK: i32 = 0o4000;
    const O_CLOEXEC: i32 = 0o2_000_000;
    #[cfg(any(
        target_arch = "aarch64",
        target_arch = "arm",
        target_arch = "powerpc",
        target_arch = "powerpc64"
    ))]
    const O_DIRECTORY: i32 = 0o40_000;
    #[cfg(not(any(
        target_arch = "aarch64",
        target_arch = "arm",
        target_arch = "powerpc",
        target_arch = "powerpc64"
    )))]
    const O_DIRECTORY: i32 = 0o200_000;

    const FILE_MODE_DEFAULT: u32 = 0o666;
    const FILE_MODE_PRIVATE: u32 = 0o600;
    const ERRNO_ALREADY_EXISTS: i32 = 17;
    const ERRNO_ELOOP: i32 = 40;

    #[cfg(target_os = "linux")]
    const SYS_OPENAT2: core::ffi::c_long = 437;
    #[cfg(target_os = "linux")]
    const RESOLVE_NO_SYMLINKS: u64 = 0x04;
    #[cfg(target_os = "linux")]
    const RESOLVE_BENEATH: u64 = 0x08;
    #[cfg(target_os = "linux")]
    const ERRNO_EPERM: i32 = 1;
    #[cfg(target_os = "linux")]
    const ERRNO_ENOSYS: i32 = 38;

    #[cfg(target_os = "linux")]
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct OpenHow {
        flags: u64,
        mode: u64,
        resolve: u64,
    }

    extern "C" {
        fn openat(dirfd: i32, pathname: *const core::ffi::c_char, flags: i32, ...) -> i32;
        fn unlinkat(dirfd: i32, pathname: *const core::ffi::c_char, flags: i32) -> i32;
        fn renameat(
            olddirfd: i32,
            oldpath: *const core::ffi::c_char,
            newdirfd: i32,
            newpath: *const core::ffi::c_char,
        ) -> i32;
        #[cfg(target_os = "linux")]
        fn syscall(num: core::ffi::c_long, ...) -> core::ffi::c_long;
    }

    pub(super) fn open_root_dirfd(canon_root: &Path) -> io::Result<Arc<OwnedFd>> {
        let mut opts = OpenOptions::new();
        opts.read(true).custom_flags(O_DIRECTORY | O_NOFOLLOW_FLAG | O_CLOEXEC);
        opts.open(canon_root).map(|file| Arc::new(OwnedFd::from(file)))
    }

    fn os_err_pair(raw: &str, err: io::Error, fallback: i64) -> (String, i64) {
        let errno = err.raw_os_error().map_or(fallback, i64::from);
        (format!("{raw}: {err}"), errno)
    }

    fn split_relative_components(
        canon_root: &Path,
        raw: &str,
    ) -> Result<(Vec<CString>, CString), (String, i64)> {
        if raw.is_empty() || raw.bytes().any(|b| b == 0) {
            return Err((String::from("No such file or directory"), ERRNO_ENOENT));
        }
        let input = Path::new(raw);
        let rel_target: PathBuf = if input.is_absolute() {
            input
                .strip_prefix(canon_root)
                .map_err(|_| (format!("{raw}: Permission denied"), ERRNO_EACCES))?
                .to_path_buf()
        } else {
            input.to_path_buf()
        };
        let mut parts: Vec<CString> = Vec::new();
        for comp in rel_target.components() {
            match comp {
                Component::CurDir => {}
                Component::Normal(seg) => parts.push(cstr_from_os(seg, raw)?),
                Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                    return Err((format!("{raw}: Permission denied"), ERRNO_EACCES));
                }
            }
        }
        let Some(leaf) = parts.pop() else {
            return Err((format!("{raw}: Is a directory"), ERRNO_EINVAL));
        };
        Ok((parts, leaf))
    }

    fn cstr_from_os(seg: &OsStr, raw: &str) -> Result<CString, (String, i64)> {
        CString::new(seg.as_bytes()).map_err(|_| (format!("{raw}: Invalid argument"), ERRNO_EINVAL))
    }

    fn join_cstr_rel(
        parents: &[CString],
        leaf: Option<&CString>,
    ) -> Result<CString, (String, i64)> {
        let mut joined: Vec<u8> = Vec::new();
        for part in parents {
            if !joined.is_empty() {
                joined.push(b'/');
            }
            joined.extend_from_slice(part.as_bytes());
        }
        if let Some(name) = leaf {
            if !joined.is_empty() {
                joined.push(b'/');
            }
            joined.extend_from_slice(name.as_bytes());
        }
        CString::new(joined).map_err(|_| (String::from("Invalid argument"), ERRNO_EINVAL))
    }

    fn open_flags_for_mode(pm: ParsedMode) -> (i32, u32) {
        let mut flags = match (pm.readable, pm.writable) {
            (true, true) => O_RDWR,
            (false, true) => O_WRONLY,
            _ => O_RDONLY,
        };
        if pm.create {
            flags |= O_CREAT;
        }
        if pm.truncate {
            flags |= O_TRUNC;
        }
        if pm.append {
            flags |= O_APPEND;
        }
        flags |= O_NOFOLLOW_FLAG | O_CLOEXEC;
        let mode = if pm.create { FILE_MODE_DEFAULT } else { 0 };
        (flags, mode)
    }

    #[cfg(target_os = "linux")]
    fn try_openat2(
        root_fd: RawFd,
        rel_path: &CString,
        flags: i32,
        mode: u32,
    ) -> io::Result<Option<OwnedFd>> {
        let how = OpenHow {
            flags: u64::from(flags as u32),
            mode: u64::from(mode),
            resolve: RESOLVE_BENEATH | RESOLVE_NO_SYMLINKS,
        };
        // SAFETY: `root_fd` is a live directory fd, `rel_path` is NUL-terminated, and `how`
        // matches Linux UAPI `struct open_how` (24 bytes) for `SYS_openat2`.
        let rc = unsafe {
            syscall(
                SYS_OPENAT2,
                core::ffi::c_long::from(root_fd),
                rel_path.as_ptr(),
                (&how as *const OpenHow).cast::<core::ffi::c_void>(),
                core::mem::size_of::<OpenHow>(),
            )
        };
        if rc >= 0 {
            // SAFETY: `openat2` succeeded and returned a fresh owned file descriptor.
            return Ok(Some(unsafe { OwnedFd::from_raw_fd(rc as RawFd) }));
        }
        let err = io::Error::last_os_error();
        // Older container seccomp profiles return `EPERM` (rather than `ENOSYS`) for blocked
        // `SYS_openat2`; symlink/escape denials return `ELOOP`/`EXDEV`, never `EPERM`.
        if matches!(err.raw_os_error(), Some(ERRNO_ENOSYS | ERRNO_EPERM)) {
            return Ok(None);
        }
        Err(err)
    }

    fn walk_dirfd_componentwise(
        root_fd: RawFd,
        parents: &[CString],
    ) -> io::Result<Option<OwnedFd>> {
        let mut current: Option<OwnedFd> = None;
        for seg in parents {
            let base = current.as_ref().map_or(root_fd, AsRawFd::as_raw_fd);
            // SAFETY: `base` is a live directory fd and `seg` is a single NUL-terminated component.
            let fd = unsafe {
                openat(
                    base,
                    seg.as_ptr(),
                    O_RDONLY | O_DIRECTORY | O_NOFOLLOW_FLAG | O_CLOEXEC,
                    0u32,
                )
            };
            if fd < 0 {
                return Err(io::Error::last_os_error());
            }
            // SAFETY: `openat` returned a fresh owned directory descriptor.
            current = Some(unsafe { OwnedFd::from_raw_fd(fd) });
        }
        Ok(current)
    }

    fn open_leaf_componentwise(
        root_fd: RawFd,
        parents: &[CString],
        leaf: &CString,
        flags: i32,
        mode: u32,
    ) -> io::Result<OwnedFd> {
        let parent_guard = walk_dirfd_componentwise(root_fd, parents)?;
        let parent_fd = parent_guard.as_ref().map_or(root_fd, AsRawFd::as_raw_fd);
        // SAFETY: `parent_fd` is a live directory fd and `leaf` is a single NUL-terminated name.
        let fd = unsafe { openat(parent_fd, leaf.as_ptr(), flags, mode) };
        if fd < 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: `openat` returned a fresh owned file descriptor.
        Ok(unsafe { OwnedFd::from_raw_fd(fd) })
    }

    fn open_beneath_no_symlinks(
        root_fd: RawFd,
        parents: &[CString],
        leaf: &CString,
        flags: i32,
        mode: u32,
    ) -> io::Result<OwnedFd> {
        #[cfg(target_os = "linux")]
        {
            let rel = join_cstr_rel(parents, Some(leaf))
                .map_err(|(m, _)| io::Error::new(io::ErrorKind::InvalidInput, m))?;
            if let Some(fd) = try_openat2(root_fd, &rel, flags, mode)? {
                return Ok(fd);
            }
        }
        open_leaf_componentwise(root_fd, parents, leaf, flags, mode)
    }

    fn open_parent_dirfd(root_fd: RawFd, parents: &[CString]) -> io::Result<Option<OwnedFd>> {
        if parents.is_empty() {
            return Ok(None);
        }
        #[cfg(target_os = "linux")]
        {
            let rel = join_cstr_rel(parents, None)
                .map_err(|(m, _)| io::Error::new(io::ErrorKind::InvalidInput, m))?;
            let dir_flags = O_RDONLY | O_DIRECTORY | O_NOFOLLOW_FLAG | O_CLOEXEC;
            if let Some(fd) = try_openat2(root_fd, &rel, dir_flags, 0)? {
                return Ok(Some(fd));
            }
        }
        walk_dirfd_componentwise(root_fd, parents)
    }

    fn require_root<'a>(
        canon_root: Option<&'a Path>,
        root_fd: Option<&'a OwnedFd>,
        init_error: Option<&(String, i64)>,
        label: &str,
    ) -> Result<(&'a Path, &'a OwnedFd), (String, i64)> {
        if let (Some(root), Some(dir_fd)) = (canon_root, root_fd) {
            return Ok((root, dir_fd));
        }
        match init_error {
            Some((msg, errno)) => Err((format!("{label}: {msg}"), *errno)),
            None => Err((format!("{label}: Permission denied"), ERRNO_EACCES)),
        }
    }

    pub(super) fn open_scoped_file(
        canon_root: Option<&Path>,
        root_fd: Option<&OwnedFd>,
        init_error: Option<&(String, i64)>,
        raw: &str,
        pm: ParsedMode,
    ) -> Result<File, (String, i64)> {
        let (root, dir_fd) = require_root(canon_root, root_fd, init_error, raw)?;
        let (parents, leaf) = split_relative_components(root, raw)?;
        let (flags, mode) = open_flags_for_mode(pm);
        let owned = open_beneath_no_symlinks(dir_fd.as_raw_fd(), &parents, &leaf, flags, mode)
            .map_err(|e| os_err_pair(raw, e, ERRNO_EIO))?;
        let file = File::from(owned);
        let meta = file.metadata().map_err(|e| os_err_pair(raw, e, ERRNO_EIO))?;
        if !meta.is_file() {
            return Err((format!("{raw}: Permission denied"), ERRNO_EACCES));
        }
        Ok(file)
    }

    pub(super) fn create_scoped_tmpfile(
        canon_root: Option<&Path>,
        root_fd: Option<&OwnedFd>,
        init_error: Option<&(String, i64)>,
        name: &str,
    ) -> Result<Option<String>, String> {
        let (root, dir_fd) =
            require_root(canon_root, root_fd, init_error, "unable to generate a unique filename")
                .map_err(|(msg, _)| msg)?;
        let leaf = CString::new(name.as_bytes())
            .map_err(|e| format!("unable to generate a unique filename: {e}"))?;
        let flags = O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW_FLAG | O_CLOEXEC;
        match open_beneath_no_symlinks(dir_fd.as_raw_fd(), &[], &leaf, flags, FILE_MODE_PRIVATE) {
            Ok(_file_fd) => Ok(Some(root.join(name).to_string_lossy().into_owned())),
            Err(e) if e.raw_os_error() == Some(ERRNO_ALREADY_EXISTS) => Ok(None),
            Err(e) => Err(format!("unable to generate a unique filename: {e}")),
        }
    }

    pub(super) fn remove_scoped_file(
        canon_root: Option<&Path>,
        root_fd: Option<&OwnedFd>,
        init_error: Option<&(String, i64)>,
        raw: &str,
    ) -> Result<(), (String, i64)> {
        let (root, dir_fd) = require_root(canon_root, root_fd, init_error, raw)?;
        let (parents, leaf) = split_relative_components(root, raw)?;
        let parent_guard = open_parent_dirfd(dir_fd.as_raw_fd(), &parents)
            .map_err(|e| os_err_pair(raw, e, ERRNO_ENOENT))?;
        let parent_fd =
            parent_guard.as_ref().map_or_else(|| dir_fd.as_raw_fd(), AsRawFd::as_raw_fd);
        // Reject leaf symlinks explicitly (matching pre-dirfd `ScopedDir` semantics); `O_NONBLOCK`
        // prevents blocking on FIFOs and non-`ELOOP` errors (e.g. `EACCES` on mode-000 files) fall
        // through to `unlinkat`, which never follows a leaf symlink regardless.
        // SAFETY: `parent_fd` is a pinned directory fd inside `root_fd` and `leaf` is NUL-terminated.
        let probe_fd = unsafe {
            openat(
                parent_fd,
                leaf.as_ptr(),
                O_RDONLY | O_NOFOLLOW_FLAG | O_NONBLOCK | O_CLOEXEC,
                0u32,
            )
        };
        if probe_fd >= 0 {
            // SAFETY: `openat` returned a fresh owned descriptor; drop immediately before unlink.
            drop(unsafe { OwnedFd::from_raw_fd(probe_fd) });
        } else if io::Error::last_os_error().raw_os_error() == Some(ERRNO_ELOOP) {
            return Err((format!("{raw}: Permission denied (symlink)"), ERRNO_EACCES));
        }
        // SAFETY: `parent_fd` is a pinned directory fd inside `root_fd` and `leaf` is NUL-terminated.
        let rc = unsafe { unlinkat(parent_fd, leaf.as_ptr(), 0) };
        if rc < 0 {
            return Err(os_err_pair(raw, io::Error::last_os_error(), ERRNO_ENOENT));
        }
        Ok(())
    }

    pub(super) fn rename_scoped_file(
        canon_root: Option<&Path>,
        root_fd: Option<&OwnedFd>,
        init_error: Option<&(String, i64)>,
        old_raw: &str,
        new_raw: &str,
    ) -> Result<(), (String, i64)> {
        let (root, dir_fd) = require_root(canon_root, root_fd, init_error, old_raw)?;
        let (old_parents, old_leaf) = split_relative_components(root, old_raw)?;
        let (new_parents, new_leaf) = split_relative_components(root, new_raw)?;
        let old_parent_guard = open_parent_dirfd(dir_fd.as_raw_fd(), &old_parents)
            .map_err(|e| os_err_pair(old_raw, e, ERRNO_ENOENT))?;
        let new_parent_guard = open_parent_dirfd(dir_fd.as_raw_fd(), &new_parents)
            .map_err(|e| os_err_pair(new_raw, e, ERRNO_ENOENT))?;
        let old_pfd =
            old_parent_guard.as_ref().map_or_else(|| dir_fd.as_raw_fd(), AsRawFd::as_raw_fd);
        let new_pfd =
            new_parent_guard.as_ref().map_or_else(|| dir_fd.as_raw_fd(), AsRawFd::as_raw_fd);
        // SAFETY: both parent fds are pinned inside `root_fd` and both leaf names are NUL-terminated.
        let rc = unsafe { renameat(old_pfd, old_leaf.as_ptr(), new_pfd, new_leaf.as_ptr()) };
        if rc < 0 {
            let err = io::Error::last_os_error();
            let errno = err.raw_os_error().map_or(ERRNO_ENOENT, i64::from);
            return Err((err.to_string(), errno));
        }
        Ok(())
    }
}

#[cfg(all(
    any(target_os = "linux", target_os = "android"),
    any(
        target_arch = "x86_64",
        target_arch = "x86",
        target_arch = "aarch64",
        target_arch = "arm",
        target_arch = "riscv64",
        target_arch = "powerpc",
        target_arch = "powerpc64",
        target_arch = "s390x"
    )
))]
pub(in super::super) struct ScopedDirHandle {
    canon_root: Option<PathBuf>,
    root_fd: Option<Arc<std::os::fd::OwnedFd>>,
    init_error: Option<(String, i64)>,
}

#[cfg(all(
    not(target_family = "wasm"),
    not(all(
        any(target_os = "linux", target_os = "android"),
        any(
            target_arch = "x86_64",
            target_arch = "x86",
            target_arch = "aarch64",
            target_arch = "arm",
            target_arch = "riscv64",
            target_arch = "powerpc",
            target_arch = "powerpc64",
            target_arch = "s390x"
        )
    ))
))]
pub(in super::super) struct ScopedDirHandle {
    canon_root: Option<PathBuf>,
    init_error: Option<(String, i64)>,
}

#[cfg(not(target_family = "wasm"))]
impl core::fmt::Debug for ScopedDirHandle {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("ScopedDirHandle").field("canon_root", &self.canon_root).finish()
    }
}

#[cfg(not(target_family = "wasm"))]
impl ScopedDirHandle {
    pub(super) fn open_root(dir: &Path) -> Self {
        let (canon_root, init_error) = match std::fs::canonicalize(dir) {
            Ok(path) => (Some(path), None),
            Err(err) => {
                let errno = err.raw_os_error().map_or(ERRNO_EACCES, i64::from);
                (None, Some((err.to_string(), errno)))
            }
        };
        #[cfg(all(
            any(target_os = "linux", target_os = "android"),
            any(
                target_arch = "x86_64",
                target_arch = "x86",
                target_arch = "aarch64",
                target_arch = "arm",
                target_arch = "riscv64",
                target_arch = "powerpc",
                target_arch = "powerpc64",
                target_arch = "s390x"
            )
        ))]
        {
            let (root_fd, init_error) = match canon_root.as_deref() {
                Some(path) => match linux_dirfd::open_root_dirfd(path) {
                    Ok(fd) => (Some(fd), init_error),
                    Err(err) => {
                        let errno = err.raw_os_error().map_or(ERRNO_EACCES, i64::from);
                        (None, Some((err.to_string(), errno)))
                    }
                },
                None => (None, init_error),
            };
            Self { canon_root, root_fd, init_error }
        }
        #[cfg(not(all(
            any(target_os = "linux", target_os = "android"),
            any(
                target_arch = "x86_64",
                target_arch = "x86",
                target_arch = "aarch64",
                target_arch = "arm",
                target_arch = "riscv64",
                target_arch = "powerpc",
                target_arch = "powerpc64",
                target_arch = "s390x"
            )
        )))]
        {
            Self { canon_root, init_error }
        }
    }

    pub(super) fn open_file(
        &self,
        raw: &str,
        pm: ParsedMode,
    ) -> Result<std::fs::File, (String, i64)> {
        #[cfg(all(
            any(target_os = "linux", target_os = "android"),
            any(
                target_arch = "x86_64",
                target_arch = "x86",
                target_arch = "aarch64",
                target_arch = "arm",
                target_arch = "riscv64",
                target_arch = "powerpc",
                target_arch = "powerpc64",
                target_arch = "s390x"
            )
        ))]
        {
            linux_dirfd::open_scoped_file(
                self.canon_root.as_deref(),
                self.root_fd.as_deref(),
                self.init_error.as_ref(),
                raw,
                pm,
            )
        }
        #[cfg(not(all(
            any(target_os = "linux", target_os = "android"),
            any(
                target_arch = "x86_64",
                target_arch = "x86",
                target_arch = "aarch64",
                target_arch = "arm",
                target_arch = "riscv64",
                target_arch = "powerpc",
                target_arch = "powerpc64",
                target_arch = "s390x"
            )
        )))]
        {
            let path = resolve_scoped_path_fallback(
                self.canon_root.as_deref(),
                self.init_error.as_ref(),
                raw,
            )?;
            let mut opts = std::fs::OpenOptions::new();
            opts.read(pm.readable)
                .write(pm.writable)
                .create(pm.create)
                .truncate(pm.truncate)
                .append(pm.append);
            super::apply_open_nofollow(&mut opts);
            let file = opts.open(&path).map_err(|e| {
                (format!("{raw}: {e}"), e.raw_os_error().map_or(ERRNO_EIO, i64::from))
            })?;
            let meta = file.metadata().map_err(|e| {
                (format!("{raw}: {e}"), e.raw_os_error().map_or(ERRNO_EIO, i64::from))
            })?;
            if !meta.is_file() {
                return Err((format!("{raw}: Permission denied"), ERRNO_EACCES));
            }
            Ok(file)
        }
    }

    pub(super) fn create_tmpfile(&self, name: &str) -> Result<Option<String>, String> {
        #[cfg(all(
            any(target_os = "linux", target_os = "android"),
            any(
                target_arch = "x86_64",
                target_arch = "x86",
                target_arch = "aarch64",
                target_arch = "arm",
                target_arch = "riscv64",
                target_arch = "powerpc",
                target_arch = "powerpc64",
                target_arch = "s390x"
            )
        ))]
        {
            linux_dirfd::create_scoped_tmpfile(
                self.canon_root.as_deref(),
                self.root_fd.as_deref(),
                self.init_error.as_ref(),
                name,
            )
        }
        #[cfg(not(all(
            any(target_os = "linux", target_os = "android"),
            any(
                target_arch = "x86_64",
                target_arch = "x86",
                target_arch = "aarch64",
                target_arch = "arm",
                target_arch = "riscv64",
                target_arch = "powerpc",
                target_arch = "powerpc64",
                target_arch = "s390x"
            )
        )))]
        {
            let Some(root) = self.canon_root.as_deref() else {
                return match &self.init_error {
                    Some((msg, _)) => Err(format!("unable to generate a unique filename: {msg}")),
                    None => Err(String::from("unable to generate a unique filename")),
                };
            };
            let p = root.join(name);
            let mut opts = std::fs::OpenOptions::new();
            opts.write(true).create_new(true);
            super::apply_open_nofollow(&mut opts);
            match opts.open(&p) {
                Ok(_) => Ok(Some(p.to_string_lossy().into_owned())),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => Ok(None),
                Err(e) => Err(format!("unable to generate a unique filename: {e}")),
            }
        }
    }

    pub(super) fn remove_file(&self, raw: &str) -> Result<(), (String, i64)> {
        #[cfg(all(
            any(target_os = "linux", target_os = "android"),
            any(
                target_arch = "x86_64",
                target_arch = "x86",
                target_arch = "aarch64",
                target_arch = "arm",
                target_arch = "riscv64",
                target_arch = "powerpc",
                target_arch = "powerpc64",
                target_arch = "s390x"
            )
        ))]
        {
            linux_dirfd::remove_scoped_file(
                self.canon_root.as_deref(),
                self.root_fd.as_deref(),
                self.init_error.as_ref(),
                raw,
            )
        }
        #[cfg(not(all(
            any(target_os = "linux", target_os = "android"),
            any(
                target_arch = "x86_64",
                target_arch = "x86",
                target_arch = "aarch64",
                target_arch = "arm",
                target_arch = "riscv64",
                target_arch = "powerpc",
                target_arch = "powerpc64",
                target_arch = "s390x"
            )
        )))]
        {
            resolve_scoped_path_fallback(self.canon_root.as_deref(), self.init_error.as_ref(), raw)
                .and_then(|p| {
                    std::fs::remove_file(&p).map_err(|e| {
                        (format!("{raw}: {e}"), e.raw_os_error().map_or(ERRNO_ENOENT, i64::from))
                    })
                })
        }
    }

    pub(super) fn rename_file(&self, old_raw: &str, new_raw: &str) -> Result<(), (String, i64)> {
        #[cfg(all(
            any(target_os = "linux", target_os = "android"),
            any(
                target_arch = "x86_64",
                target_arch = "x86",
                target_arch = "aarch64",
                target_arch = "arm",
                target_arch = "riscv64",
                target_arch = "powerpc",
                target_arch = "powerpc64",
                target_arch = "s390x"
            )
        ))]
        {
            linux_dirfd::rename_scoped_file(
                self.canon_root.as_deref(),
                self.root_fd.as_deref(),
                self.init_error.as_ref(),
                old_raw,
                new_raw,
            )
        }
        #[cfg(not(all(
            any(target_os = "linux", target_os = "android"),
            any(
                target_arch = "x86_64",
                target_arch = "x86",
                target_arch = "aarch64",
                target_arch = "arm",
                target_arch = "riscv64",
                target_arch = "powerpc",
                target_arch = "powerpc64",
                target_arch = "s390x"
            )
        )))]
        {
            let p1 = resolve_scoped_path_fallback(
                self.canon_root.as_deref(),
                self.init_error.as_ref(),
                old_raw,
            );
            let p2 = resolve_scoped_path_fallback(
                self.canon_root.as_deref(),
                self.init_error.as_ref(),
                new_raw,
            );
            match (p1, p2) {
                (Ok(src), Ok(dst)) => std::fs::rename(&src, &dst)
                    .map_err(|e| (e.to_string(), e.raw_os_error().map_or(ERRNO_ENOENT, i64::from))),
                (Err(e), _) | (_, Err(e)) => Err(e),
            }
        }
    }
}

/// Non-Linux fallback path resolver rejecting `..`, escapes, Windows reserved names, and symlinks.
#[cfg(all(
    not(target_family = "wasm"),
    not(all(
        any(target_os = "linux", target_os = "android"),
        any(
            target_arch = "x86_64",
            target_arch = "x86",
            target_arch = "aarch64",
            target_arch = "arm",
            target_arch = "riscv64",
            target_arch = "powerpc",
            target_arch = "powerpc64",
            target_arch = "s390x"
        )
    ))
))]
fn resolve_scoped_path_fallback(
    canon_root: Option<&Path>,
    init_error: Option<&(String, i64)>,
    raw: &str,
) -> Result<PathBuf, (String, i64)> {
    let Some(canon_root) = canon_root else {
        return match init_error {
            Some((msg, errno)) => Err((format!("{raw}: {msg}"), *errno)),
            None => Err((format!("{raw}: Permission denied"), ERRNO_EACCES)),
        };
    };
    if raw.is_empty() || raw.bytes().any(|b| b == 0) {
        return Err((String::from("No such file or directory"), ERRNO_ENOENT));
    }
    let input = Path::new(raw);
    let rel_target = if input.is_absolute() {
        input
            .strip_prefix(canon_root)
            .map_err(|_| (format!("{raw}: Permission denied"), ERRNO_EACCES))?
            .to_path_buf()
    } else {
        input.to_path_buf()
    };
    let mut cur = canon_root.to_path_buf();
    for comp in rel_target.components() {
        match comp {
            Component::CurDir => {}
            Component::Normal(seg) => {
                #[cfg(windows)]
                if seg.to_str().is_none_or(super::is_forbidden_windows_component) {
                    return Err((format!("{raw}: Permission denied"), ERRNO_EACCES));
                }
                cur.push(seg);
                if let Ok(meta) = std::fs::symlink_metadata(&cur) {
                    if meta.file_type().is_symlink() {
                        return Err((format!("{raw}: Permission denied (symlink)"), ERRNO_EACCES));
                    }
                }
            }
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err((format!("{raw}: Permission denied"), ERRNO_EACCES));
            }
        }
    }
    if cur == canon_root {
        return Err((format!("{raw}: Is a directory"), ERRNO_EINVAL));
    }
    let parent = cur.parent().ok_or_else(|| (format!("{raw}: No such file"), ERRNO_ENOENT))?;
    let canon_parent = std::fs::canonicalize(parent)
        .map_err(|e| (format!("{raw}: {e}"), e.raw_os_error().map_or(ERRNO_ENOENT, i64::from)))?;
    if !canon_parent.starts_with(canon_root) {
        return Err((format!("{raw}: Permission denied"), ERRNO_EACCES));
    }
    let file_name =
        cur.file_name().ok_or_else(|| (format!("{raw}: Invalid argument"), ERRNO_EINVAL))?;
    Ok(canon_parent.join(file_name))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn o_nofollow_flag_matches_arch_abi_and_is_not_o_direct() {
        #[cfg(all(
            any(target_os = "linux", target_os = "android"),
            any(
                target_arch = "aarch64",
                target_arch = "arm",
                target_arch = "powerpc",
                target_arch = "powerpc64"
            )
        ))]
        {
            assert_eq!(O_NOFOLLOW_FLAG, 0o100_000);
            assert_ne!(O_NOFOLLOW_FLAG, 0x0001_0000, "must not pass O_DIRECT on ARM/ARM64/PPC");
        }
        #[cfg(all(
            any(target_os = "linux", target_os = "android"),
            not(any(
                target_arch = "aarch64",
                target_arch = "arm",
                target_arch = "powerpc",
                target_arch = "powerpc64"
            ))
        ))]
        assert_eq!(O_NOFOLLOW_FLAG, 0o400_000);
        #[cfg(all(
            any(target_os = "linux", target_os = "android"),
            any(
                target_arch = "x86_64",
                target_arch = "x86",
                target_arch = "aarch64",
                target_arch = "arm",
                target_arch = "riscv64",
                target_arch = "powerpc",
                target_arch = "powerpc64",
                target_arch = "s390x"
            )
        ))]
        const {
            assert!(HAS_DIRFD_SCOPED_FS);
        }
    }

    #[cfg(all(
        unix,
        any(target_os = "linux", target_os = "android"),
        any(
            target_arch = "x86_64",
            target_arch = "x86",
            target_arch = "aarch64",
            target_arch = "arm",
            target_arch = "riscv64",
            target_arch = "powerpc",
            target_arch = "powerpc64",
            target_arch = "s390x"
        )
    ))]
    #[test]
    fn scoped_dir_handle_blocks_symlinks_and_parent_escape_via_dirfd() {
        let base = std::env::temp_dir().join(format!(
            "cit_lua_scoped_fs_test_{}_{}",
            std::process::id(),
            line!()
        ));
        let root = base.join("root");
        let sub = root.join("sub");
        let outside = base.join("outside");
        std::fs::create_dir_all(&sub).expect("create root/sub");
        std::fs::create_dir_all(&outside).expect("create outside");
        let secret = outside.join("secret.txt");
        std::fs::write(&secret, b"topsecret").expect("write secret");
        std::fs::write(root.join("ok.txt"), b"hello").expect("write ok");
        std::os::unix::fs::symlink(&outside, root.join("link_dir")).expect("symlink dir");
        std::os::unix::fs::symlink(&secret, sub.join("link_file")).expect("symlink leaf");

        let handle = ScopedDirHandle::open_root(&root);
        assert!(handle.open_file("ok.txt", ParsedMode::READ_ONLY).is_ok());
        assert!(handle.open_file("../outside/secret.txt", ParsedMode::READ_ONLY).is_err());
        assert!(handle.open_file("link_dir/secret.txt", ParsedMode::READ_ONLY).is_err());
        assert!(handle.open_file("sub/link_file", ParsedMode::READ_ONLY).is_err());
        assert!(handle.remove_file("link_dir/secret.txt").is_err());
        assert!(handle.remove_file("sub/link_file").is_err());
        assert!(handle.rename_file("ok.txt", "link_dir/escaped.txt").is_err());
        assert!(handle.rename_file("ok.txt", "moved.txt").is_ok());
        assert!(handle.create_tmpfile("tmp_dirfd_test").expect("tmpfile").is_some());
        assert!(handle.remove_file("tmp_dirfd_test").is_ok());
        assert!(handle.remove_file("moved.txt").is_ok());
        assert!(secret.exists(), "outside secret must remain untouched");
        std::fs::remove_dir_all(&base).expect("cleanup temp dir");
    }
}

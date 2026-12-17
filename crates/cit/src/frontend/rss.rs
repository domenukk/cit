//! Zero-allocation process RSS probe for opt-in pre-compile OOM guards on cache misses.
#![forbid(unsafe_code)]

#[cfg(all(feature = "std", any(target_os = "linux", target_os = "android")))]
const STATM_BUF_BYTES: usize = 128;

/// Parses the resident-page count (second whitespace-separated field) of a `/proc/self/statm`
/// line and multiplies by `page_size` bytes using saturating arithmetic.
#[cfg(any(test, all(feature = "std", any(target_os = "linux", target_os = "android"))))]
pub(super) fn parse_statm_resident_bytes(statm_line: &str, page_size: usize) -> Option<usize> {
    if page_size == 0 {
        return None;
    }
    let resident_field = statm_line.split_ascii_whitespace().nth(1)?;
    let Ok(pages) = resident_field.parse::<usize>() else {
        return None;
    };
    Some(pages.saturating_mul(page_size))
}

/// Returns the current process resident-set size (RSS) in bytes, read without heap allocation from
/// `/proc/self/statm` on Linux and Android and scaled by the cached OS page size
/// (`crate::ffi::page_size()`).
///
/// Returns `None` on `#![no_std]` / other platforms or when `/proc/self/statm` is unavailable.
#[must_use]
pub fn current_process_rss_bytes() -> Option<usize> {
    #[cfg(all(feature = "std", any(target_os = "linux", target_os = "android")))]
    {
        use std::io::Read;

        let mut buf = [0_u8; STATM_BUF_BYTES];
        let Ok(mut file) = std::fs::File::open("/proc/self/statm") else {
            return None;
        };
        let Ok(n) = file.read(&mut buf) else {
            return None;
        };
        let Ok(text) = core::str::from_utf8(&buf[..n]) else {
            return None;
        };
        parse_statm_resident_bytes(text, crate::ffi::page_size())
    }
    #[cfg(not(all(feature = "std", any(target_os = "linux", target_os = "android"))))]
    {
        None
    }
}

use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::sync::Arc;

#[cfg(all(feature = "rocm", feature = "cuda"))]
compile_error!("enable either `rocm` or `cuda`, not both");

#[cfg(not(any(feature = "q4", feature = "iq3")))]
compile_error!("enable at least one weight format feature (`q4` and/or `iq3`, e.g. `rocm-q4`, `rocm-iq3`, or `rocm,q4,iq3`) with `rocm` or `cuda`");

#[cfg(feature = "rocm")]
#[path = "rocm.rs"]
mod imp;

#[cfg(feature = "cuda")]
#[path = "cuda.rs"]
mod imp;

pub(crate) use imp::*;

/// Placeholder where the two-device pair does not exist (CUDA, or IQ3 compiled out).
#[cfg(not(all(feature = "rocm", feature = "iq3")))]
#[derive(Clone, Copy)]
pub(crate) struct ShardPair;

#[cfg(feature = "serve")]
pub(super) fn fail_if_context_lost(error: &crate::GpuError) {
    if error.is_context_lost() {
        inkspren_serve::worker_failed(error.safe_diagnostic());
    }
}

// Shared with non-server callers; only a serving worker owns the fail-stop policy.
pub(super) fn before_cleanup(_error: &crate::GpuError) {
    #[cfg(feature = "serve")]
    if inkspren_serve::driving_worker() {
        fail_if_context_lost(_error);
    }
}

pub(super) fn guard_cleanup<T>(result: Result<T, Error>) -> Result<T, Error> {
    if let Err(error) = &result {
        #[cfg(feature = "serve")]
        if inkspren_serve::driving_worker() && context_lost(error) {
            inkspren_serve::worker_failed(format!("{BACKEND_NAME} driver status {:?}", error.0));
        }
        let _ = error;
    }
    result
}

/// A live prefix of a page-locked host buffer. A DMA through it keeps the owner's copy
/// event: the copy waits for the previous reader and records itself, so `as_slice` fences it.
pub(crate) struct HostPrefix<'a, S: ?Sized>(pub &'a mut S, pub usize);

impl<T, S: HostSlice<T> + ?Sized> HostSlice<T> for HostPrefix<'_, S> {
    fn len(&self) -> usize {
        self.1
    }

    unsafe fn stream_synced_slice<'a>(&'a self, stream: &'a Stream) -> (&'a [T], SyncOnDrop<'a>) {
        let (values, guard) = unsafe { self.0.stream_synced_slice(stream) };
        (&values[..self.1], guard)
    }

    unsafe fn stream_synced_mut_slice<'a>(
        &'a mut self,
        stream: &'a Stream,
    ) -> (&'a mut [T], SyncOnDrop<'a>) {
        let (values, guard) = unsafe { self.0.stream_synced_mut_slice(stream) };
        (&mut values[..self.1], guard)
    }
}

pub(crate) struct HostRange<'a, S: ?Sized>(pub &'a mut S, pub std::ops::Range<usize>);

impl<T, S: HostSlice<T> + ?Sized> HostSlice<T> for HostRange<'_, S> {
    fn len(&self) -> usize {
        self.1.len()
    }

    unsafe fn stream_synced_slice<'a>(&'a self, stream: &'a Stream) -> (&'a [T], SyncOnDrop<'a>) {
        let (values, guard) = unsafe { self.0.stream_synced_slice(stream) };
        (&values[self.1.clone()], guard)
    }

    unsafe fn stream_synced_mut_slice<'a>(
        &'a mut self,
        stream: &'a Stream,
    ) -> (&'a mut [T], SyncOnDrop<'a>) {
        let (values, guard) = unsafe { self.0.stream_synced_mut_slice(stream) };
        (&mut values[self.1.clone()], guard)
    }
}

pub(crate) fn parse_proc_mem_available_bytes(meminfo: &str) -> Option<u64> {
    let line = meminfo
        .lines()
        .find_map(|line| line.strip_prefix("MemAvailable:"))?;
    let mut parts = line.split_whitespace();
    let value: u64 = parts.next()?.parse().ok()?;
    let unit = parts.next().unwrap_or("kB");
    match unit {
        "kB" | "KiB" => value.checked_mul(1024),
        "B" => Some(value),
        "MB" | "MiB" => value.checked_mul(1024 * 1024),
        "GB" | "GiB" => value.checked_mul(1024 * 1024 * 1024),
        _ => None,
    }
}

/// Read Linux `/proc/meminfo` `MemAvailable` in bytes. Lives in `driver` because it is
/// shared by integrated-APU GTT memory headroom accounting and KV pager host-RAM spill placement.
pub(crate) fn host_mem_available_bytes() -> std::io::Result<u64> {
    let info = std::fs::read_to_string("/proc/meminfo")?;
    parse_proc_mem_available_bytes(&info).ok_or_else(|| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "missing or malformed MemAvailable",
        )
    })
}

#[cfg(test)]
#[test]
fn proc_meminfo_parses_mem_available_bytes() {
    let sample = "\
MemTotal:       131007028 kB
MemFree:        48210112 kB
MemAvailable:   72850564 kB
Buffers:          210432 kB
";
    assert_eq!(
        parse_proc_mem_available_bytes(sample),
        Some(72_850_564u64 * 1024)
    );
    assert_eq!(
        parse_proc_mem_available_bytes("MemAvailable: 512 MiB\n"),
        Some(512 * 1024 * 1024)
    );
    assert_eq!(
        parse_proc_mem_available_bytes("MemAvailable: 2048 B\n"),
        Some(2048)
    );
    assert_eq!(
        parse_proc_mem_available_bytes("MemAvailable: 4 GiB\n"),
        Some(4 * 1024 * 1024 * 1024)
    );
    assert_eq!(
        parse_proc_mem_available_bytes("MemAvailable: 1024\n"),
        Some(1024 * 1024)
    );
    assert_eq!(parse_proc_mem_available_bytes("MemFree: 100 kB\n"), None);
    assert_eq!(
        parse_proc_mem_available_bytes("MemAvailable: invalid kB\n"),
        None
    );
    assert_eq!(
        parse_proc_mem_available_bytes("MemAvailable: 100 widgets\n"),
        None
    );
}

#[cfg(test)]
mod tests;
#[cfg(all(test, feature = "rocm", feature = "iq3"))]
mod peer_tests;
#[cfg(all(test, feature = "rocm", feature = "iq3"))]
mod handoff_tests;

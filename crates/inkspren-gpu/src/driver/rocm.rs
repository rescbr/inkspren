use super::*;
use rocmrc::hip::{result, sys};

/// A device pointer as the integer address the launch ABI takes.
pub(crate) fn address(pointer: sys::hipDeviceptr_t) -> u64 {
    pointer as u64
}
pub(crate) use rocmrc::{
    DevicePtr, DevicePtrMut, DeviceRepr, HipContext as Context, HipError as Error,
    HipFunction as Function, HipModule as Module, HipSlice as Buffer, HipStream as Stream,
    LaunchConfig, PinnedHostSlice as HostBuffer, PushKernelArg, ValidAsZeroBits,
};
pub(crate) use rocmrc::{HostSlice, SyncOnDrop};

pub(crate) const BACKEND_NAME: &str = "ROCm";
type RawStatus = sys::hipError_t;
pub(crate) const OOM_STATUS: RawStatus = sys::hipError_t::hipErrorOutOfMemory;
#[cfg(test)]
pub(crate) const INVALID_VALUE_STATUS: RawStatus = sys::hipError_t::hipErrorInvalidValue;
#[cfg(test)]
pub(crate) const ILLEGAL_ADDRESS_STATUS: RawStatus = sys::hipError_t::hipErrorIllegalAddress;

#[cfg(feature = "serve")]
pub(crate) fn context_lost(error: &Error) -> bool {
    matches!(
        error.0,
        RawStatus::hipErrorIllegalAddress
            | RawStatus::hipErrorLaunchTimeOut
            | RawStatus::hipErrorContextIsDestroyed
            | RawStatus::hipErrorAssert
            | RawStatus::hipErrorLaunchFailure
    )
}

pub(crate) fn check_before_alloc(ctx: &Context) -> Result<(), Error> {
    ctx.check_err()?;
    unsafe { sys::hipPeekAtLastError().result() }
}

pub(crate) fn acknowledge_oom(ctx: &Context) -> Result<(), Error> {
    let peek = unsafe { sys::hipPeekAtLastError() };
    if peek == OOM_STATUS {
        let taken = unsafe { sys::hipGetLastError() };
        if taken != OOM_STATUS {
            taken.result()?;
        }
    } else {
        peek.result()?;
    }
    ctx.check_err()
}

/// Allocates on `ctx`'s device (binds the thread first).
pub(crate) fn malloc_sync(ctx: &Context, bytes: usize) -> std::result::Result<u64, Error> {
    ctx.bind_to_thread()?;
    result::malloc_sync(bytes)
}

/// Frees a device pointer owned by `ctx`'s device.
pub(crate) fn free_sync(ctx: &Context, raw: u64) -> std::result::Result<(), Error> {
    ctx.bind_to_thread()?;
    result::free_sync(raw)
}

/// Allocates from the async pool of `stream`'s device.
pub(crate) fn malloc_async(stream: &Stream, bytes: usize) -> std::result::Result<u64, Error> {
    bind_stream_device(stream)?;
    result::malloc_async(bytes, stream.hip_stream())
}

/// Frees into the async pool of `stream`'s device.
pub(crate) fn free_async(stream: &Stream, raw: u64) -> std::result::Result<(), Error> {
    bind_stream_device(stream)?;
    result::free_async(raw, stream.hip_stream())
}

pub(crate) unsafe fn upgrade_ptr<T>(
    stream: &Arc<Stream>,
    raw: u64,
    len: usize,
) -> std::result::Result<Buffer<T>, Error> {
    unsafe { stream.upgrade_device_ptr(raw as sys::hipDeviceptr_t, len) }
}

pub(crate) fn leak_slice<T>(slice: Buffer<T>) -> u64 {
    let (raw, _) = slice.leak();
    raw as u64
}

/// Binds the calling thread to `stream`'s device. Every raw HIP call that lacks an
/// explicit device argument (malloc/free, graph build, event query) runs after this.
pub(crate) fn bind_stream_device(stream: &Stream) -> std::result::Result<(), Error> {
    stream.context().bind_to_thread()
}

/// Debug-only guard: panics if the thread's current device is not `stream`'s.
#[inline(always)]
pub(crate) fn assert_stream_device(stream: &Stream) {
    #[cfg(debug_assertions)]
    {
        let expected = stream.context().ordinal();
        if let Ok(current) = Context::current_device() {
            assert_eq!(
                current as usize, expected,
                "thread bound to GPU {current} but the stream belongs to GPU {expected}"
            );
        }
    }
    #[cfg(not(debug_assertions))]
    let _ = stream;
}

/// Synchronizes `stream` on its own device, whichever device the thread was bound to.
pub(crate) fn sync_raw_stream(stream: &Stream) -> std::result::Result<(), Error> {
    bind_stream_device(stream)?;
    assert_stream_device(stream);
    result::stream::synchronize(stream.hip_stream())
}

fn hsaco_tag_for(ctx: &Context) -> rocmrc::hiprtc::GfxVersion {
    // rocmrc 0.5.1's GfxVersion enum omits gfx1151, while HipContext::load_module ignores the
    // tag and compile_hsaco_with_opts honors explicit CompileOptions::arch.
    ctx.gfx_version()
        .unwrap_or(rocmrc::hiprtc::GfxVersion::Gfx1100)
}

pub(crate) fn load_module(
    ctx: &Arc<Context>,
    bytes: &[u8],
) -> std::result::Result<Arc<Module>, Error> {
    ctx.load_module(rocmrc::hiprtc::Hsaco::from_binary(
        bytes.to_vec(),
        hsaco_tag_for(ctx),
    ))
}

// Also used outside tests by `ShardPair`'s dma-buf peer-copy kernel.
pub(crate) fn compile_module(ctx: &Arc<Context>, source: &str) -> crate::Result<Arc<Module>> {
    use smol_str::ToSmolStr;

    let arch = ctx.gfx_arch()?;
    let base_arch = arch.split(':').next().unwrap_or(&arch).to_string();
    let opts = rocmrc::hiprtc::CompileOptions {
        arch: Some(base_arch),
        ..Default::default()
    };
    let hsaco = rocmrc::hiprtc::compile_hsaco_with_opts(source, hsaco_tag_for(ctx), opts).map_err(
        |err| crate::GpuErrorKind::KernelCompile {
            detail: err.to_smolstr(),
        },
    )?;
    Ok(ctx.load_module(hsaco)?)
}

pub(crate) unsafe fn alloc_pinned<T: DeviceRepr>(
    ctx: &Arc<Context>,
    len: usize,
) -> std::result::Result<HostBuffer<T>, Error> {
    unsafe { ctx.alloc_pinned(len) }
}

/// Page-locked host memory with the normal cached mapping, for rows the CPU reads back.
/// rocmrc's [`HostBuffer`] is write-combined: fast to upload, slow to scan.
pub(crate) struct ReadBack<T> {
    ptr: *mut T,
    len: usize,
    event: rocmrc::HipEvent,
}

unsafe impl<T: Send> Send for ReadBack<T> {}
unsafe impl<T: Sync> Sync for ReadBack<T> {}

impl<T> Drop for ReadBack<T> {
    fn drop(&mut self) {
        let ctx = rocmrc::HipEvent::context(&self.event).clone();
        ctx.record_err(self.event.synchronize());
        ctx.record_err(result::free_host(self.ptr.cast()));
    }
}

impl<T: rocmrc::ValidAsZeroBits> ReadBack<T> {
    /// # Safety
    /// All DMA into this buffer must have completed before borrowing it.
    pub unsafe fn completed_slice(&self) -> &[T] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    /// Shard of the stream this buffer's copies run on.
    pub(crate) fn ordinal(&self) -> usize {
        self.event.context().ordinal()
    }

    /// The pinned buffer's first element, for a copy queued by the caller.
    pub(crate) fn as_mut_ptr(&mut self) -> *mut T {
        self.ptr
    }
}

impl<T> ReadBack<T> {
    /// Bounds the poll of [`Self::wait_polled`] before it falls back to a blocking wait.
    const POLL_BUDGET: std::time::Duration = std::time::Duration::from_millis(4);

    /// Waits for the copy recorded on this buffer; polls while it is short (a blocking wait
    /// on an idle stream sleeps for hundreds of µs), then blocks. Binds the event's device.
    pub(crate) fn wait_polled(&self) -> std::result::Result<(), Error> {
        let ctx = rocmrc::HipEvent::context(&self.event).clone();
        ctx.bind_to_thread()?;
        let started = std::time::Instant::now();
        while started.elapsed() < Self::POLL_BUDGET {
            if self.event.is_complete()? {
                return Ok(());
            }
            std::hint::spin_loop();
        }
        self.event.synchronize()
    }
}

impl<T> AsMut<Self> for ReadBack<T> {
    fn as_mut(&mut self) -> &mut Self {
        self
    }
}

impl<T> rocmrc::HostSlice<T> for ReadBack<T> {
    fn len(&self) -> usize {
        self.len
    }

    unsafe fn stream_synced_slice<'a>(&'a self, stream: &'a Stream) -> (&'a [T], SyncOnDrop<'a>) {
        stream.context().record_err(stream.wait(&self.event));
        (
            unsafe { std::slice::from_raw_parts(self.ptr, self.len) },
            SyncOnDrop::Record(Some((&self.event, stream))),
        )
    }

    unsafe fn stream_synced_mut_slice<'a>(
        &'a mut self,
        stream: &'a Stream,
    ) -> (&'a mut [T], SyncOnDrop<'a>) {
        stream.context().record_err(stream.wait(&self.event));
        (
            unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) },
            SyncOnDrop::Record(Some((&self.event, stream))),
        )
    }
}

/// Zeroed [`ReadBack`] rows: what a selection lands in before its first copy.
pub(crate) fn read_back<T: rocmrc::DeviceRepr + rocmrc::ValidAsZeroBits>(
    stream: &Stream,
    len: usize,
) -> std::result::Result<ReadBack<T>, Error> {
    let ctx = stream.context();
    ctx.bind_to_thread()?;
    // hipHostMallocDefault: cached. hipEventBlockingSync: a host wait sleeps instead of spinning.
    let ptr = result::malloc_host(len * std::mem::size_of::<T>(), 0)?.cast::<T>();
    assert!(!ptr.is_null());
    let event = ctx.new_event(Some(0x1))?;
    let buffer = ReadBack { ptr, len, event };
    unsafe { std::ptr::write_bytes(ptr, 0, len) };
    Ok(buffer)
}

pub(crate) fn device_ordinal() -> crate::Result<usize> {
    Ok(std::env::var("INK_ROCM_DEVICE")
        .ok()
        .map(|s| s.parse())
        .transpose()?
        .unwrap_or(0))
}

/// `INK_ROCM_DEVICES=a,b`: the two device ordinals of the pipeline split, in shard order.
/// Unset is the single-device path; the ordinals must differ. `auto` takes the first two
/// visible devices with the one holding more CUs as shard 1: the tail shard carries the
/// output head, the verify receipt and the drafter, whose cost dominates a decode step.
pub(crate) fn split_devices() -> crate::Result<Option<[usize; 2]>> {
    let Some(value) = std::env::var_os("INK_ROCM_DEVICES").filter(|v| !v.is_empty()) else {
        return Ok(None);
    };
    let value = value.to_string_lossy();
    if value.trim().eq_ignore_ascii_case("auto") {
        if Context::device_count()? < 2 {
            return Err(Error(sys::hipError_t::hipErrorNoDevice).into());
        }
        let cus = |ordinal: usize| -> std::result::Result<i32, Error> {
            Ok(Context::new(ordinal)?.properties()?.multiProcessorCount)
        };
        let (first, second) = (cus(0)?, cus(1)?);
        return Ok(Some(if second < first { [1, 0] } else { [0, 1] }));
    }
    let mut ordinals = [0usize; 2];
    let mut parts = value.split(',').map(str::trim);
    for slot in &mut ordinals {
        *slot = parts
            .next()
            .filter(|part| !part.is_empty())
            .ok_or(Error(sys::hipError_t::hipErrorInvalidValue))?
            .parse()
            .map_err(|_| Error(sys::hipError_t::hipErrorInvalidValue))?;
    }
    if parts.next().is_some() || ordinals[0] == ordinals[1] {
        return Err(Error(sys::hipError_t::hipErrorInvalidValue).into());
    }
    Ok(Some(ordinals))
}

/// Free VRAM in bytes on `ctx`'s device, by the same rules as [`device_free`].
/// Binds the thread to that device and leaves it there.
pub(crate) fn device_free_vram(ctx: &Context) -> Option<u64> {
    ctx.bind_to_thread().ok()?;
    let (hip_free, hip_total) = ctx.mem_get_info().ok()?;
    let Ok(props) = ctx.properties() else {
        return Some(hip_free as u64);
    };
    let integrated = props.integrated != 0;
    let sysfs = pci_sysfs_path(props.pciDomainID, props.pciBusID, props.pciDeviceID);
    Some(
        match resolve_device_free(hip_free, hip_total, integrated, &sysfs) {
            Ok((effective_hip_free, sysfs_free)) => effective_hip_free.min(sysfs_free),
            Err(_) if integrated => {
                proc_mem_available_usize().map_or(hip_free, |avail| hip_free.min(avail))
            }
            Err(_) => hip_free,
        } as u64,
    )
}

const COMPILED_ROCM_ARCH: &str = env!("INK_ROCM_ARCH");

/// Wave32 ROCm targets that have been directly validated (here or upstream).
/// Any other compiled target in `SUPPORTED_ROCM_ARCHS` runs with a startup warning.
const VALIDATED_ROCM_ARCHS: &[&str] = &[
    "gfx1201", // RX 9070 / 9070 XT (RDNA 4, validated locally)
    "gfx1151", // Strix Halo / Ryzen AI Max (RDNA 3.5, validated upstream)
    "gfx1030", // RX 6800 / 6900 XT (RDNA 2, validated locally)
];

fn arch_base(device_arch: &str) -> Option<&str> {
    device_arch.split(':').next().filter(|s| !s.is_empty())
}

fn arch_matches_compiled(device_arch: &str, compiled_list: &str) -> bool {
    let Some(base) = arch_base(device_arch) else {
        return false;
    };
    compiled_list
        .split(',')
        .map(str::trim)
        .any(|target| !target.is_empty() && target == base)
}

fn is_validated_rocm_arch(device_arch: &str) -> bool {
    arch_base(device_arch).is_some_and(|base| VALIDATED_ROCM_ARCHS.contains(&base))
}

/// Returns true when WMMA kernels should be dispatched. Enabled by default on all
/// supported Wave32 RDNA targets (hardware WMMA on `gfx11*`/`gfx12*`, and the Wave32
/// `v_dot4_i32_i8` / `v_dot2_f32_f16` WMMA fallback on `gfx10*`, which is ~3.6x faster
/// than the non-WMMA vector prefill path). Override with `INK_FORCE_WMMA=0|1`.
pub(crate) fn has_wmma(_ctx: &Context) -> bool {
    if let Some(v) = std::env::var_os("INK_FORCE_WMMA") {
        if v == "0" {
            return false;
        }
        if v == "1" {
            return true;
        }
    }
    true
}

fn pci_sysfs_path(domain: i32, bus: i32, device: i32) -> PathBuf {
    PathBuf::from(format!(
        "/sys/bus/pci/devices/{domain:04x}:{bus:02x}:{device:02x}.0"
    ))
}

fn sysfs_read_usize(sysfs: &Path, name: &str) -> crate::Result<usize> {
    Ok(std::fs::read_to_string(sysfs.join(name))?.trim().parse()?)
}

fn sysfs_free_pool(sysfs: &Path, pool: &str) -> crate::Result<usize> {
    let total = sysfs_read_usize(sysfs, &format!("mem_info_{pool}_total"))?;
    let used = sysfs_read_usize(sysfs, &format!("mem_info_{pool}_used"))?;
    Ok(total.saturating_sub(used))
}

fn proc_mem_available_usize() -> Option<usize> {
    host_mem_available_bytes()
        .ok()
        .and_then(|bytes| usize::try_from(bytes).ok())
}

fn apu_effective_free(
    hip_free: usize,
    hip_total: usize,
    vram_total: usize,
    gtt_free: usize,
    mem_available: Option<usize>,
) -> (usize, usize) {
    let apu_free = mem_available.map_or(gtt_free, |avail| gtt_free.min(avail));
    // On integrated APUs with a small BIOS UMA carveout (e.g. 512 MiB on Strix Halo),
    // hipMemGetInfo may report only that carveout instead of the full unified GTT pool.
    let effective_hip_free = if hip_total > vram_total.saturating_mul(2) {
        hip_free.min(apu_free)
    } else {
        apu_free
    };
    (effective_hip_free, apu_free)
}

fn resolve_device_free(
    hip_free: usize,
    hip_total: usize,
    integrated: bool,
    sysfs: &Path,
) -> crate::Result<(usize, usize)> {
    if !integrated {
        let vram_free = sysfs_free_pool(sysfs, "vram")?;
        // HIP can report substantially more free memory than the desktop has left on the card.
        return Ok((hip_free, vram_free));
    }
    let gtt_free = sysfs_free_pool(sysfs, "gtt")?;
    let vram_total = sysfs_read_usize(sysfs, "mem_info_vram_total").unwrap_or(0);
    Ok(apu_effective_free(
        hip_free,
        hip_total,
        vram_total,
        gtt_free,
        proc_mem_available_usize(),
    ))
}

pub(crate) fn validate_device(ctx: &Arc<Context>) -> crate::Result<PathBuf> {
    let arch = ctx.gfx_arch()?;
    let props = ctx.properties()?;
    if !arch_matches_compiled(&arch, COMPILED_ROCM_ARCH) || props.warpSize != 32 {
        return Err(crate::GpuErrorKind::UnsupportedDevice {
            arch: arch.into(),
            warp_size: props.warpSize,
            required: concat!(env!("INK_ROCM_ARCH"), " wave32"),
        }
        .into());
    }
    if !is_validated_rocm_arch(&arch) {
        let base = arch_base(&arch).unwrap_or(&arch);
        eprintln!(
            "[inkspren] WARNING: ROCm GPU target '{base}' is enabled but UNTESTED \
             (validated targets: {}). Please verify outputs and report issues.",
            VALIDATED_ROCM_ARCHS.join(", ")
        );
    }
    Ok(pci_sysfs_path(
        props.pciDomainID,
        props.pciBusID,
        props.pciDeviceID,
    ))
}

pub(crate) fn device_free(ctx: &Context, sysfs: &Path) -> crate::Result<(usize, usize)> {
    let (hip_free, hip_total) = ctx.mem_get_info()?;
    let integrated = ctx.attribute(sys::hipDeviceAttribute_t::hipDeviceAttributeIntegrated)? != 0;
    resolve_device_free(hip_free, hip_total, integrated, sysfs)
}

/// Free VRAM on the configured device. Querying binds the thread to that device,
/// so the device bound on entry is restored afterwards: a caller on a worker thread
/// (or the second shard) must not be left on another device.
pub(crate) fn available_vram_bytes() -> Option<u64> {
    available_vram_on(device_ordinal().ok()?)
}

fn available_vram_on(ordinal: usize) -> Option<u64> {
    let previous = Context::current_device().ok();
    let ctx = Context::new(ordinal).ok()?;
    let free = device_free_vram(&ctx);
    if let Some(previous) = previous {
        if Context::current_device().ok() != Some(previous) {
            ctx.record_err(result::device::set_device(previous));
        }
    }
    free
}

/// Free VRAM in bytes on device `ordinal` (same rules as `available_vram_bytes`, which also
/// restores the thread's current device).
pub(crate) fn free_vram_of(ordinal: usize) -> Option<u64> {
    available_vram_on(ordinal)
}

#[cfg(all(feature = "rocm", feature = "iq3"))]
pub(crate) fn raw_stream_ptr(stream: &Stream) -> *mut c_void {
    stream.hip_stream().cast()
}

#[cfg(all(feature = "rocm", feature = "iq3"))]
pub(crate) fn raw_event_ptr(event: &Event) -> *mut c_void {
    event.hip_event().cast()
}

/// Milliseconds between two recorded events, queried on the thread's current device.
#[cfg(all(feature = "rocm", feature = "iq3"))]
pub(crate) fn event_elapsed_ms(start: &Event, end: &Event) -> std::result::Result<f32, Error> {
    Ok(start.elapsed_ms(end)?)
}

/// Query on the event's device.
#[cfg(any(test, all(feature = "rocm", feature = "iq3")))]
pub(crate) fn event_is_complete(event: &Event) -> std::result::Result<bool, Error> {
    event.is_complete()
}

pub(crate) type RawGraph = sys::hipGraph_t;
pub(crate) type RawGraphExec = sys::hipGraphExec_t;
pub(crate) type RawGraphNode = sys::hipGraphNode_t;

/// Capture only the owning stream. rocmrc otherwise inserts redundant waits
/// on events recorded before this capture. Existing buffer events keep their
/// normal lifetimes; no allocations or other streams participate in capture.
#[cfg(all(feature = "rocm", feature = "iq3"))]
pub(crate) fn without_capture_waits<R>(stream: &Stream, f: impl FnOnce() -> R) -> R {
    struct Restore<'a>(&'a Context);
    impl Drop for Restore<'_> {
        fn drop(&mut self) {
            // Only settings for future allocations and automatic waits change.
            unsafe { self.0.enable_event_tracking() };
        }
    }
    let ctx = stream.context();
    let _restore = ctx.is_event_tracking().then(|| {
        // All recorded operations read/write buffers owned by this same stream.
        unsafe { ctx.disable_event_tracking() };
        Restore(ctx)
    });
    f()
}

/// Begins stream capture on `stream`'s device.
#[cfg(all(feature = "rocm", feature = "iq3"))]
pub(crate) fn begin_graph_capture(stream: &Stream) -> Result<(), Error> {
    bind_stream_device(stream)?;
    assert_stream_device(stream);
    stream.begin_capture(sys::hipStreamCaptureMode::hipStreamCaptureModeThreadLocal)
}

/// Ends stream capture on `stream`'s device.
#[cfg(all(feature = "rocm", feature = "iq3"))]
pub(crate) fn end_graph_capture(stream: &Stream) -> Result<RawGraph, Error> {
    bind_stream_device(stream)?;
    assert_stream_device(stream);
    unsafe { result::stream::end_capture(stream.hip_stream()) }
}

/// Counts the nodes of a graph owned by `stream`'s device.
#[cfg(all(feature = "rocm", feature = "iq3"))]
pub(crate) fn graph_nodes(stream: &Stream, graph: RawGraph) -> Result<usize, Error> {
    bind_stream_device(stream)?;
    let mut nodes = 0;
    unsafe { sys::hipGraphGetNodes(graph, std::ptr::null_mut(), &mut nodes).result()? };
    Ok(nodes)
}

/// Creates an empty graph on `stream`'s device.
pub(crate) fn new_graph(stream: &Stream) -> Result<RawGraph, Error> {
    bind_stream_device(stream)?;
    let mut graph = std::ptr::null_mut();
    unsafe {
        sys::hipGraphCreate(&mut graph, 0).result()?;
    }
    Ok(graph)
}

/// Adds a kernel node to a graph on `stream`'s device; `function` must belong to it.
pub(crate) unsafe fn add_graph_node(
    stream: &Stream,
    graph: RawGraph,
    prev: &[RawGraphNode],
    function: &Function,
    config: LaunchConfig,
    params: &mut [*mut c_void],
) -> Result<RawGraphNode, Error> {
    bind_stream_device(stream)?;
    let dims = |(x, y, z)| sys::dim3 { x, y, z };
    let node = sys::hipKernelNodeParams {
        func: function.hip_function().cast(),
        gridDim: dims(config.grid_dim),
        blockDim: dims(config.block_dim),
        sharedMemBytes: config.shared_mem_bytes,
        kernelParams: params.as_mut_ptr(),
        extra: std::ptr::null_mut(),
    };
    let mut out = std::ptr::null_mut();
    unsafe {
        sys::hipGraphAddKernelNode(&mut out, graph, prev.as_ptr(), prev.len(), &node).result()?;
    }
    Ok(out)
}

/// Instantiates a graph on `stream`'s device.
pub(crate) unsafe fn instantiate_graph(
    stream: &Stream,
    graph: RawGraph,
) -> Result<RawGraphExec, Error> {
    bind_stream_device(stream)?;
    let mut exec = std::ptr::null_mut();
    unsafe {
        sys::hipGraphInstantiateWithFlags(&mut exec, graph, 0).result()?;
    }
    Ok(exec)
}

/// Launches the executable on `stream` (its own device).
pub(crate) unsafe fn launch_graph(exec: RawGraphExec, stream: &Stream) -> Result<(), Error> {
    bind_stream_device(stream)?;
    assert_stream_device(stream);
    unsafe { result::graph::launch(exec, stream.hip_stream()) }
}
/// Destroys a graph on `ctx`'s device.
pub(crate) unsafe fn destroy_graph(ctx: &Context, graph: RawGraph) -> Result<(), Error> {
    ctx.bind_to_thread()?;
    unsafe { result::graph::destroy(graph) }
}
/// Destroys a graph executable on `ctx`'s device.
pub(crate) unsafe fn destroy_graph_exec(ctx: &Context, exec: RawGraphExec) -> Result<(), Error> {
    ctx.bind_to_thread()?;
    unsafe { result::graph::exec_destroy(exec) }
}

#[cfg(any(test, all(feature = "rocm", feature = "iq3")))]
pub(crate) use rocmrc::HipEvent as Event;

pub(crate) fn new_context(ordinal: usize) -> Result<Arc<Context>, Error> {
    let ctx = Context::new(ordinal)?;
    Ok(ctx)
}

/// Two devices open in one process, for the pipeline split. Each context is the
/// process-lifetime primary context of its ordinal. Every method binds the thread to
/// the device it touches; on return the thread is left on the last device bound.
pub(crate) struct ShardPair {
    pub(crate) ctx: [Arc<Context>; 2],
    pub(crate) stream: [Arc<Stream>; 2],
    #[allow(dead_code)] // host-bounce transport, not selected by the split
    bounce: std::cell::RefCell<Option<BounceBuffer>>,
    /// Reusable crossing event per source device, so no event is destroyed while waited on.
    cross: std::cell::RefCell<[Option<Event>; 2]>,
    /// Source shard of the last crossing: a change of direction already orders the source's
    /// staging buffer behind the destination's last read of it.
    last_source: std::cell::Cell<Option<usize>>,
    /// Packed exportable staging buffers per shard, one per slot: (address, bytes). Grown,
    /// never freed. The pipelined prefill rounds crossings through `stage_slots` of them.
    stage: std::cell::RefCell<[Vec<(u64, usize)>; 2]>,
    /// Staging slots per shard: 1 (one buffer, guarded by `staging_needs_guard`) or more.
    stage_slots: std::cell::Cell<usize>,
    /// Staging gathers enqueued per shard (pipelined prefill ordering).
    gathers: std::cell::Cell<[usize; 2]>,
    /// Per shard, an event per staging slot, recorded on the destination after the scatter
    /// that read that slot (pipelined prefill).
    scattered: std::cell::RefCell<[Vec<Event>; 2]>,
    /// Staggered decode: per source shard, a pool of events each recorded right after one
    /// gather (`cross_gather`), so the destination's wait covers that gather and no later
    /// work of the source stream. Four: one per step in flight.
    gathered: std::cell::RefCell<[Vec<std::sync::Arc<Event>>; 2]>,
    /// Staggered decode: gathers enqueued per source shard (indexes `gathered`).
    inflight: std::cell::Cell<[usize; 2]>,
    /// Staggered decode: per source shard, the event of its staging guard.
    guard_event: std::cell::RefCell<[Option<std::sync::Arc<Event>>; 2]>,
    /// Fixed-size twin for crossings whose scatter a captured graph bakes the address of
    /// (decode and verify rows): allocated once by `warm_crossing`, never moved.
    pinned_stage: std::cell::RefCell<[(u64, usize); 2]>,
    /// Reusable event per shard, recorded after the last host bounce H2D that read
    /// the bounce buffer from that shard's stream.
    #[allow(dead_code)] // host-bounce transport, not selected by the split
    idle: std::cell::RefCell<[Option<Event>; 2]>,
    /// `hipDeviceEnablePeerAccess` succeeded in both directions (kernel `CONFIG_HSA_AMD_P2P`).
    /// Only ever turned on by the opt-in `INK_PEER_TRANSPORT=native`.
    pub(crate) peer: bool,
    /// The dma-buf mapping passed its byte-exact probe (a kernel on one shard reading the
    /// other's VRAM), so it is safe to select.
    pub(crate) dmabuf_ok: bool,
    /// Transport `copy` uses; resolved by `select_transport`.
    pub(crate) transport: PeerTransport,
    shared: std::cell::RefCell<SharedMaps>,
}

/// How a `ShardPair` copies across devices.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PeerTransport {
    /// A kernel on the receiving shard reads the peer's VRAM through a dma-buf import mapping.
    /// Selected only after a byte-exact probe; needs no HIP peer access.
    Dmabuf,
    /// `hipMemcpyPeerAsync` with HIP peer access enabled. Opt-in only: once peer access is
    /// enabled the runtime's blit kernel reads the peer's virtual address directly, which
    /// permission-faults (and kills the process) on any allocation not mapped into the peer,
    /// e.g. VMM memory created after `hipDeviceEnablePeerAccess` without a peer access entry.
    /// `malloc_shared` adds that entry while `peer` is set, and `copy_native` refuses other
    /// sources, so this transport is safe by construction, not by trial.
    Native,
    /// Staged through pinned host memory; always available.
    Bounce,
}

/// Transport asked for by `INK_PEER_TRANSPORT=dmabuf|native|bounce|auto`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TransportRequest {
    /// `auto` (the default, and any unrecognised value): the dma-buf mapping when its probe
    /// is byte-exact, else the host bounce. HIP peer access stays off, because enabling it
    /// changes `hipMemcpyPeer` into a direct read that faults on non-peer-mapped memory.
    Auto,
    Dmabuf,
    Native,
    Bounce,
}

impl TransportRequest {
    /// `INK_PEER_TRANSPORT`; an unknown value warns and means `Auto`.
    pub(crate) fn from_env() -> Self {
        match std::env::var("INK_PEER_TRANSPORT").ok().as_deref() {
            None | Some("auto") => Self::Auto,
            Some("dmabuf") => Self::Dmabuf,
            Some("native") => Self::Native,
            Some("bounce") => Self::Bounce,
            Some(other) => {
                eprintln!("[inkspren] INK_PEER_TRANSPORT={other:?}: expected dmabuf, native, bounce or auto; using auto");
                Self::Auto
            }
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct PeerCopyArgs {
    src_lo: u32,
    src_hi: u32,
    dst_lo: u32,
    dst_hi: u32,
    bytes_lo: u32,
    bytes_hi: u32,
}
// SAFETY: six 32-bit integers, no padding, no pointers.
unsafe impl crate::model::abi::Argument for PeerCopyArgs {}
const _: () = assert!(std::mem::size_of::<PeerCopyArgs>() == 24);

const PEER_COPY_KERNEL: &str = r#"
struct __attribute__((aligned(4))) PeerCopyArgs {
  unsigned src_lo, src_hi, dst_lo, dst_hi, bytes_lo, bytes_hi;
};
extern "C" __global__ void k_peer_copy(const PeerCopyArgs a) {
  const unsigned int* v = (const unsigned int*)&a;
  const unsigned long long n = ((unsigned long long)v[5] << 32) | v[4];
  const unsigned char* s = (const unsigned char*)(((unsigned long long)v[1] << 32) | v[0]);
  unsigned char* d = (unsigned char*)(((unsigned long long)v[3] << 32) | v[2]);
  const bool aligned = ((((unsigned long long)s) | ((unsigned long long)d)) & 15u) == 0u;
  const size_t units = aligned ? n / 16 : n;
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < units; i += gridDim.x * blockDim.x) {
    if (aligned) ((uint4*)d)[i] = ((const uint4*)s)[i]; else d[i] = s[i];
  }
  for (size_t i = units * 16 + threadIdx.x; aligned && i < n; i += blockDim.x) d[i] = s[i];
}
"#;

#[repr(C)]
#[derive(Clone, Copy)]
struct XferArgs {
    src_lo: u32,
    src_hi: u32,
    dst_lo: u32,
    dst_hi: u32,
    words: u32,
    rows: u32,
    src_stride: u32,
    dst_stride: u32,
}
// SAFETY: eight 32-bit integers, no padding, no pointers.
unsafe impl crate::model::abi::Argument for XferArgs {}
const _: () = assert!(std::mem::size_of::<XferArgs>() == 32);

const XFER_KERNEL: &str = r#"
struct __attribute__((aligned(4))) XferArgs {
  unsigned src_lo, src_hi, dst_lo, dst_hi, words, rows, src_stride, dst_stride;
};
extern "C" __global__ void k_xfer(const XferArgs a) {
  const unsigned int* v = (const unsigned int*)&a;
  const unsigned words = v[4], rows = v[5], ss = v[6], ds = v[7];
  const uint4* s = (const uint4*)(((unsigned long long)v[1] << 32) | v[0]);
  uint4* d = (uint4*)(((unsigned long long)v[3] << 32) | v[2]);
  for (unsigned r = blockIdx.y; r < rows; r += gridDim.y) {
    const uint4* sr = s + (size_t)r * (ss / 4);
    uint4* dr = d + (size_t)r * (ds / 4);
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < words / 4; i += gridDim.x * blockDim.x)
      dr[i] = sr[i];
  }
}
"#;

/// Most row groups one `k_xfer_many` launch moves (a crossing's vectors, taps and signal bus).
pub(crate) const XFER_GROUPS: usize = 14;

#[repr(C)]
#[derive(Clone, Copy)]
struct XferManyArgs {
    src: [u64; XFER_GROUPS],
    dst: [u64; XFER_GROUPS],
    words: [u32; XFER_GROUPS],
    rows: [u32; XFER_GROUPS],
    src_stride: [u32; XFER_GROUPS],
    dst_stride: [u32; XFER_GROUPS],
    groups: u32,
    _pad: u32,
}
// SAFETY: integers only; the trailing pad keeps the 8-byte layout the kernel mirrors.
unsafe impl crate::model::abi::Argument for XferManyArgs {}
const _: () = assert!(std::mem::size_of::<XferManyArgs>() == XFER_GROUPS * 32 + 8);

const XFER_MANY_KERNEL: &str = r#"
struct __attribute__((aligned(8))) XferManyArgs {
  unsigned long long src[14], dst[14];
  unsigned words[14], rows[14], src_stride[14], dst_stride[14];
  unsigned groups, pad;
};
extern "C" __global__ void k_xfer_many(const XferManyArgs a) {
  const unsigned g = blockIdx.z;
  if (g >= a.groups) return;
  for (unsigned r = blockIdx.y; r < a.rows[g]; r += gridDim.y) {
    const uint4* s = (const uint4*)(a.src[g]) + (size_t)r * (a.src_stride[g] / 4);
    uint4* d = (uint4*)(a.dst[g]) + (size_t)r * (a.dst_stride[g] / 4);
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < a.words[g] / 4; i += gridDim.x * blockDim.x)
      d[i] = s[i];
  }
}
"#;

/// dma-buf peer state of a `ShardPair`: VMM allocations made by `malloc_shared` (exportable) and
/// their mappings into the other device's address space. Lives as long as the pair.
/// Unmaps one mapped range and frees its reservation, one-for-one (a single unmap spanning
/// several ranges breaks `hipMemAddressFree` on some ROCm versions).
///
/// # Safety
/// The range was mapped by `hipMemMap` for `size` bytes, the device is synced, and the thread
/// is bound to it.
unsafe fn unmap_and_free(ptr: *mut c_void, size: usize) -> std::result::Result<(), Error> {
    sys::hipMemUnmap(ptr, size).result()?;
    sys::hipMemAddressFree(ptr, size).result()
}

/// One dma-buf import: shard `reader`'s mapping of the other shard's allocation.
struct Import {
    addr: usize,
    size: usize,
    handle: sys::hipMemGenericAllocationHandle_t,
}

impl Import {
    /// Imports `fd` (the peer's export) and maps it read/write for the bound device.
    /// # Safety
    /// The thread is bound to the device that will read the mapping.
    unsafe fn map(
        fd: std::ffi::c_int,
        size: usize,
        device: usize,
    ) -> std::result::Result<Self, Error> {
        let mut imported = std::ptr::null_mut();
        let mut ptr = std::ptr::null_mut();
        let access = [sys::hipMemAccessDesc {
            location: sys::hipMemLocation {
                type_: sys::hipMemLocationType::hipMemLocationTypeDevice,
                id: device as std::ffi::c_int,
            },
            flags: sys::hipMemAccessFlags::hipMemAccessFlagsProtReadWrite,
        }];
        // Unlike the export call, the import takes the descriptor's value, not its address.
        sys::hipMemImportFromShareableHandle(
            &mut imported,
            fd as usize as *mut c_void,
            sys::hipMemAllocationHandleType::hipMemHandleTypePosixFileDescriptor,
        )
        .result()?;
        let mapped = sys::hipMemAddressReserve(&mut ptr, size, 0, std::ptr::null_mut(), 0)
            .result()
            .and_then(|_| sys::hipMemMap(ptr, size, 0, imported, 0).result())
            .and_then(|_| sys::hipMemSetAccess(ptr, size, access.as_ptr(), 1).result());
        if let Err(error) = mapped {
            // Undo exactly what was done, in reverse; nothing referenced the mapping yet.
            if !ptr.is_null() {
                let _ = unmap_and_free(ptr, size);
            }
            let _ = sys::hipMemRelease(imported).result();
            return Err(error);
        }
        Ok(Self { addr: ptr as usize, size, handle: imported })
    }

    /// Unmaps and releases this import on the device it lives in: one unmap per mapped range,
    /// then the reservation, then the handle. # Safety: the caller has synced that device.
    unsafe fn release(&self) -> std::result::Result<(), Error> {
        unmap_and_free(self.addr as *mut c_void, self.size)?;
        sys::hipMemRelease(self.handle).result()?;
        Ok(())
    }
}

#[derive(Default)]
struct SharedMaps {
    copy_fn: [Option<Function>; 2],
    xfer_fn: [Option<Function>; 2],
    xfer_many_fn: [Option<Function>; 2],
    /// (owner side, allocation base, generic allocation handle, mapped size).
    exports: Vec<(usize, u64, sys::hipMemGenericAllocationHandle_t, usize)>,
    /// (reader side, owner side, owner allocation base) -> this reader's mapping.
    maps: std::collections::HashMap<(usize, usize, u64), Import>,
}


#[allow(dead_code)] // consumed by the split engine (INK_ROCM_DEVICES)
/// Cached pinned host memory used by the host-bounce copy path.
struct BounceBuffer {
    ptr: *mut u8,
    len: usize,
    ctx: Arc<Context>,
}

unsafe impl Send for BounceBuffer {}

impl Drop for BounceBuffer {
    fn drop(&mut self) {
        self.ctx.record_err(self.ctx.bind_to_thread());
        self.ctx.record_err(result::free_host(self.ptr.cast()));
    }
}

#[allow(dead_code)] // consumed by the split engine (INK_ROCM_DEVICES)
/// `true` when the error means peer access was already enabled on this device.
fn peer_already_enabled(error: &Error) -> bool {
    error.0 == sys::hipError_t::hipErrorPeerAccessAlreadyEnabled
}

impl ShardPair {
    /// Opens ordinals `(a, b)` and one stream each; the thread ends bound to `b`.
    pub(crate) fn new(a: usize, b: usize) -> crate::Result<Self> {
        let ctx = [new_context(a)?, new_context(b)?];
        let stream = [ctx[0].new_stream()?, ctx[1].new_stream()?];
        Ok(Self {
            ctx,
            stream,
            bounce: std::cell::RefCell::new(None),
            cross: std::cell::RefCell::new([None, None]),
            last_source: std::cell::Cell::new(None),
            stage: std::cell::RefCell::new([vec![(0, 0)], vec![(0, 0)]]),
        stage_slots: std::cell::Cell::new(1),
        gathers: std::cell::Cell::new([0; 2]),
        scattered: std::cell::RefCell::new([Vec::new(), Vec::new()]),
        gathered: std::cell::RefCell::new([Vec::new(), Vec::new()]),
        inflight: std::cell::Cell::new([0; 2]),
        guard_event: std::cell::RefCell::new([None, None]),
            pinned_stage: std::cell::RefCell::new([(0, 0); 2]),
            idle: std::cell::RefCell::new([None, None]),
            peer: false,
            dmabuf_ok: false,
            transport: PeerTransport::Bounce,
            shared: std::cell::RefCell::new(SharedMaps::default()),
        })
    }

    /// Device memory on shard `side` created with an exportable (dma-buf FD) handle, so the other
    /// shard can map it with `copy_dmabuf`. Returns the pointer; binds to that shard. While HIP
    /// peer access is enabled (`peer`) the allocation is also mapped into the other shard, which is
    /// what makes `PeerTransport::Native` valid for it.
    pub(crate) fn malloc_shared(&self, side: usize, bytes: usize) -> crate::Result<u64> {
        let ctx = &self.ctx[side];
        ctx.bind_to_thread()?;
        let mut prop: sys::hipMemAllocationProp = unsafe { std::mem::zeroed() };
        prop.type_ = sys::hipMemAllocationType::hipMemAllocationTypePinned;
        prop.location.type_ = sys::hipMemLocationType::hipMemLocationTypeDevice;
        prop.location.id = ctx.ordinal() as std::ffi::c_int;
        prop.__bindgen_anon_1.requestedHandleType =
            sys::hipMemAllocationHandleType::hipMemHandleTypePosixFileDescriptor;
        let mut granularity = 0;
        unsafe {
            sys::hipMemGetAllocationGranularity(
                &mut granularity,
                &prop,
                sys::hipMemAllocationGranularity_flags::hipMemAllocationGranularityMinimum,
            )
            .result()?;
        }
        let granularity = granularity.max(1);
        let size = bytes.div_ceil(granularity) * granularity;
        let mut handle = std::ptr::null_mut();
        let mut ptr = std::ptr::null_mut();
        let mut access = [sys::hipMemAccessDesc {
            location: prop.location,
            flags: sys::hipMemAccessFlags::hipMemAccessFlagsProtReadWrite,
        }; 2];
        access[1].location.id = self.ctx[1 - side].ordinal() as std::ffi::c_int;
        let access_count = if self.peer { 2 } else { 1 };
        unsafe {
            sys::hipMemCreate(&mut handle, size, &prop, 0).result()?;
            sys::hipMemAddressReserve(&mut ptr, size, 0, std::ptr::null_mut(), 0).result()?;
            sys::hipMemMap(ptr, size, 0, handle, 0).result()?;
            sys::hipMemSetAccess(ptr, size, access.as_ptr(), access_count).result()?;
        }
        let base = ptr as usize as u64;
        self.shared.borrow_mut().exports.push((side, base, handle, size));
        Ok(base)
    }

    /// Address of `src` (a `malloc_shared` allocation of the other shard) as seen by shard `to`,
    /// importing and mapping it once. Binds to the owner, then to `to`.
    pub(crate) fn peer_address(&self, to: usize, src: u64) -> crate::Result<u64> {
        let from = 1 - to;
        let (base, handle, size, mapped) = {
            let shared = self.shared.borrow();
            // Not a `malloc_shared` allocation: nothing to export.
            let (base, handle, size) = shared
                .exports
                .iter()
                .find(|(side, base, _, size)| *side == from && src >= *base && src < base + *size as u64)
                .map(|(_, base, handle, size)| (*base, *handle, *size))
                .ok_or(Error(sys::hipError_t::hipErrorInvalidValue))?;
            (base, handle, size, shared.maps.get(&(to, from, base)).map(|import| import.addr))
        };
        let offset = (src - base) as usize;
        if let Some(mapped) = mapped {
            return Ok((mapped + offset) as u64);
        }
        let offset = (src - base) as usize;
        self.ctx[from].bind_to_thread()?;
        let mut fd: std::ffi::c_int = -1;
        unsafe {
            sys::hipMemExportToShareableHandle(
                &mut fd as *mut _ as *mut c_void,
                handle,
                sys::hipMemAllocationHandleType::hipMemHandleTypePosixFileDescriptor,
                0,
            )
            .result()?;
        }
        self.ctx[to].bind_to_thread()?;
        let imported = unsafe {
            // The import dups the descriptor; ours is closed below, whatever happens next.
            let imported = Import::map(fd, size, self.ctx[to].ordinal());
            libc::close(fd);
            imported?
        };
        let mapped = imported.addr;
        self.shared.borrow_mut().maps.insert((to, from, base), imported);
        Ok((mapped + offset) as u64)
    }

    /// True peer copy without HIP peer access: a kernel on `stream`'s shard reads the other
    /// shard's VRAM through its dma-buf mapping. `src` must come from `malloc_shared`.
    pub(crate) fn copy_dmabuf(&self, dst: u64, src: u64, bytes: usize, stream: &Stream) -> crate::Result<()> {
        let to = self.side_of(stream);
        let remote = self.peer_address(to, src)?;
        self.ctx[to].bind_to_thread()?;
        let function = {
            let mut shared = self.shared.borrow_mut();
            if shared.copy_fn[to].is_none() {
                let module = compile_module(&self.ctx[to], PEER_COPY_KERNEL)?;
                shared.copy_fn[to] = Some(module.load_function("k_peer_copy")?);
            }
            shared.copy_fn[to].clone().expect("just set")
        };
        let args = PeerCopyArgs {
            src_lo: remote as u32,
            src_hi: (remote >> 32) as u32,
            dst_lo: dst as u32,
            dst_hi: (dst >> 32) as u32,
            bytes_lo: bytes as u32,
            bytes_hi: (bytes >> 32) as u32,
        };
        let pack = crate::model::abi::ArgPack::new(std::slice::from_ref(&args));
        let blocks = (bytes / 16 / 256).clamp(1, 1024) as u32;
        let config = LaunchConfig {
            grid_dim: (blocks, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut call = stream.launch_builder(&function);
        call.arg(&pack);
        unsafe { call.launch(config)? };
        Ok(())
    }

    /// Launches `k_xfer` on shard `side`'s `stream` (one of this pair's): `rows` rows of `words`
    /// f32, `src_stride`/`dst_stride` words apart. Binds the thread to that shard.
    fn xfer(
        &self,
        side: usize,
        stream: &Stream,
        src: u64,
        dst: u64,
        words: u32,
        rows: u32,
        src_stride: u32,
        dst_stride: u32,
    ) -> crate::Result<()> {
        debug_assert!(std::ptr::eq(stream, self.stream[side].as_ref()));
        debug_assert!(words.is_multiple_of(4) && src_stride.is_multiple_of(4) && dst_stride.is_multiple_of(4));
        self.ctx[side].bind_to_thread()?;
        let function = {
            let mut shared = self.shared.borrow_mut();
            if shared.xfer_fn[side].is_none() {
                let module = compile_module(&self.ctx[side], XFER_KERNEL)?;
                shared.xfer_fn[side] = Some(module.load_function("k_xfer")?);
            }
            shared.xfer_fn[side].clone().expect("just set")
        };
        let args = XferArgs {
            src_lo: src as u32,
            src_hi: (src >> 32) as u32,
            dst_lo: dst as u32,
            dst_hi: (dst >> 32) as u32,
            words,
            rows,
            src_stride,
            dst_stride,
        };
        let pack = crate::model::abi::ArgPack::new(std::slice::from_ref(&args));
        let config = LaunchConfig {
            grid_dim: ((words / 4).div_ceil(256) as u32, rows.max(1), 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut call = stream.launch_builder(&function);
        call.arg(&pack);
        unsafe { call.launch(config)? };
        Ok(())
    }

    /// Launches `k_xfer_many` on shard `side`'s `stream`: up to `XFER_GROUPS` row groups, each
    /// `(source, destination, words per row, rows, source stride, destination stride)` in f32
    /// words (multiples of four). Binds the thread to that shard.
    fn xfer_many(
        &self,
        side: usize,
        stream: &Stream,
        groups: &[(u64, u64, u32, u32, u32, u32)],
    ) -> crate::Result<()> {
        debug_assert!(std::ptr::eq(stream, self.stream[side].as_ref()));
        let mut args = XferManyArgs {
            src: [0; XFER_GROUPS],
            dst: [0; XFER_GROUPS],
            words: [0; XFER_GROUPS],
            rows: [0; XFER_GROUPS],
            src_stride: [0; XFER_GROUPS],
            dst_stride: [0; XFER_GROUPS],
            groups: groups.len() as u32,
            _pad: 0,
        };
        debug_assert!(groups.len() <= XFER_GROUPS);
        let (mut words, mut rows) = (0, 1);
        for (i, &(src, dst, w, r, ss, ds)) in groups.iter().enumerate() {
            debug_assert!(w.is_multiple_of(4) && ss.is_multiple_of(4) && ds.is_multiple_of(4));
            args.src[i] = src;
            args.dst[i] = dst;
            args.words[i] = w;
            args.rows[i] = r;
            args.src_stride[i] = ss;
            args.dst_stride[i] = ds;
            words = words.max(w);
            rows = rows.max(r);
        }
        self.ctx[side].bind_to_thread()?;
        let function = {
            let mut shared = self.shared.borrow_mut();
            if shared.xfer_many_fn[side].is_none() {
                let module = compile_module(&self.ctx[side], XFER_MANY_KERNEL)?;
                shared.xfer_many_fn[side] = Some(module.load_function("k_xfer_many")?);
            }
            shared.xfer_many_fn[side].clone().expect("just set")
        };
        let pack = crate::model::abi::ArgPack::new(std::slice::from_ref(&args));
        let config = LaunchConfig {
            grid_dim: ((words / 4).div_ceil(256).max(1) as u32, rows, groups.len().max(1) as u32),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut call = stream.launch_builder(&function);
        call.arg(&pack);
        unsafe { call.launch(config)? };
        Ok(())
    }

    /// Staging slots per shard for eager crossings: 1 keeps the guarded single buffer, more
    /// lets the pipelined prefill keep several crossings in flight per direction.
    pub(crate) fn set_stage_slots(&mut self, slots: usize) -> crate::Result<()> {
        let slots = slots.max(1);
        if self.scattered.borrow()[0].len() != slots {
            let mut scattered = self.scattered.borrow_mut();
            for side in 0..2 {
                scattered[side] = (0..slots)
                    // Recorded on the destination `1 - side`, waited on by `side`.
                    .map(|_| self.ctx[1 - side].new_event(Some(DISABLE_TIMING)))
                    .collect::<std::result::Result<_, Error>>()?;
            }
        }
        self.stage_slots.set(slots);
        Ok(())
    }

    /// Before shard `from`'s next staging gather with several slots: orders the source stream
    /// behind the destination's scatter of the gather `stage_slots` back, which used the same
    /// slot. `Ok(false)` with a single slot (the caller applies `staging_needs_guard`).
    pub(crate) fn order_gather(&self, from: usize, source: &Stream, target: &Stream) -> crate::Result<bool> {
        let slots = self.stage_slots.get();
        if slots == 1 {
            return Ok(false);
        }
        let mut gathers = self.gathers.get();
        let index = gathers[from];
        gathers[from] = index + 1;
        self.gathers.set(gathers);
        if index >= slots {
            // The event lives on the destination's context: record there, wait here.
            let scattered = self.scattered.borrow();
            let event = &scattered[from][index % slots];
            event.record(target)?;
            source.wait(event)?;
        }
        Ok(true)
    }

    /// Default: a staggered gather's slot guard waits only for the scatter that freed its own
    /// slot, not for the destination's progress. `INKSPREN_STAGGER_PRECISE_SLOT_GUARD=0`
    /// restores the barrier (`order_gather`).
    fn precise_slot_guard() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| !std::env::var_os("INKSPREN_STAGGER_PRECISE_SLOT_GUARD").is_some_and(|v| v == "0"))
    }

    /// Staggered decode with the precise slot guard: numbers the crossing of shard `from` and
    /// order its stream behind the scatter that freed the staging slot it takes next (the
    /// event `cross_scatter` records there); nothing with a single slot.
    fn order_slot(&self, from: usize, source: &Stream) -> crate::Result<()> {
        let slots = self.stage_slots.get();
        if slots == 1 {
            return Ok(());
        }
        let index = {
            let mut gathers = self.gathers.get();
            let index = gathers[from];
            gathers[from] = index + 1;
            self.gathers.set(gathers);
            index
        };
        if index >= slots {
            let event = &self.scattered.borrow()[from][index % slots];
            source.wait(event)?;
        }
        Ok(())
    }

    /// After a staging scatter from shard `from` with several slots: the destination has read
    /// the slot, so the gather `stage_slots` later may refill it.
    pub(crate) fn scatter_done(&self, from: usize, target: &Stream) -> crate::Result<()> {
        let slots = self.stage_slots.get();
        if slots == 1 {
            return Ok(());
        }
        let index = self.gathers.get()[from] - 1;
        self.scattered.borrow()[from][index % slots].record(target)?;
        Ok(())
    }

    /// Events per source shard in `gathered`: one per step in flight.
    const GATHER_EVENTS: usize = crate::device::whole_decode::STAGGER_MEMBERS;

    /// Gather half of an eager crossing for the staggered replay: orders the source behind
    /// the scatter that frees its staging slot, then gathers `groups` into it and records
    /// the event the destination will wait for. Returns the staging base and the event
    /// slot for `cross_scatter`. Binds the thread to the source shard.
    pub(crate) fn cross_gather(
        &self,
        from: usize,
        source: &Stream,
        target: &Stream,
        groups: &[(u64, u32, u32, u32)],
    ) -> crate::Result<Option<(u64, usize)>> {
        // `order_gather` numbers this crossing; with several staging slots it also makes the
        // source wait for the destination's progress so far (a barrier once the host runs
        // ahead), unless the slot guard is precise.
        let barrier = if Self::precise_slot_guard() {
            self.order_slot(from, source)?;
            false
        } else {
            self.order_gather(from, source, target)?
        };
        // Only a single staging slot needs the extra guard: with several, every slot's reuse is
        // already ordered behind its own scatter (`order_slot`, or the barrier above).
        if !barrier && self.stage_slots.get() == 1 && self.staging_needs_guard(from) {
            // Recorded on the destination, waited on here: the source's staging buffer is
            // free once the destination's last scatter from it has run.
            let event = {
                let mut guards = self.guard_event.borrow_mut();
                if guards[from].is_none() {
                    guards[from] = Some(std::sync::Arc::new(target.context().new_event(Some(DISABLE_TIMING))?));
                }
                std::sync::Arc::clone(guards[from].as_ref().unwrap())
            };
            event.record(target)?;
            source.wait(&event)?;
        }
        if barrier {
            crate::schedule::stagger_trace::mark("stall", from, source)?;
        }
        crate::schedule::stagger_trace::mark("g0", from, source)?;
        let Some(base) = self.stage_groups(source, groups, false)?.into_iter().next() else {
            return Ok(None);
        };
        let index = {
            let mut counts = self.inflight.get();
            let index = counts[from];
            counts[from] = index + 1;
            self.inflight.set(counts);
            index
        };
        let event = {
            let mut pool = self.gathered.borrow_mut();
            while pool[from].len() <= index % Self::GATHER_EVENTS {
                pool[from].push(std::sync::Arc::new(source.context().new_event(Some(DISABLE_TIMING))?));
            }
            std::sync::Arc::clone(&pool[from][index % Self::GATHER_EVENTS])
        };
        event.record(source)?;
        crate::schedule::stagger_trace::mark("g1", from, source)?;
        Ok(Some((base, index)))
    }

    /// Scatter half of an eager crossing for the staggered replay: the destination waits
    /// for the gather `slot` of `cross_gather`, copies the rows into `targets` (same order
    /// and sizes as the gather's groups) and releases the staging slot. Binds the thread
    /// to `target`.
    pub(crate) fn cross_scatter(
        &self,
        from: usize,
        target: &Stream,
        groups: &[(u64, u32, u32, u32)],
        targets: &[(u64, u32, u32, u32)],
        staged: u64,
        slot: usize,
    ) -> crate::Result<()> {
        let event = std::sync::Arc::clone(&self.gathered.borrow()[from][slot % Self::GATHER_EVENTS]);
        target.wait(&event)?;
        crate::schedule::stagger_trace::mark("w", 1 - from, target)?;
        let mut copies = Vec::with_capacity(targets.len());
        let mut offset = 0usize;
        for (target, (_, words, rows, _)) in targets.iter().zip(groups) {
            copies.push((target.0, staged + offset as u64, *words, *rows, target.3));
            offset += *words as usize * *rows as usize * 4;
        }
        self.copy_rows_many(target, &copies)?;
        crate::schedule::stagger_trace::mark("x", 1 - from, target)?;
        if Self::precise_slot_guard() && self.stage_slots.get() > 1 {
            // The destination has read this gather's slot: the next one taking it may refill it.
            self.scattered.borrow()[from][slot % self.stage_slots.get()].record(target).map_err(Into::into)
        } else {
            self.scatter_done(from, target)
        }
    }

    /// The exportable staging buffer of shard `side`, grown (power of two, never freed) to hold
    /// `bytes`; binds the thread to that shard.
    fn stage(&self, side: usize, bytes: usize, pinned: bool) -> crate::Result<u64> {
        if pinned {
            let (ptr, len) = self.pinned_stage.borrow()[side];
            if ptr != 0 {
                // Sized once by `warm_crossing` for every decode and verify crossing.
                return if len >= bytes { Ok(ptr) } else { Err(Error(sys::hipError_t::hipErrorOutOfMemory).into()) };
            }
            let ptr = self.malloc_shared(side, bytes)?;
            self.pinned_stage.borrow_mut()[side] = (ptr, bytes);
            return Ok(ptr);
        }
        let slot = if self.stage_slots.get() == 1 {
            0
        } else {
            self.gathers.get()[side] % self.stage_slots.get()
        };
        let mut stage = self.stage.borrow_mut();
        while stage[side].len() <= slot {
            stage[side].push((0, 0));
        }
        let (ptr, len) = stage[side][slot];
        if len >= bytes {
            return Ok(ptr);
        }
        let len = bytes.max(1 << 16).next_power_of_two();
        let ptr = self.malloc_shared(side, len)?;
        stage[side][slot] = (ptr, len);
        // The other slots take their first crossing mid-pipeline: map them now, so no
        // allocation sits between the gathers of a pipelined prefill.
        for other in 0..self.stage_slots.get().min(stage[side].len()) {
            if other != slot && stage[side][other].1 < bytes {
                stage[side][other] = (self.malloc_shared(side, len)?, len);
            }
        }
        Ok(ptr)
    }

    /// Gathers groups `(src address, words per row, rows, src stride in words)` from `from`'s
    /// shard into consecutive slots of that shard's packed staging buffer on `from` (the fixed
    /// one when `pinned`, for a scatter captured into a graph); returns each group's staging
    /// address. Binds the thread to that shard.
    pub(crate) fn stage_groups(
        &self,
        from: &Stream,
        groups: &[(u64, u32, u32, u32)],
        pinned: bool,
    ) -> crate::Result<Vec<u64>> {
        let side = self.side_of(from);
        let sizes: Vec<usize> = groups.iter().map(|&(_, w, r, _)| w as usize * r as usize * 4).collect();
        let base = self.stage(side, sizes.iter().sum(), pinned)?;
        let mut staged = Vec::with_capacity(groups.len());
        let mut packed = Vec::with_capacity(groups.len());
        let mut offset = 0usize;
        for (&(src, words, rows, src_stride), size) in groups.iter().zip(&sizes) {
            let stage = base + offset as u64;
            packed.push((src, stage, words, rows, src_stride, words));
            offset += size;
            staged.push(stage);
        }
        for chunk in packed.chunks(XFER_GROUPS) {
            self.xfer_many(side, from, chunk)?;
        }
        Ok(staged)
    }

    /// Dma-buf copy of staged rows into several destinations on `to`'s shard, one launch:
    /// each `(destination, staging address, words, rows, destination stride)`. Only the
    /// dma-buf transport is supported; the thread ends bound to `to`'s shard.
    pub(crate) fn copy_rows_many(
        &self,
        to: &Stream,
        targets: &[(u64, u64, u32, u32, u32)],
    ) -> crate::Result<()> {
        if self.transport != PeerTransport::Dmabuf {
            return Err(Error(sys::hipError_t::hipErrorInvalidValue).into());
        }
        let to_side = self.side_of(to);
        let mut groups = Vec::with_capacity(targets.len());
        for &(dst, stage, words, rows, dst_stride) in targets {
            let remote = self.peer_address(to_side, stage)?;
            groups.push((remote, dst, words, rows, words, dst_stride));
        }
        for chunk in groups.chunks(XFER_GROUPS) {
            self.xfer_many(to_side, to, chunk)?;
        }
        Ok(())
    }

    /// Whether the staging buffer of source shard `from` must first be ordered behind the
    /// destination's last read: only when the previous crossing ran the same way (an
    /// opposite-direction crossing already waited on that read). Records this crossing.
    pub(crate) fn staging_needs_guard(&self, from: usize) -> bool {
        let needed = self.last_source.get() != Some(1 - from);
        self.last_source.set(Some(from));
        needed
    }

    /// Dma-buf copy of the staged rows into `dst` on `to`'s shard (rows `dst_stride` words
    /// apart). Only the dma-buf transport is supported; the thread ends bound to `to`'s shard.
    pub(crate) fn copy_rows(
        &self,
        to: &Stream,
        dst: u64,
        stage: u64,
        words: u32,
        rows: u32,
        dst_stride: u32,
    ) -> crate::Result<()> {
        if self.transport != PeerTransport::Dmabuf {
            return Err(Error(sys::hipError_t::hipErrorInvalidValue).into());
        }
        let to_side = self.side_of(to);
        let remote = self.peer_address(to_side, stage)?;
        self.xfer(to_side, to, remote, dst, words, rows, words, dst_stride)
    }

    /// Probes the dma-buf mapping with a byte-exact 46 KiB copy in each direction. Sets    /// nothing: the caller records the outcome. Every driver error is returned rather than
    /// ignored, so a failed probe leaves the path unselected and nothing else behind.
    fn probe_dmabuf(&mut self) -> crate::Result<bool> {
        let bytes = 46 << 10;
        let buf = [self.malloc_shared(0, bytes)?, self.malloc_shared(1, bytes)?];
        let pattern: Vec<u8> = (0..bytes).map(|i| (i * 7 % 251) as u8).collect();
        let zeros = vec![0u8; bytes];
        let mut ok = true;
        for to in 0..2 {
            let from = 1 - to;
            self.ctx[from].bind_to_thread()?;
            unsafe { result::memcpy_htod_sync(buf[from], &pattern)? };
            self.ctx[to].bind_to_thread()?;
            unsafe { result::memcpy_htod_sync(buf[to], &zeros)? };
            self.copy_dmabuf(buf[to], buf[from], bytes, &self.stream[to])?;
            self.stream[to].synchronize()?;
            let mut back = vec![0u8; bytes];
            self.ctx[to].bind_to_thread()?;
            unsafe { result::memcpy_dtoh_sync(&mut back, buf[to])? };
            ok &= back == pattern;
        }
        Ok(ok)
    }

    /// Compiles the row-transfer kernels on both shards and sizes each staging buffer for
    /// `bytes`, so the first crossing pays neither. Ends with the thread bound to shard 1.
    pub(crate) fn warm_crossing(&mut self, bytes: usize) -> crate::Result<()> {
        for side in 0..2 {
            self.ctx[side].bind_to_thread()?;
            let module = compile_module(&self.ctx[side], XFER_KERNEL)?;
            let function = module.load_function("k_xfer")?;
            self.shared.borrow_mut().xfer_fn[side] = Some(function);
            let module = compile_module(&self.ctx[side], XFER_MANY_KERNEL)?;
            let function = module.load_function("k_xfer_many")?;
            self.shared.borrow_mut().xfer_many_fn[side] = Some(function);
            self.stage(side, bytes, false)?;
            // Every decode (1 row) and verify (<= WIDTH rows) crossing fits: nine vectors,
            // two taps and the signal bus per row.
            self.stage(side, 9 * 8 * 2304 * 4 + 3 * 8 * 2304 * 2 + 1024, true)?;
        }
        Ok(())
    }

    /// `hipDeviceCanAccessPeer` in both directions, without enabling anything.
    #[allow(dead_code)] // kept for the native and bounce transports
    pub(crate) fn peer_access_supported(&self) -> std::result::Result<[bool; 2], Error> {
        let mut supported = [false; 2];
        for (from, to) in [(0usize, 1usize), (1, 0)] {
            self.ctx[from].bind_to_thread()?;
            let (a, b) = (self.ctx[from].ordinal(), self.ctx[to].ordinal());
            supported[from] = result::device::can_access_peer(a as i32, b as i32)?;
        }
        Ok(supported)
    }

    /// Enables HIP peer access in both directions with `hipDeviceEnablePeerAccess`; the only
    /// caller is `select_transport` under `INK_PEER_TRANSPORT=native`. "Already enabled" counts
    /// as success. Returns whether both directions are on, printing why not otherwise.
    fn enable_peer_access(&mut self) -> crate::Result<bool> {
        self.peer = false;
        for (from, to) in [(0usize, 1usize), (1, 0)] {
            let (a, b) = (self.ctx[from].ordinal(), self.ctx[to].ordinal());
            self.ctx[from].bind_to_thread()?;
            match result::device::can_access_peer(a as i32, b as i32) {
                Ok(true) => {}
                Ok(false) => {
                    eprintln!("[inkspren] HIP peer access GPU {a} -> GPU {b}: not supported");
                    return Ok(false);
                }
                Err(error) => return Err(error.into()),
            }
            if let Err(error) = result::device::enable_peer_access(b as i32, 0) {
                if !peer_already_enabled(&error) {
                    eprintln!("[inkspren] HIP peer access GPU {a} -> GPU {b}: {error}");
                    return Ok(false);
                }
            }
        }
        self.peer = true;
        Ok(true)
    }

    /// Verifies `hipMemcpyPeerAsync` byte-exact in both directions on `malloc_shared` memory,
    /// which carries an access entry for the peer whenever `peer` is set. Safe by construction:
    /// with peer access on, that copy reads the peer's address directly and faults on memory
    /// without such an entry, which is exactly what `copy_with` refuses.
    fn probe_native(&mut self) -> crate::Result<bool> {
        let bytes = 46 << 10;
        let buf = [self.malloc_shared(0, bytes)?, self.malloc_shared(1, bytes)?];
        let pattern: Vec<u8> = (0..bytes).map(|i| (i * 7 % 251) as u8).collect();
        let zeros = vec![0u8; bytes];
        let mut ok = true;
        for to in 0..2 {
            let from = 1 - to;
            self.ctx[from].bind_to_thread()?;
            unsafe { result::memcpy_htod_sync(buf[from], &pattern)? };
            self.ctx[to].bind_to_thread()?;
            unsafe { result::memcpy_htod_sync(buf[to], &zeros)? };
            self.record_then_wait(&self.stream[from], &self.stream[to])?;
            self.copy_peer(buf[to], buf[from], bytes, &self.stream[to])?;
            self.sync()?;
            let mut back = vec![0u8; bytes];
            self.ctx[to].bind_to_thread()?;
            unsafe { result::memcpy_dtoh_sync(&mut back, buf[to])? };
            ok &= back == pattern;
        }
        Ok(ok)
    }

    /// Resolves `request` into the transport `copy` uses, printing why. `Bounce` is taken as is.
    /// `Auto` and `Dmabuf` take the dma-buf mapping when its probe is byte-exact, else the
    /// bounce; HIP peer access stays off. `Native` is the only case that enables HIP peer access,
    /// and is taken only when `hipMemcpyPeerAsync` then verifies byte-exact; otherwise it degrades
    /// to the `Auto` choice. The thread ends on shard 1.
    pub(crate) fn select_transport(&mut self, request: TransportRequest) -> crate::Result<PeerTransport> {
        if request == TransportRequest::Bounce {
            eprintln!("[inkspren] peer transport: bounce (INK_PEER_TRANSPORT=bounce; nothing probed, HIP peer access left off)");
            self.transport = PeerTransport::Bounce;
            return Ok(self.transport);
        }
        if request == TransportRequest::Native {
            let enabled = self.enable_peer_access()?;
            eprintln!("[inkspren] native peer transport requested: HIP peer access enabled in both directions: {enabled}");
            if enabled && self.probe_native()? {
                self.dmabuf_ok = self.probe_dmabuf()?;
                eprintln!("[inkspren] peer transport: native (INK_PEER_TRANSPORT=native; hipMemcpyPeer byte-exact both directions; dma-buf mapping byte-exact: {})", self.dmabuf_ok);
                self.transport = PeerTransport::Native;
                return Ok(self.transport);
            }
            eprintln!("[inkspren] native peer transport unusable; falling back to auto");
        }
        self.dmabuf_ok = self.probe_dmabuf()?;
        let chosen = if self.dmabuf_ok { PeerTransport::Dmabuf } else { PeerTransport::Bounce };
        eprintln!(
            "[inkspren] peer transport: {chosen:?} (INK_PEER_TRANSPORT={request:?}; dma-buf mapping byte-exact: {}; HIP peer access enabled: {})",
            self.dmabuf_ok, self.peer
        );
        self.transport = chosen;
        Ok(chosen)
    }

    /// Whether `copy_with` may use `transport`: the bounce always; the dma-buf mapping after
    /// its probe; native after HIP peer access was enabled and verified.
    #[allow(dead_code)] // kept for the native and bounce transports
    pub(crate) fn transport_available(&self, transport: PeerTransport) -> bool {
        match transport {
            PeerTransport::Bounce => true,
            PeerTransport::Dmabuf => self.dmabuf_ok,
            PeerTransport::Native => self.peer,
        }
    }

    #[allow(dead_code)] // kept for the native and bounce transports
    fn bounce(&self, bytes: usize) -> std::result::Result<std::cell::RefMut<'_, BounceBuffer>, Error> {
        if self.bounce.borrow().as_ref().is_some_and(|buffer| buffer.len >= bytes) {
            return Ok(std::cell::RefMut::map(self.bounce.borrow_mut(), |b| b.as_mut().unwrap()));
        }
        // Grow: replace the old buffer, after its last reader is done with it.
        if self.bounce.borrow_mut().take().is_some() {
            for (side, idle) in self.idle.borrow().iter().enumerate() {
                if let Some(idle) = idle {
                    self.stream[side].wait(idle)?;
                    sync_raw_stream(&self.stream[side])?;
                }
            }
        }
        // Allocate on shard 0 (binding the thread).
        let ctx = self.ctx[0].clone();
        ctx.bind_to_thread()?;
        let len = bytes.max(1 << 20);
        let ptr = result::malloc_host(len, 0)?.cast::<u8>();
        assert!(!ptr.is_null());
        *self.bounce.borrow_mut() = Some(BounceBuffer {
            ptr,
            len,
            ctx: ctx.clone(),
        });
        Ok(std::cell::RefMut::map(self.bounce.borrow_mut(), |slot: &mut Option<BounceBuffer>| {
            slot.as_mut().unwrap()
        }))
    }

    /// `hipMemcpyPeerAsync`: direct when peer access is enabled, staged through host
    /// memory by the driver otherwise. `stream` is the destination's, the source is the
    /// other device. Binds to `stream`'s device.
    pub(crate) fn copy_peer(&self, dst: u64, src: u64, bytes: usize, stream: &Stream) -> crate::Result<()> {
        bind_stream_device(stream)?;
        let (dst_dev, src_dev) = self.sides(stream);
        unsafe {
            result::memcpy_peer_async(dst, dst_dev as i32, src, src_dev as i32, bytes, stream.hip_stream())?
        };
        Ok(())
    }

    /// Host bounce: D2H from the source device's stream, then H2D on the destination's,
    /// with the cross-device event wait in between. Binds each device in turn; the
    /// thread ends on the destination device. The bounce buffer is reused and is
    /// protected by an event recorded after each H2D; only one copy is in flight.
    #[allow(dead_code)] // kept for the native and bounce transports
    pub(crate) fn copy_bounce(&self, dst: u64, src: u64, bytes: usize, from: &Stream, to: &Stream) -> crate::Result<()> {
        let to_side = self.side_of(to);
        let from_side = 1 - to_side;
        assert!(std::ptr::eq(self.stream[from_side].as_ref(), from), "copy_bounce: not a pair crossing");
        let buffer = self.bounce(bytes)?;
        bind_stream_device(from)?;
        // The previous reader of the bounce buffer may be on the other device.
        if let Some(idle) = &self.idle.borrow()[to_side] {
            from.wait(idle)?;
        }
        let host = unsafe { std::slice::from_raw_parts_mut(buffer.ptr, bytes) };
        unsafe { result::memcpy_dtoh_async(host, src, from.hip_stream())? };
        self.record_then_wait(from, to)?;
        unsafe { result::memcpy_htod_async(dst, host, to.hip_stream())? };
        drop(buffer);
        let idle = self.idle_event(to_side)?;
        idle.record(to)?;
        Ok(())
    }

    /// The reusable bounce-buffer "last reader" event of shard `side`, created on demand.
    #[allow(dead_code)] // kept for the native and bounce transports
    fn idle_event(&self, side: usize) -> std::result::Result<std::cell::RefMut<'_, Event>, Error> {
        let mut idle = self.idle.borrow_mut();
        if idle[side].is_none() {
            idle[side] = Some(self.ctx[side].new_event(Some(DISABLE_TIMING))?);
        }
        Ok(std::cell::RefMut::map(idle, |events| events[side].as_mut().unwrap()))
    }

    /// Cross-device copy on the selected transport. After it returns, `to` is ordered after
    /// everything previously queued on `from`.
    #[allow(dead_code)] // kept for the native and bounce transports
    pub(crate) fn copy(&self, dst: u64, src: u64, bytes: usize, from: &Stream, to: &Stream) -> crate::Result<()> {
        self.copy_with(self.transport, dst, src, bytes, from, to)
    }

    /// Cross-device copy on `transport`, after ordering `to` behind `from`. Refuses (plain
    /// error, no GPU fault) a transport that was not validated by `select_transport`, and a
    /// native copy whose source is not a `malloc_shared` allocation: with HIP peer access on,
    /// `hipMemcpyPeer` reads the peer's address directly and only those allocations are known
    /// to be mapped there.
    #[allow(dead_code)] // kept for the native and bounce transports
    pub(crate) fn copy_with(&self, transport: PeerTransport, dst: u64, src: u64, bytes: usize, from: &Stream, to: &Stream) -> crate::Result<()> {
        let unavailable = || crate::Result::Err(Error(sys::hipError_t::hipErrorInvalidValue).into());
        if !self.transport_available(transport) {
            return unavailable();
        }
        if transport == PeerTransport::Bounce {
            return self.copy_bounce(dst, src, bytes, from, to);
        }
        if transport == PeerTransport::Native
            && !self.shared.borrow().exports.iter().any(|(_, base, _, size)| {
                src >= *base && src < *base + *size as u64
            })
        {
            return unavailable();
        }
        self.record_then_wait(from, to)?;
        match transport {
            PeerTransport::Native => self.copy_peer(dst, src, bytes, to),
            _ => self.copy_dmabuf(dst, src, bytes, to),
        }
    }

    /// Event recorded on `from` (its device) and waited on by `to` (its device); the
    /// thread ends bound to `to`'s device. The event is reused per source device, so a
    /// later crossing on the same source re-records it (earlier waits keep their snapshot).
    pub(crate) fn record_then_wait(&self, from: &Stream, to: &Stream) -> crate::Result<()> {
        let side = self.side_of(from);
        let mut cross = self.cross.borrow_mut();
        if cross[side].is_none() {
            cross[side] = Some(from.context().new_event(Some(DISABLE_TIMING))?);
        }
        let event = cross[side].as_ref().unwrap();
        event.record(from)?;
        to.wait(event)?;
        Ok(())
    }

    /// Drains both streams; ends bound to device 1.
    pub(crate) fn sync(&self) -> crate::Result<()> {
        sync_raw_stream(&self.stream[0])?;
        sync_raw_stream(&self.stream[1])?;
        Ok(())
    }

    /// Free VRAM in bytes on shard `i`; binds the thread to it.
    #[allow(dead_code)] // kept for the native and bounce transports
    pub(crate) fn free_vram(&self, i: usize) -> Option<u64> {
        device_free_vram(&self.ctx[i])
    }

    /// Shard index of one of this pair's streams.
    fn side_of(&self, stream: &Stream) -> usize {
        let side = self
            .stream
            .iter()
            .position(|s| std::ptr::eq(s.as_ref(), stream))
            .expect("ShardPair: foreign stream");
        debug_assert!(stream.context().ordinal() == self.ctx[side].ordinal());
        side
    }

    /// (destination, source) device ordinals for a peer copy issued on `stream`, the destination's.
    fn sides(&self, stream: &Stream) -> (usize, usize) {
        let dst = self.side_of(stream);
        (self.ctx[dst].ordinal(), self.ctx[1 - dst].ordinal())
    }
}

impl Drop for ShardPair {
    /// Frees the dma-buf state: both streams are drained first, then every import (one unmap
    /// per mapped range, its reservation, its handle) on the device that mapped it, then every
    /// export (unmap, reservation, handle) on its owner. Imports go first so nothing still
    /// references an allocation when it is released. Errors are recorded on the owning context
    /// (see `Context::check_err`), never unwound: this runs during drop.
    fn drop(&mut self) {
        for side in 0..2 {
            if self.ctx[side].bind_to_thread().is_err() {
                continue;
            }
            self.ctx[side].record_err(sync_raw_stream(&self.stream[side]));
        }
        let mut shared = self.shared.borrow_mut();
        let maps = std::mem::take(&mut shared.maps);
        let exports = std::mem::take(&mut shared.exports);
        drop(shared);
        for ((reader, _, _), import) in maps {
            let ctx = &self.ctx[reader];
            if ctx.bind_to_thread().is_err() {
                continue;
            }
            ctx.record_err(unsafe { import.release() });
        }
        for (side, base, handle, size) in exports {
            let ctx = &self.ctx[side];
            if ctx.bind_to_thread().is_err() {
                continue;
            }
            ctx.record_err(unsafe { unmap_and_free(base as *mut c_void, size) });
            ctx.record_err(unsafe { sys::hipMemRelease(handle).result() });
        }
    }
}

#[allow(dead_code)] // consumed by the split engine (INK_ROCM_DEVICES)
/// `hipEventDisableTiming` (hip_event.h): the crossing events only order work.
const DISABLE_TIMING: u32 = 0x2;
#[allow(dead_code)]
pub(crate) const Q4_FEATURE_ERROR: &str =
    "Q4_K_M requires a build with --features rocm-q4 (or default features)";
#[allow(dead_code)]
pub(crate) const IQ3_FEATURE_ERROR: &str =
    "IQ3 requires a build with --features rocm-iq3 (or default features)";

#[cfg(test)]
mod unit_tests {
    use super::{apu_effective_free, arch_matches_compiled};

    #[test]
    fn arch_matches_single_and_multi_target_lists() {
        assert!(arch_matches_compiled("gfx1151", "gfx1151"));
        assert!(arch_matches_compiled("gfx1151:sramecc-:xnack-", "gfx1151"));
        assert!(arch_matches_compiled("gfx1151:xnack-", "gfx1201, gfx1151"));
        assert!(arch_matches_compiled("gfx1201", "gfx1201,gfx1151"));
        assert!(!arch_matches_compiled("gfx1151", "gfx1201"));
        assert!(!arch_matches_compiled("gfx1100", "gfx1201,gfx1151"));
        assert!(!arch_matches_compiled("", "gfx1151"));
        assert!(!arch_matches_compiled(":xnack-", "gfx1151"));
    }

    #[test]
    fn apu_free_handles_uma_carveout_and_unified_hip_reporting() {
        const MIB: usize = 1 << 20;
        const GIB: usize = 1 << 30;

        // Strix Halo 512 MiB UMA carveout reported by hipMemGetInfo -> ignore carveout, use min(gtt, MemAvailable).
        assert_eq!(
            apu_effective_free(31 * MIB, 512 * MIB, 512 * MIB, 91 * GIB, Some(69 * GIB)),
            (69 * GIB, 69 * GIB)
        );
        // Unified pool reported by hipMemGetInfo (> 2x vram_total), hip_free > apu_free -> clamp to apu_free.
        assert_eq!(
            apu_effective_free(90 * GIB, 125 * GIB, 512 * MIB, 91 * GIB, Some(69 * GIB)),
            (69 * GIB, 69 * GIB)
        );
        // Unified pool reported by hipMemGetInfo, hip_free < apu_free -> keep hip_free as lower bound.
        assert_eq!(
            apu_effective_free(40 * GIB, 125 * GIB, 512 * MIB, 91 * GIB, Some(69 * GIB)),
            (40 * GIB, 69 * GIB)
        );
        // Missing /proc/meminfo falls back to gtt_free.
        assert_eq!(
            apu_effective_free(31 * MIB, 512 * MIB, 512 * MIB, 91 * GIB, None),
            (91 * GIB, 91 * GIB)
        );
    }
}
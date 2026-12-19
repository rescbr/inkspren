// Cross-shard handoff spike (plan "device-fed step scheduler", Phase A: A1-A5 and A9).
// Ping-pong between the two shards with a data check on every handoff, for each mechanism
// that could replace the host between blocks. Each case runs in its own child process with
// a watchdog, because a wait that never releases is a hang and is a result, not a failure:
//   cargo test --release --locked -p inkspren-gpu --features rocm,iq3,q4,serve,cartridge --lib handoff_spike -- --ignored --nocapture --test-threads=1
// INK_HANDOFF_CASE=<substring> keeps matching cases; INK_HANDOFF_STEPS=<n> handoffs per
// batch (max 1024); INK_HANDOFF_BATCHES=<n> batches per case.
use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::OnceLock;
use std::sync::Arc;
use std::time::{Duration, Instant};

use rocmrc::hip::sys;

use super::{
    add_graph_node, compile_module, destroy_graph, destroy_graph_exec, instantiate_graph,
    launch_graph, malloc_sync, new_graph, raw_stream_ptr, split_devices, Function,
    LaunchConfig, RawGraph, RawGraphExec, RawGraphNode, ShardPair,
};

const SLOT_BYTES: usize = 64;
const SEQ_BYTES: usize = 4096;
const DISABLE_TIMING: u32 = 0x2;
const WAIT_GTE: u32 = 0x0;
const ANY_ORDER: u32 = 0x01;
const SIGNAL_MEMORY: u32 = 0x2;
const WATCHDOG_SECS: u64 = 10;
const SPIN_GRID: u32 = 512;
const SPIN_BLOCK: u32 = 256;
const SPIN_ITERS: u32 = 1000;
const CHAIN: u32 = 500;

const KERNELS: &str = r#"
extern "C" __global__ void k_produce(unsigned long long base, unsigned long long flag,
                                     unsigned slot, unsigned gen, unsigned spin, unsigned fence,
                                     unsigned long long* stamp, unsigned idx) {
  if (threadIdx.x != 0) return;
  if (stamp) stamp[idx * 2] = clock64();
  unsigned long long* p = (unsigned long long*)(base + 4096 + (size_t)slot * 64);
  unsigned long long v = 0x9E3779B97F4A7C15ull * (unsigned long long)(gen + 1);
  for (int w = 0; w < 8; ++w) { v ^= v << 13; v ^= v >> 7; v ^= v << 17; p[w] = v; }
  if (fence) __threadfence_system(); else __threadfence();
  for (unsigned i = 0; i < spin; ++i) { v ^= v << 13; v ^= v >> 7; }
  *((volatile unsigned*)flag + slot) = gen;
  if (stamp) stamp[idx * 2 + 1] = clock64();
}
extern "C" __global__ void k_consume(unsigned long long base, unsigned long long flag,
                                     unsigned slot, unsigned gen, unsigned* errs,
                                     unsigned long long* stamp, unsigned idx) {
  if (threadIdx.x != 0) return;
  if (stamp) stamp[idx] = clock64();
  unsigned s = *((volatile unsigned*)flag + slot);
  if (s != gen) { atomicAdd(errs, 1u); return; }
  const volatile unsigned long long* p = (const volatile unsigned long long*)(base + 4096 + (size_t)slot * 64);
  unsigned long long v = 0x9E3779B97F4A7C15ull * (unsigned long long)(gen + 1);
  for (int w = 0; w < 8; ++w) {
    v ^= v << 13; v ^= v >> 7; v ^= v << 17;
    if (p[w] != v) { atomicAdd(errs + 1, 1u); return; }
  }
}
extern "C" __global__ void k_set(unsigned* flag, unsigned value) {
  if (threadIdx.x == 0 && blockIdx.x == 0) *((volatile unsigned*)flag + blockIdx.y) = value;
}
extern "C" __global__ void k_spin(float* out, unsigned n, unsigned long long* stamp, unsigned idx) {
  float a = (float)(threadIdx.x & 7) * 1e-7f, b = 1.0000001f;
  if (stamp && threadIdx.x == 0 && blockIdx.x == 0) stamp[idx * 2] = clock64();
  for (unsigned i = 0; i < n; ++i) a = fmaf(a, b, 0.5f);
  if (stamp && threadIdx.x == 0 && blockIdx.x == 0) stamp[idx * 2 + 1] = clock64();
  if (a == 12345.0f) out[0] = a;
}
"#;

type Raw = *mut c_void;
type Status = sys::hipError_t;

const OK: Status = sys::hipError_t::hipSuccess;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Mech {
    /// Event record node in the producer's graph, event wait node in the consumer's graph (A1).
    GraphEvent,
    /// Memory-op wait node in the graph; flag in the producer's exported memory (A2).
    MemOpLocal,
    /// Memory-op wait node in the graph; the producer pushes the flag into the consumer's memory (A2).
    MemOpPush,
    /// The same two flags, with `hipStreamWaitValue32` on the stream (A2).
    MemOpStreamLocal,
    MemOpStreamPush,
    /// Today's mechanism: host `hipEventRecord`, then `hipStreamWaitEvent` on the other shard.
    HostEvent,
    /// `hipExtModuleLaunchKernel` with the any-order flag: wait and signal on the launch (A3).
    AnyOrder,
    /// Host thread per direction: waits for the producer's event, then writes the consumer's
    /// local flag with `hipStreamWriteValue32` on a helper stream (A9).
    Relay,
    /// No handoff at all: the same kernels without waits (the control for the busy measurement).
    None,
}

impl Mech {
    /// Accepts the lowercase spelling used in case names and the derived `Debug` spelling.
    fn parse(name: &str) -> Option<Self> {
        [Self::GraphEvent, Self::MemOpLocal, Self::MemOpPush, Self::MemOpStreamLocal, Self::MemOpStreamPush, Self::HostEvent, Self::AnyOrder, Self::Relay, Self::None]
            .into_iter()
            .find(|mech| format!("{mech:?}").eq_ignore_ascii_case(name))
    }
    fn graph(self) -> bool {
        matches!(self, Self::GraphEvent | Self::MemOpLocal | Self::MemOpPush)
    }
    fn memop(self) -> bool {
        matches!(
            self,
            Self::MemOpLocal | Self::MemOpPush | Self::MemOpStreamLocal | Self::MemOpStreamPush
        )
    }
    fn push(self) -> bool {
        matches!(self, Self::MemOpPush | Self::MemOpStreamPush)
    }
    fn relay(self) -> bool {
        matches!(self, Self::Relay)
    }
    fn event(self) -> bool {
        matches!(self, Self::GraphEvent | Self::HostEvent | Self::AnyOrder)
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Order {
    Interleaved,
    Side0First,
    Side1First,
}

#[derive(Clone, Copy)]
#[repr(C)]
struct ProduceArgs {
    base: u64,
    flag: u64,
    slot: u32,
    gen: u32,
    spin: u32,
    fence: u32,
    stamp: u64,
    idx: u32,
}

#[derive(Clone, Copy)]
#[repr(C)]
struct ConsumeArgs {
    base: u64,
    flag: u64,
    slot: u32,
    gen: u32,
    errs: u64,
    stamp: u64,
    idx: u32,
}

fn produce_ptrs(a: &mut ProduceArgs) -> Vec<Raw> {
    vec![
        (&mut a.base as *mut u64).cast(),
        (&mut a.flag as *mut u64).cast(),
        (&mut a.slot as *mut u32).cast(),
        (&mut a.gen as *mut u32).cast(),
        (&mut a.spin as *mut u32).cast(),
        (&mut a.fence as *mut u32).cast(),
        (&mut a.stamp as *mut u64).cast(),
        (&mut a.idx as *mut u32).cast(),
    ]
}

fn consume_ptrs(a: &mut ConsumeArgs) -> Vec<Raw> {
    vec![
        (&mut a.base as *mut u64).cast(),
        (&mut a.flag as *mut u64).cast(),
        (&mut a.slot as *mut u32).cast(),
        (&mut a.gen as *mut u32).cast(),
        (&mut a.errs as *mut u64).cast(),
        (&mut a.stamp as *mut u64).cast(),
        (&mut a.idx as *mut u32).cast(),
    ]
}

/// Both shards, the kernels, one ring of slots per shard, the events and the stamps.
struct Rig {
    pair: ShardPair,
    produce: [Function; 2],
    consume: [Function; 2],
    spin: [Function; 2],
    /// The relay's release: writes one flag word on the consumer's helper stream.
    set: [Function; 2],
    /// Per shard: `seq[1024]` then 64-byte payload slots, exportable (dma-buf).
    base: [u64; 2],
    /// Per shard: the flag buffer the other shard pushes into, exportable.
    flag: [u64; 2],
    /// Per shard: the other shard's `base` / `flag` as this shard sees them.
    base_peer: [u64; 2],
    flag_peer: [u64; 2],
    errs: [u64; 2],
    stamp_produce: [u64; 2],
    stamp_consume: [u64; 2],
    /// Signal of step `j` (`events[j]`), created on the producing shard `j % 2`.
    events: Vec<Raw>,
    ring: usize,
    system_fence: bool,
    spin_iters: u32,
    /// `clock64` ticks per microsecond of shard 1 (same-GPU differences only).
    ticks_per_us: f64,
}

fn e(error: impl std::fmt::Debug) -> String {
    format!("{error:?}")
}

fn bind(rig: &Rig, side: usize) {
    rig.pair.ctx[side].bind_to_thread().expect("bind device");
}

fn check(status: Status, what: &str) -> Result<(), String> {
    if status == OK {
        Ok(())
    } else {
        Err(format!("{what}: {:?}", status))
    }
}

fn memset(rig: &Rig, side: usize, ptr: u64, bytes: usize) -> Result<(), String> {
    bind(rig, side);
    check(unsafe { sys::hipMemsetD8(ptr as _, 0, bytes) }, "hipMemsetD8")
}

fn copy_out<T>(rig: &Rig, side: usize, ptr: u64, out: &mut [T]) -> Result<(), String> {
    bind(rig, side);
    check(
        unsafe {
            sys::hipMemcpy(
                out.as_mut_ptr().cast(),
                ptr as *const c_void,
                std::mem::size_of_val(out),
                sys::hipMemcpyKind::hipMemcpyDeviceToHost,
            )
        },
        "hipMemcpy",
    )
}

unsafe fn launch(func: &Function, stream: Raw, params: &mut [Raw]) -> Status {
    sys::hipModuleLaunchKernel(
        func.hip_function().cast(),
        1,
        1,
        1,
        64,
        1,
        1,
        0,
        stream.cast(),
        params.as_mut_ptr(),
        std::ptr::null_mut(),
    )
}

/// One spin kernel on `stream`: `SPIN_GRID` blocks of `SPIN_BLOCK` threads, `n` dependent FMAs each.
unsafe fn launch_spin(func: &Function, stream: Raw, out: u64, n: u32) -> Status {
    // Every entry of `params` must be a real pointer: a null one makes the runtime read the
    // argument from `extra`, which is null here.
    let mut out = out;
    let mut n = n;
    let mut stamp = 0u64;
    let mut idx = 0u32;
    let mut params: [Raw; 4] = [
        (&mut out as *mut u64).cast(),
        (&mut n as *mut u32).cast(),
        (&mut stamp as *mut u64).cast(),
        (&mut idx as *mut u32).cast(),
    ];
    sys::hipModuleLaunchKernel(
        func.hip_function().cast(),
        SPIN_GRID,
        1,
        1,
        SPIN_BLOCK,
        1,
        1,
        0,
        stream.cast(),
        params.as_mut_ptr(),
        std::ptr::null_mut(),
    )
}

fn timing_event(rig: &Rig, side: usize) -> Result<Raw, String> {
    bind(rig, side);
    let mut event: sys::hipEvent_t = std::ptr::null_mut();
    check(unsafe { sys::hipEventCreateWithFlags(&mut event, 0) }, "hipEventCreateWithFlags")?;
    Ok(event.cast())
}

/// `CHAIN` spin kernels on `stream`, timed by events: microseconds of GPU time.
fn chain_us(rig: &Rig, side: usize, stream: Raw, count: u32) -> Result<f64, String> {
    bind(rig, side);
    let start = timing_event(rig, side)?;
    let end = timing_event(rig, side)?;
    unsafe {
        check(sys::hipEventRecord(start.cast(), stream.cast()), "record")?;
        for _ in 0..count {
            check(launch_spin(&rig.spin[side], stream, rig.errs[side], SPIN_ITERS), "k_spin")?;
        }
        check(sys::hipEventRecord(end.cast(), stream.cast()), "record")?;
    }
    check(unsafe { sys::hipEventSynchronize(end.cast()) }, "event sync")?;
    let mut ms = 0f32;
    check(unsafe { sys::hipEventElapsedTime(&mut ms, start.cast(), end.cast()) }, "elapsed")?;
    unsafe {
        let _ = sys::hipEventDestroy(start.cast());

        let _ = sys::hipEventDestroy(end.cast());
    }
    Ok(ms as f64 * 1000.0)
}

/// One spin kernel on shard 1 that stamps its own start and end; returns (`clock64` ticks,
/// microseconds by events). The first launch of a kernel on a shard does not write its
/// stamps here, so `rig_new` launches every kernel once before this runs.
/// The chain's time with the clocks already up: one discarded run, then the measurement.
fn warm_chain(rig: &Rig, second: Raw) -> Result<f64, String> {
    chain_us(rig, 1, second, CHAIN)?;
    chain_us(rig, 1, second, CHAIN)
}

fn clock_sample(rig: &Rig) -> Result<(u64, f64), String> {
    bind(rig, 1);
    let stream = rig.stream(1);
    let mut stamp = rig.stamp_produce[1];
    let mut out = rig.errs[1];
    let mut n = SPIN_ITERS;
    let mut idx = 0u32;
    let mut params: [Raw; 4] = [
        (&mut out as *mut u64).cast(),
        (&mut n as *mut u32).cast(),
        (&mut stamp as *mut u64).cast(),
        (&mut idx as *mut u32).cast(),
    ];
    let start = timing_event(rig, 1)?;
    let end = timing_event(rig, 1)?;
    unsafe {
        check(sys::hipEventRecord(start.cast(), stream.cast()), "record")?;
        check(
            sys::hipModuleLaunchKernel(
                rig.spin[1].hip_function().cast(),
                SPIN_GRID, 1, 1, SPIN_BLOCK, 1, 1, 0, stream.cast(), params.as_mut_ptr(), std::ptr::null_mut(),
            ),
            "k_spin",
        )?;
        check(sys::hipEventRecord(end.cast(), stream.cast()), "record")?;
    }
    rig.pair.stream[1].synchronize().map_err(e)?;
    let mut ticks = [0u64; 2];
    copy_out(rig, 1, stamp, &mut ticks)?;
    let mut ms = 0f32;
    check(unsafe { sys::hipEventElapsedTime(&mut ms, start.cast(), end.cast()) }, "elapsed")?;
    unsafe {
        let _ = sys::hipEventDestroy(start.cast());
        let _ = sys::hipEventDestroy(end.cast());
    }
    Ok((ticks[1].saturating_sub(ticks[0]), ms as f64 * 1000.0))
}

/// Launches every kernel once on both shards and drops the first clock sample.
fn warm_up(rig: &Rig, ring: usize) -> Result<(), String> {
    for side in 0..2 {
        bind(rig, side);
        let stream = rig.stream(side);
        unsafe {
            check(launch_spin(&rig.spin[side], stream, rig.errs[side], 1), "k_spin")?;
        }
        let mut produce = Box::new(rig.produce_args(Mech::None, side, 1, 0));
        let mut params = produce_ptrs(&mut produce);
        unsafe { check(launch(&rig.produce[side], stream, &mut params), "k_produce")? };
        let mut consume = Box::new(rig.consume_args(Mech::None, 1 - side, 1));
        let mut params = consume_ptrs(&mut consume);
        unsafe { check(launch(&rig.consume[side], stream, &mut params), "k_consume")? };
    }
    rig.sync()?;
    for side in 0..2 {
        let payload = SEQ_BYTES + ring * SLOT_BYTES;
        memset(&rig, side, rig.base[side], payload)?;
        memset(&rig, side, rig.flag[side], SEQ_BYTES)?;
        memset(&rig, side, rig.errs[side], 16)?;
        memset(&rig, side, rig.stamp_produce[side], ring * 16)?;
        memset(&rig, side, rig.stamp_consume[side], ring * 8)?;
    }
    rig.sync()?;
    Ok(())
}

fn rig_new(ring: usize, system_fence: bool, spin_iters: u32) -> Result<Rig, String> {
    let Some([a, b]) = split_devices().map_err(e)? else {
        return Err("INK_ROCM_DEVICES is not set".into());
    };
    let pair = ShardPair::new(a, b).map_err(e)?;
    let modules = [
        compile_module(&pair.ctx[0], KERNELS).map_err(e)?,
        compile_module(&pair.ctx[1], KERNELS).map_err(e)?,
    ];
    let load = |side: usize, name: &str| modules[side].load_function(name).map_err(e);
    let produce = [load(0, "k_produce")?, load(1, "k_produce")?];
    let consume = [load(0, "k_consume")?, load(1, "k_consume")?];
    let spin = [load(0, "k_spin")?, load(1, "k_spin")?];
    let set = [load(0, "k_set")?, load(1, "k_set")?];
    let base = [
        pair.malloc_shared(0, SEQ_BYTES + ring * SLOT_BYTES).map_err(e)?,
        pair.malloc_shared(1, SEQ_BYTES + ring * SLOT_BYTES).map_err(e)?,
    ];
    let flag = [
        pair.malloc_shared(0, SEQ_BYTES).map_err(e)?,
        pair.malloc_shared(1, SEQ_BYTES).map_err(e)?,
    ];
    let base_peer = [pair.peer_address(0, base[1]).map_err(e)?, pair.peer_address(1, base[0]).map_err(e)?];
    let flag_peer = [pair.peer_address(0, flag[1]).map_err(e)?, pair.peer_address(1, flag[0]).map_err(e)?];
    let mut errs = [0u64; 2];
    let mut stamp_produce = [0u64; 2];
    let mut stamp_consume = [0u64; 2];
    let mut events = Vec::with_capacity(ring);
    for side in 0..2 {
        pair.ctx[side].bind_to_thread().map_err(e)?;
        errs[side] = malloc_sync(&pair.ctx[side], 16).map_err(e)?;
        stamp_produce[side] = malloc_sync(&pair.ctx[side], ring * 16).map_err(e)?;
        stamp_consume[side] = malloc_sync(&pair.ctx[side], ring * 8).map_err(e)?;
    }
    for j in 0..ring {
        // Step `j` is produced by shard `j % 2`, so its event belongs to that shard.
        pair.ctx[j % 2].bind_to_thread().map_err(e)?;
        let mut event: sys::hipEvent_t = std::ptr::null_mut();
        check(unsafe { sys::hipEventCreateWithFlags(&mut event, DISABLE_TIMING) }, "hipEventCreateWithFlags")?;
        events.push(event.cast());
    }
    let mut rig = Rig {
        pair,
        produce,
        consume,
        spin,
        set,
        base,
        flag,
        base_peer,
        flag_peer,
        errs,
        stamp_produce,
        stamp_consume,
        events,
        ring,
        system_fence,
        spin_iters,
        ticks_per_us: 0.0,
    };
    for side in 0..2 {
        let payload = SEQ_BYTES + ring * SLOT_BYTES;
        memset(&rig, side, rig.base[side], payload)?;
        memset(&rig, side, rig.flag[side], SEQ_BYTES)?;
        memset(&rig, side, rig.errs[side], 16)?;
        memset(&rig, side, rig.stamp_produce[side], ring * 16)?;
        memset(&rig, side, rig.stamp_consume[side], ring * 8)?;
    }
    // `hipMemsetD8` orders against the null stream, not these non-blocking streams: without
    // this sync a kernel launched next can have its stamps zeroed after it wrote them.
    rig.sync()?;
    warm_up(&rig, ring)?;
    // The first launch that stamps writes nothing here; the second sample is the measurement.
    let _ = clock_sample(&rig);
    match clock_sample(&rig) {
        Ok((ticks, us)) if ticks > 0 && us > 0.0 => rig.ticks_per_us = ticks as f64 / us,
        Ok(_) => eprintln!("  clock calibration: no stamps"),
        Err(error) => eprintln!("  clock calibration failed: {error}"),
    }
    Ok(rig)
}

impl Rig {
    fn stream(&self, side: usize) -> Raw {
        raw_stream_ptr(&self.pair.stream[side])
    }

    /// Arguments of the producer of step `slot` on shard `slot % 2`.
    fn produce_args(&self, mech: Mech, slot: usize, gen: u32, spin: u32) -> ProduceArgs {
        let side = slot % 2;
        ProduceArgs {
            base: self.base[side],
            // A pushed flag goes straight into the consumer's own flag buffer.
            flag: if mech.push() { self.flag_peer[side] } else { self.base[side] },
            slot: slot as u32,
            gen,
            spin,
            // The relay's thread reads the flag from the host: that needs the system fence too.
            fence: (self.system_fence || mech.relay()) as u32,
            stamp: self.stamp_produce[side],
            idx: slot as u32,
        }
    }

    /// Arguments of the consumer of step `slot` on shard `1 - slot % 2`.
    fn consume_args(&self, mech: Mech, slot: usize, gen: u32) -> ConsumeArgs {
        let side = 1 - slot % 2;
        ConsumeArgs {
            base: self.base_peer[side],
            flag: if mech.push() { self.flag[side] } else { self.base_peer[side] },
            slot: slot as u32,
            gen,
            errs: self.errs[side],
            stamp: self.stamp_consume[side],
            idx: slot as u32,
        }
    }

    /// Address of the flag word the consumer of step `slot` waits for, on the consuming shard.
    /// Produced flags live in the producer's exported memory (read through the mapping), a
    /// pushed flag in the consumer's own buffer; the relay writes the consumer's buffer.
    fn wait_addr(&self, mech: Mech, slot: usize) -> u64 {
        let side = 1 - slot % 2;
        let base = if mech.push() || mech.relay() { self.flag[side] } else { self.base_peer[side] };
        base + 4 * slot as u64
    }

    fn sync(&self) -> Result<(), String> {
        for side in 0..2 {
            self.pair.stream[side].synchronize().map_err(e)?;
        }
        Ok(())
    }

    /// (stale flag, bad payload) per shard, and zeroes the counters.
    fn errors(&self) -> Result<[[u32; 2]; 2], String> {
        let mut out = [[0u32; 2]; 2];
        for side in 0..2 {
            copy_out(self, side, self.errs[side], &mut out[side])?;
        }
        Ok(out)
    }
}

/// One batch of `ring` handoffs: the boxed kernel arguments (stable addresses, baked into
/// graphs) and, for the graph form, one executable graph per shard per step.
struct Batch {
    gen0: u32,
    produce: Vec<Box<ProduceArgs>>,
    consume: Vec<Box<ConsumeArgs>>,
    /// (owning shard, graph, executable).
    graphs: Vec<(usize, RawGraph, RawGraphExec)>,
    /// All steps of a shard chained in one graph: two launches per batch, the host out of the way.
    fused: bool,
}

impl Batch {
    fn new(rig: &Rig, mech: Mech, gen0: u32) -> Self {
        let mut produce = Vec::with_capacity(rig.ring);
        let mut consume = Vec::with_capacity(rig.ring);
        for slot in 0..rig.ring {
            let gen = gen0 + slot as u32 + 1;
            produce.push(Box::new(rig.produce_args(mech, slot, gen, rig.spin_iters)));
            consume.push(Box::new(rig.consume_args(mech, slot, gen)));
        }
        Self { gen0, produce, consume, graphs: Vec::new(), fused: false }
    }

    fn gen(&self, slot: usize) -> u32 {
        self.gen0 + slot as u32 + 1
    }

    fn produce_params(&mut self, slot: usize) -> Vec<Raw> {
        produce_ptrs(&mut self.produce[slot])
    }

    fn consume_params(&mut self, slot: usize) -> Vec<Raw> {
        consume_ptrs(&mut self.consume[slot])
    }

    fn destroy(self, rig: &Rig) {
        for (side, graph, exec) in self.graphs {
            unsafe {
                let _ = destroy_graph_exec(&rig.pair.ctx[side], exec);
                let _ = destroy_graph(&rig.pair.ctx[side], graph);
            }
        }
    }
}

unsafe fn kernel_node(
    rig: &Rig,
    side: usize,
    graph: RawGraph,
    deps: &[RawGraphNode],
    func: &Function,
    params: &mut [Raw],
) -> Result<RawGraphNode, String> {
    let config = LaunchConfig { grid_dim: (1, 1, 1), block_dim: (64, 1, 1), shared_mem_bytes: 0 };
    add_graph_node(&rig.pair.stream[side], graph, deps, func, config, params).map_err(e)
}

unsafe fn event_record_node(graph: RawGraph, deps: &[RawGraphNode], event: Raw) -> Result<RawGraphNode, String> {
    let mut node: sys::hipGraphNode_t = std::ptr::null_mut();
    check(
        sys::hipGraphAddEventRecordNode(&mut node, graph, deps.as_ptr(), deps.len(), event.cast()),
        "hipGraphAddEventRecordNode",
    )?;
    Ok(node.cast())
}

unsafe fn event_wait_node(graph: RawGraph, deps: &[RawGraphNode], event: Raw) -> Result<RawGraphNode, String> {
    let mut node: sys::hipGraphNode_t = std::ptr::null_mut();
    check(
        sys::hipGraphAddEventWaitNode(&mut node, graph, deps.as_ptr(), deps.len(), event.cast()),
        "hipGraphAddEventWaitNode",
    )?;
    Ok(node.cast())
}

/// A memory-op wait node: the stream holds until `*addr >= value`.
unsafe fn memop_node(graph: RawGraph, deps: &[RawGraphNode], addr: u64, value: u32) -> Result<RawGraphNode, String> {
    let mut ctx: sys::hipCtx_t = std::ptr::null_mut();
    check(sys::hipCtxGetCurrent(&mut ctx), "hipCtxGetCurrent")?;
    let mut op: sys::hipStreamBatchMemOpParams = std::mem::zeroed();
    op.waitValue.operation = sys::hipStreamBatchMemOpType::hipStreamMemOpWaitValue32;
    op.waitValue.address = addr as sys::hipDeviceptr_t;
    op.waitValue.__bindgen_anon_1.value = value;
    op.waitValue.flags = WAIT_GTE;
    let mut ops = [op];
    let params = sys::hipBatchMemOpNodeParams {
        ctx,
        count: 1,
        paramArray: ops.as_mut_ptr(),
        flags: 0,
    };
    let mut node: sys::hipGraphNode_t = std::ptr::null_mut();
    check(
        sys::hipGraphAddBatchMemOpNode(&mut node, graph, deps.as_ptr(), deps.len(), &params),
        "hipGraphAddBatchMemOpNode",
    )?;
    Ok(node.cast())
}

/// One graph per shard per step: the producer's graph produces (and records its event), the
/// consumer's graph waits, then consumes.
fn build_graphs(rig: &Rig, mech: Mech, batch: &mut Batch) -> Result<(), String> {
    if batch.fused {
        return build_fused(rig, mech, batch);
    }
    for side in 0..2 {
        for slot in 0..rig.ring {
            bind(rig, side);
            let stream = &rig.pair.stream[side];
            let graph = new_graph(stream).map_err(e)?;
            unsafe {
                if slot % 2 == side {
                    let mut params = batch.produce_params(slot);
                    let produced = kernel_node(rig, side, graph, &[], &rig.produce[side], &mut params)?;
                    if mech == Mech::GraphEvent {
                        event_record_node(graph, &[produced], rig.events[slot])?;
                    }
                } else {
                    let waiting = if mech == Mech::GraphEvent {
                        event_wait_node(graph, &[], rig.events[slot])?
                    } else {
                        memop_node(graph, &[], rig.wait_addr(mech, slot), batch.gen(slot))?
                    };
                    let mut params = batch.consume_params(slot);
                    kernel_node(rig, side, graph, &[waiting], &rig.consume[side], &mut params)?;
                }
                let exec = instantiate_graph(stream, graph).map_err(e)?;
                batch.graphs.push((side, graph, exec));
            }
        }
    }
    Ok(())
}

type ExtLaunch = unsafe extern "C" fn(
    Raw,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    usize,
    Raw,
    *mut Raw,
    *mut Raw,
    Raw,
    Raw,
    u32,
) -> Status;

/// `hipExtModuleLaunchKernel` from the HIP library: rocmrc 0.5.1 has no binding for it.
fn ext_launch() -> Option<ExtLaunch> {
    use std::sync::OnceLock;
    static LOADED: OnceLock<Option<usize>> = OnceLock::new();
    let address = *LOADED.get_or_init(|| {
        let handle = unsafe {
            libc::dlopen(b"libamdhip64.so\0".as_ptr().cast(), libc::RTLD_NOW | libc::RTLD_GLOBAL)
        };
        if handle.is_null() {
            return None;
        }
        let symbol = unsafe { libc::dlsym(handle, b"hipExtModuleLaunchKernel\0".as_ptr().cast()) };
        (!symbol.is_null()).then(|| symbol as usize)
    });
    address.map(|address| unsafe { std::mem::transmute::<usize, ExtLaunch>(address) })
}

/// `hipExtModuleLaunchKernel` on `stream`: holds for `wait` (if any), signals `signal` (if any).
unsafe fn ext_kernel(
    ext: ExtLaunch,
    func: &Function,
    stream: Raw,
    params: &mut [Raw],
    wait: Raw,
    signal: Raw,
) -> Status {
    ext(
        func.hip_function().cast(),
        1,
        1,
        1,
        64,
        1,
        1,
        0,
        stream,
        params.as_mut_ptr(),
        std::ptr::null_mut(),
        wait,
        signal,
        ANY_ORDER,
    )
}

/// One graph per shard holding its whole part of the batch, steps chained in order.
fn build_fused(rig: &Rig, mech: Mech, batch: &mut Batch) -> Result<(), String> {
    for side in 0..2 {
        bind(rig, side);
        let stream = &rig.pair.stream[side];
        let graph = new_graph(stream).map_err(e)?;
        let mut previous: Vec<RawGraphNode> = Vec::new();
        unsafe {
            for slot in 0..rig.ring {
                if slot % 2 == side {
                    let mut params = batch.produce_params(slot);
                    let produced = kernel_node(rig, side, graph, &previous, &rig.produce[side], &mut params)?;
                    previous = if mech == Mech::GraphEvent {
                        vec![event_record_node(graph, &[produced], rig.events[slot])?]
                    } else {
                        vec![produced]
                    };
                } else {
                    let waiting = if mech == Mech::GraphEvent {
                        event_wait_node(graph, &previous, rig.events[slot])?
                    } else {
                        memop_node(graph, &previous, rig.wait_addr(mech, slot), batch.gen(slot))?
                    };
                    let mut params = batch.consume_params(slot);
                    previous = vec![kernel_node(rig, side, graph, &[waiting], &rig.consume[side], &mut params)?];
                }
            }
            let exec = instantiate_graph(stream, graph).map_err(e)?;
            batch.graphs.push((side, graph, exec));
        }
    }
    Ok(())
}

/// Stream form, one shard's part of step `slot`: produce (and record the event), or wait and
/// consume. Callers enqueue in the order under test.
fn enqueue(rig: &Rig, mech: Mech, batch: &mut Batch, side: usize, slot: usize, recorded: &Recorded) -> Result<(), String> {
    bind(rig, side);
    let stream = rig.stream(side);
    let gen = batch.gen(slot);
    let event = rig.events[slot];
    unsafe {
        if slot % 2 == side {
            let mut params = batch.produce_params(slot);
            match mech {
                Mech::AnyOrder => check(ext_kernel(ext_launch().ok_or("hipExtModuleLaunchKernel not found")?, &rig.produce[side], stream, &mut params, std::ptr::null_mut(), event), "ext produce")?,
                _ => {
                    check(launch(&rig.produce[side], stream, &mut params), "produce")?;
                    if mech.event() || mech.relay() {
                        check(sys::hipEventRecord(event.cast(), stream.cast()), "hipEventRecord")?;
                        recorded.mark(slot);
                    }
                }
            }
        } else {
            match mech {
                Mech::HostEvent => check(sys::hipStreamWaitEvent(stream.cast(), event.cast(), 0), "hipStreamWaitEvent")?,
                Mech::MemOpStreamLocal | Mech::MemOpStreamPush => check(
                    sys::hipStreamWaitValue32(stream.cast(), rig.wait_addr(mech, slot) as _, gen, WAIT_GTE, !0u32),
                    "hipStreamWaitValue32",
                )?,
                Mech::Relay => check(
                    sys::hipStreamWaitValue32(stream.cast(), rig.wait_addr(mech, slot) as _, gen, WAIT_GTE, !0u32),
                    "hipStreamWaitValue32",
                )?,
                _ => {}
            }
            let mut params = batch.consume_params(slot);
            match mech {
                Mech::AnyOrder => check(ext_kernel(ext_launch().ok_or("hipExtModuleLaunchKernel not found")?, &rig.consume[side], stream, &mut params, event, std::ptr::null_mut()), "ext consume")?,
                _ => check(launch(&rig.consume[side], stream, &mut params), "consume")?,
            }
        }
    }
    Ok(())
}

/// Launches both shards' part of every step of the batch, in `order`.
fn launch_batch(
    rig: &Rig,
    mech: Mech,
    batch: &mut Batch,
    order: Order,
    recorded: &Recorded,
) -> Result<(), String> {
    let graph = mech.graph();
    let mut one = |side: usize, slot: usize| -> Result<(), String> {
        if graph {
            bind(rig, side);
            let index = if batch.fused { side } else { side * rig.ring + slot };
            unsafe { launch_graph(batch.graphs[index].2, &rig.pair.stream[side]).map_err(e) }
        } else {
            enqueue(rig, mech, batch, side, slot, recorded)
        }
    };
    let ring = rig.ring;
    match order {
        Order::Interleaved => {
            for slot in 0..ring {
                one(slot % 2, slot)?;
                one(1 - slot % 2, slot)?;
            }
        }
        Order::Side0First => {
            for slot in 0..ring {
                one(0, slot)?;
            }
            for slot in 0..ring {
                one(1, slot)?;
            }
        }
        Order::Side1First => {
            for slot in 0..ring {
                one(1, slot)?;
            }
            for slot in 0..ring {
                one(0, slot)?;
            }
        }
    }
    Ok(())
}

/// Per step: set once the host has recorded the step's event on the producing shard. A relay
/// thread must not query an event before that, or the query would report it complete.
#[derive(Clone)]
struct Recorded(Arc<Vec<AtomicU32>>);

impl Recorded {
    fn new(ring: usize) -> Self {
        Self(Arc::new((0..ring).map(|_| AtomicU32::new(0)).collect()))
    }
    fn mark(&self, slot: usize) {
        self.0[slot].store(1, Ordering::Release);
    }
    fn wait_for(&self, slot: usize) {
        while self.0[slot].load(Ordering::Acquire) == 0 {
            std::hint::spin_loop();
        }
    }
}

/// What the relay thread of one direction needs: the producer's events, a helper stream on
/// the consumer's device and the consumer's local flag buffer.
struct Relay {
    release: Function,
    /// Device ordinals (the shard order is a runtime choice, so these are not 0 and 1).
    producer: usize,
    consumer: usize,
    /// The steps this direction consumes: every other one, starting at `first_step`.
    first_step: usize,
    helper: Raw,
    flag: u64,
    events: Vec<Raw>,
    recorded: Recorded,
    gen0: u32,
    ring: usize,
}

unsafe impl Send for Relay {}

impl Relay {
    /// Per handoff: bound to the producer's device, wait for its event; then release the
    /// consumer's stream, which waits on a flag in its own memory. Queried from the other
    /// device, a foreign event never completes; a host copy of the producer's flag read 0 for
    /// as long as it was polled. The release is a one-thread kernel: `hipStreamWriteValue32`
    /// faults on this memory (it wants signal memory, which the runtime refuses to allocate).
    fn run(&self) -> Result<(), String> {
        check(unsafe { sys::hipSetDevice(self.producer as i32) }, "hipSetDevice")?;
        for slot in (self.first_step..self.ring).step_by(2) {
            self.recorded.wait_for(slot);
            let event = self.events[slot];
            let mut polls = 0u64;
            while unsafe { sys::hipEventQuery(event.cast()) } != OK {
                std::hint::spin_loop();
                polls += 1;
                if polls % 20_000_000 == 0 {
                    eprintln!("relay: step {slot} polled {polls} times for its event");
                }
            }
            check(unsafe { sys::hipSetDevice(self.consumer as i32) }, "hipSetDevice")?;
            let mut address = self.flag + 4 * slot as u64;
            let mut value = self.gen0 + slot as u32 + 1;
            let mut params: [Raw; 2] = [(&mut address as *mut u64).cast(), (&mut value as *mut u32).cast()];
            check(
                unsafe {
                    sys::hipModuleLaunchKernel(
                        self.release.hip_function().cast(),
                        1, 1, 1, 64, 1, 1, 0, self.helper.cast(), params.as_mut_ptr(), std::ptr::null_mut(),
                    )
                },
                "k_set",
            )?;
            check(unsafe { sys::hipSetDevice(self.producer as i32) }, "hipSetDevice")?;
        }
        Ok(())
    }
}

struct Outcome {
    errors: [[u32; 2]; 2],
    us_per_handoff: f64,
    /// Shard 1's clock from its own produce end to its next consume start: one round trip.
    round_p50_us: f64,
    round_max_us: f64,
    /// Spread (max minus min) of shard 1's consume start after shard 0's produce end; the
    /// clock offset between the shards cancels.
    hop_spread_us: f64,
}

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

fn quantile(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let index = ((sorted.len() - 1) as f64 * q) as usize;
    sorted[index]
}

fn ring_from_env() -> usize {
    env_usize("INK_HANDOFF_STEPS", 1024).min(SEQ_BYTES / 4)
}

/// Launches one batch (relay threads first, so they see the records), syncs both shards.
fn run_batch(rig: &Rig, mech: Mech, batch: &mut Batch, order: Order) -> Result<Duration, String> {
    let recorded = Recorded::new(rig.ring);
    let mut threads = Vec::new();
    // The helper streams must outlive the threads that launch on them.
    let mut helpers = Vec::new();
    if mech.relay() {
        for consumer in 0..2 {
            let helper = rig.pair.ctx[consumer].new_stream().map_err(e)?;
            let relay = Relay {
                release: rig.set[consumer].clone(),
                producer: rig.pair.ctx[1 - consumer].ordinal(),
                consumer: rig.pair.ctx[consumer].ordinal(),
                first_step: 1 - consumer,
                helper: raw_stream_ptr(&helper),
                flag: rig.flag[consumer],
                events: rig.events.clone(),
                recorded: Recorded(recorded.0.clone()),
                gen0: batch.gen0,
                ring: rig.ring,
            };
            helpers.push(helper);
            threads.push(std::thread::spawn(move || relay.run()));
        }
    }
    let started = Instant::now();
    launch_batch(rig, mech, batch, order, &recorded)?;
    rig.sync()?;
    let elapsed = started.elapsed();
    for thread in threads {
        match thread.join() {
            Ok(Ok(())) => {}
            Ok(Err(error)) => eprintln!("  relay: {error}"),
            Err(_) => eprintln!("  relay thread panicked"),
        }
    }
    Ok(elapsed)
}

fn stamps(rig: &Rig) -> Outcome {
    let ring = rig.ring;
    let mut consume1 = vec![0u64; ring];
    let mut p0 = vec![0u64; ring * 2];
    let mut p1 = vec![0u64; ring * 2];
    let ticks = rig.ticks_per_us;
    let mut rounds = Vec::new();
    let mut hops = Vec::new();
    if ticks > 0.0
        && copy_out(rig, 0, rig.stamp_produce[0], &mut p0).is_ok()
        && copy_out(rig, 1, rig.stamp_produce[1], &mut p1).is_ok()
        && copy_out(rig, 1, rig.stamp_consume[1], &mut consume1).is_ok()
    {
        for slot in 0..ring {
            if slot % 2 == 0 {
                if p1[slot] != 0 && p0[2 * slot + 1] != 0 {
                    hops.push((p1[slot] as i64 - p0[2 * slot + 1] as i64) as f64 / ticks);
                }
            } else if slot + 1 < ring && p1[2 * slot + 1] != 0 && consume1[slot + 1] != 0 {
                rounds.push((consume1[slot + 1] as i64 - p1[2 * slot + 1] as i64) as f64 / ticks);
            }
        }
    }
    let (mut round_p50, mut round_max, mut hop_spread) = (0.0, 0.0, 0.0);
    if !rounds.is_empty() {
        rounds.sort_by(|a, b| a.total_cmp(b));
        round_p50 = quantile(&rounds, 0.5);
        round_max = rounds[rounds.len() - 1];
    }
    if !hops.is_empty() {
        let min = hops.iter().cloned().fold(f64::INFINITY, f64::min);
        hop_spread = hops.iter().cloned().fold(f64::NEG_INFINITY, f64::max) - min;
    }
    Outcome { errors: [[0; 2]; 2], us_per_handoff: 0.0, round_p50_us: round_p50, round_max_us: round_max, hop_spread_us: hop_spread }
}

/// A: ping-pong with a data check on every handoff, `INK_HANDOFF_BATCHES` batches.
fn pingpong(mech: Mech, order: Order, system_fence: bool, fused: bool, start: &OnceLock<Instant>, ring: Option<usize>) -> Result<Outcome, String> {
    let ring = ring.unwrap_or_else(ring_from_env);
    let batches = env_usize("INK_HANDOFF_BATCHES", 1);
    let rig = rig_new(ring, system_fence, 0)?;
    progress(start);
    let mut errors = [[0u32; 2]; 2];
    let mut elapsed = Duration::ZERO;
    for index in 0..batches {
        let gen0 = (index * ring) as u32;
        let mut batch = Batch::new(&rig, mech, gen0);
        batch.fused = fused;
        if mech.graph() {
            build_graphs(&rig, mech, &mut batch)?;
        }
        progress(start);
        elapsed += run_batch(&rig, mech, &mut batch, order)?;
        progress(start);
        let found = rig.errors()?;
        for side in 0..2 {
            for kind in 0..2 {
                errors[side][kind] += found[side][kind];
            }
        }
        batch.destroy(&rig);
    }
    let mut outcome = stamps(&rig);
    outcome.errors = errors;
    outcome.us_per_handoff = elapsed.as_secs_f64() * 1e6 / (batches * ring) as f64;
    Ok(outcome)
}

/// A4/A5: `CHAIN` spin kernels on a second stream of shard 1, alone and while shard 1 takes
/// part in a batch of handoffs on its own stream.
fn busy(mech: Mech) -> Result<(f64, f64), String> {
    let ring = ring_from_env();
    let rig = rig_new(ring, false, 0)?;
    let second = rig.pair.ctx[1].new_stream().map_err(e)?;
    let second = raw_stream_ptr(&second);
    let alone = warm_chain(&rig, second)?;
    let mut batch = Batch::new(&rig, mech, 0);
    if mech.graph() {
        build_graphs(&rig, mech, &mut batch)?;
    }
    bind(&rig, 1);
    let start = timing_event(&rig, 1)?;
    let end = timing_event(&rig, 1)?;
    unsafe {
        check(sys::hipEventRecord(start.cast(), second.cast()), "record")?;
        for _ in 0..CHAIN {
            check(launch_spin(&rig.spin[1], second, rig.errs[1], SPIN_ITERS), "k_spin")?;
        }
        check(sys::hipEventRecord(end.cast(), second.cast()), "record")?;
    }
    run_batch(&rig, mech, &mut batch, Order::Interleaved)?;
    check(unsafe { sys::hipEventSynchronize(end.cast()) }, "event sync")?;
    let mut ms = 0f32;
    check(unsafe { sys::hipEventElapsedTime(&mut ms, start.cast(), end.cast()) }, "elapsed")?;
    batch.destroy(&rig);
    Ok((alone, ms as f64 * 1000.0))
}

/// A5: shard 1's main stream holds on one handoff that shard 0 releases only after a long
/// chain of kernels; `CHAIN` spin kernels on a second stream of shard 1 run meanwhile.
fn held(mech: Mech) -> Result<(f64, f64, f64), String> {
    let ring = 16;
    let rig = rig_new(ring, false, 0)?;
    let second = rig.pair.ctx[1].new_stream().map_err(e)?;
    let second = raw_stream_ptr(&second);
    let alone = chain_us(&rig, 1, second, CHAIN)?;
    let mut batch = Batch::new(&rig, mech, 0);
    if mech.graph() {
        build_graphs(&rig, mech, &mut batch)?;
    }
    let gen = batch.gen(0);
    bind(&rig, 0);
    let first = rig.stream(0);
    let release_start = timing_event(&rig, 0)?;
    let release_end = timing_event(&rig, 0)?;
    unsafe {
        check(sys::hipEventRecord(release_start.cast(), first.cast()), "record")?;
        for _ in 0..3 * CHAIN {
            check(launch_spin(&rig.spin[0], first, rig.errs[0], SPIN_ITERS), "k_spin")?;
        }
        check(sys::hipEventRecord(release_end.cast(), first.cast()), "record")?;
        let mut params = batch.produce_params(0);
        check(launch(&rig.produce[0], first, &mut params), "produce")?;
        if mech.event() {
            check(sys::hipEventRecord(rig.events[0].cast(), first.cast()), "hipEventRecord")?;
        }
    }
    bind(&rig, 1);
    let main = rig.stream(1);
    unsafe {
        if mech.graph() {
            launch_graph(batch.graphs[ring].2, &rig.pair.stream[1]).map_err(e)?;
        } else {
            match mech {
                Mech::HostEvent => check(sys::hipStreamWaitEvent(main.cast(), rig.events[0].cast(), 0), "hipStreamWaitEvent")?,
                _ => check(sys::hipStreamWaitValue32(main.cast(), rig.wait_addr(mech, 0) as _, gen, WAIT_GTE, !0u32), "hipStreamWaitValue32")?,
            }
            let mut params = batch.consume_params(0);
            check(launch(&rig.consume[1], main, &mut params), "consume")?;
        }
    }
    let start = timing_event(&rig, 1)?;
    let end = timing_event(&rig, 1)?;
    unsafe {
        check(sys::hipEventRecord(start.cast(), second.cast()), "record")?;
        for _ in 0..CHAIN {
            check(launch_spin(&rig.spin[1], second, rig.errs[1], SPIN_ITERS), "k_spin")?;
        }
        check(sys::hipEventRecord(end.cast(), second.cast()), "record")?;
    }
    rig.sync()?;
    check(unsafe { sys::hipEventSynchronize(end.cast()) }, "event sync")?;
    check(unsafe { sys::hipEventSynchronize(release_end.cast()) }, "event sync")?;
    let (mut during_ms, mut release_ms) = (0f32, 0f32);
    check(unsafe { sys::hipEventElapsedTime(&mut during_ms, start.cast(), end.cast()) }, "elapsed")?;
    check(unsafe { sys::hipEventElapsedTime(&mut release_ms, release_start.cast(), release_end.cast()) }, "elapsed")?;
    let found = rig.errors()?;
    batch.destroy(&rig);
    eprintln!("  held {:?}: shard 1 errors {:?}", mech, found[1]);
    Ok((alone, during_ms as f64 * 1000.0, release_ms as f64 * 1000.0))
}

/// What the runtimes and the cards say before anything is measured.
fn probe() -> Result<(), String> {
    let rig = rig_new(16, false, 0)?;
    for side in 0..2 {
        bind(&rig, side);
        let name = rig.pair.ctx[side].name().map_err(e)?;
        let mut can_wait = -1;
        let status = unsafe {
            sys::hipDeviceGetAttribute(
                &mut can_wait,
                sys::hipDeviceAttribute_t::hipDeviceAttributeCanUseStreamWaitValue,
                rig.pair.ctx[side].ordinal() as i32,
            )
        };
        println!(
            "HANDOFF\tprobe\tshard{side}\t{name}\tcan_use_stream_wait_value={can_wait}\t{:?}\tclock64_ticks_per_us={:.3}",
            status, rig.ticks_per_us
        );
    }
    let one = chain_us(&rig, 1, rig.stream(1), 1)?;
    let many = chain_us(&rig, 1, rig.stream(1), 100)?;
    println!("HANDOFF\tprobe\tspin_kernel_us={:.2}\tper_kernel_in_chain_us={:.2}\tchain_{CHAIN}_us={:.1}", one, many / 100.0, chain_us(&rig, 1, rig.stream(1), CHAIN)?);
    bind(&rig, 0);
    let mut pointer: Raw = std::ptr::null_mut();
    let allocated = unsafe { sys::hipExtMallocWithFlags(&mut pointer, 4096, SIGNAL_MEMORY) };
    let mut handle: sys::hipMemGenericAllocationHandle_t = std::ptr::null_mut();
    let exported = if allocated == OK {
        unsafe { sys::hipMemRetainAllocationHandle(&mut handle, pointer) }
    } else {
        allocated
    };
    println!(
        "HANDOFF\tprobe\thipExtMallocWithFlags(hipMallocSignalMemory)={:?}\tshareable_handle={:?}\text_launch_found={}",
        allocated,
        exported,
        ext_launch().is_some()
    );
    if allocated == OK {
        unsafe { sys::hipFree(pointer) };
    }
    let _ = one;
    Ok(())
}

fn parse_case(name: &str) -> Option<Case> {
    let parts: Vec<&str> = name.split(':').collect();
    Some(match parts.as_slice() {
        ["probe"] => Case::Probe,
        ["busy", "alone"] => Case::BusyAlone,
        ["busy", mechanism] => Case::Busy(Mech::parse(mechanism)?),
        ["held", mechanism] => Case::Held(Mech::parse(mechanism)?),
        ["fused", mechanism, ring, order] => {
            let order = match *order {
                "interleaved" => Order::Interleaved,
                "side0first" => Order::Side0First,
                "side1first" => Order::Side1First,
                _ => return None,
            };
            let mech = Mech::parse(*mechanism)?;
            if !mech.memop() {
                return None;
            }
            Case::Fused { mech, ring: ring.parse().ok()?, order }
        }
        ["pingpong", mechanism, order] => {
            let order = match *order {
                "interleaved" => Order::Interleaved,
                "side0first" => Order::Side0First,
                "side1first" => Order::Side1First,
                _ => return None,
            };
            let system_fence = mechanism.ends_with("_sysfence");
            let fused = mechanism.contains("_fused");
            let bare = mechanism.replace("_sysfence", "").replace("_fused", "");
            let mech = Mech::parse(&bare)?;
            let fusable = mech.graph() || mech == Mech::None;
            if (system_fence && !mech.memop()) || (fused && !fusable) {
                return None;
            }
            Case::Pingpong { mech, order, system_fence, fused }
        }
        _ => return None,
    })
}

enum Case {
    Probe,
    BusyAlone,
    Busy(Mech),
    Held(Mech),
    Pingpong { mech: Mech, order: Order, system_fence: bool, fused: bool },
    /// One fused graph per shard of a given length: where the in-graph wait stops working.
    Fused { mech: Mech, ring: usize, order: Order },
}

fn run_case(name: &str, start: &OnceLock<Instant>) -> Result<(), String> {
    match parse_case(name).ok_or_else(|| format!("unknown case {name}"))? {
        Case::Probe => probe(),
        Case::BusyAlone => {
            let rig = rig_new(16, false, 0)?;
            let second = rig.pair.ctx[1].new_stream().map_err(e)?;
            let alone = warm_chain(&rig, raw_stream_ptr(&second))?;
            println!("HANDOFF\tbusy:alone\tchain_us={alone:.1}");
            Ok(())
        }
        Case::Busy(mech) => {
            let (alone, during) = busy(mech)?;
            println!("HANDOFF\tbusy:{mech:?}\tchain_alone_us={alone:.1}\tchain_during_us={during:.1}\tslowdown={:.2}", during / alone);
            Ok(())
        }
        Case::Held(mech) => {
            let (alone, during, release) = held(mech)?;
            println!("HANDOFF\theld:{mech:?}\tchain_alone_us={alone:.1}\tchain_during_us={during:.1}\theld_for_us={release:.1}\tslowdown={:.2}", during / alone);
            Ok(())
        }
        Case::Fused { mech, ring, order } => {
            let outcome = pingpong(mech, order, true, true, start, Some(ring))?;
            println!(
                "HANDOFF\tfused:{mech:?}:{ring}:{order:?}\thandoffs={}\tstale0={}\tbad0={}\tstale1={}\tbad1={}\tus_per_handoff={:.2}",
                ring,
                outcome.errors[0][0],
                outcome.errors[0][1],
                outcome.errors[1][0],
                outcome.errors[1][1],
                outcome.us_per_handoff,
            );
            Ok(())
        }
        Case::Pingpong { mech, order, system_fence, fused } => {
            let ring = ring_from_env();
            let batches = env_usize("INK_HANDOFF_BATCHES", 1);
            let outcome = pingpong(mech, order, system_fence, fused, start, None)?;
            println!(
                "HANDOFF\tpingpong:{mech:?}{}{}:{order:?}\thandoffs={}\tstale0={}\tbad0={}\tstale1={}\tbad1={}\tus_per_handoff={:.2}\tround_p50_us={:.2}\tround_max_us={:.2}\thop_spread_us={:.2}",
                if fused { "_fused" } else { "" },
                if system_fence { "_sysfence" } else { "" },
                batches * ring,
                outcome.errors[0][0],
                outcome.errors[0][1],
                outcome.errors[1][0],
                outcome.errors[1][1],
                outcome.us_per_handoff,
                outcome.round_p50_us,
                outcome.round_max_us,
                outcome.hop_spread_us,
            );
            Ok(())
        }
    }
}

/// Milliseconds since the case started, as of the last call of `progress`.
fn progress(start: &OnceLock<Instant>) {
    let started = start.get_or_init(Instant::now);
    PROGRESS_MS.store(started.elapsed().as_millis() as u64, Ordering::Relaxed);
}

static PROGRESS_MS: AtomicU64 = AtomicU64::new(0);

/// One case in this process, named by `INK_HANDOFF_CASE`, under a progress watchdog: the
/// process leaves when nothing has advanced for `INK_HANDOFF_WATCHDOG` seconds, however long
/// the whole case takes.
#[test]
#[ignore = "child of handoff_spike; it is started with INK_HANDOFF_CASE set"]
fn handoff_case() {
    let name = std::env::var("INK_HANDOFF_CASE").unwrap_or_default();
    let watched = name.clone();
    static START: OnceLock<Instant> = OnceLock::new();
    progress(&START);
    let stall = Duration::from_secs(env_usize("INK_HANDOFF_WATCHDOG", WATCHDOG_SECS as usize) as u64);
    std::thread::spawn(move || {
        let started = Instant::now();
        loop {
            std::thread::sleep(stall.min(Duration::from_millis(100)));
            let idle = started.elapsed().as_millis() as u64 - PROGRESS_MS.load(Ordering::Relaxed);
            if idle > stall.as_millis() as u64 {
                eprintln!("WATCHDOG: case {watched} made no progress for {idle} ms; leaving without the runtime's exit handlers");
                // Not `process::exit`: the HIP exit handlers wait on the stuck queue and never return.
                unsafe { libc::_exit(97) }
            }
        }
    });
    let result = run_case(&name, &START);
    match result {
        Ok(()) => {}
        Err(error) => {
            eprintln!("CASE-ERROR: {error}");
            std::process::exit(98);
        }
    }
}

const MECHANISMS: [Mech; 9] = [
    Mech::GraphEvent,
    Mech::MemOpLocal,
    Mech::MemOpPush,
    Mech::MemOpStreamLocal,
    Mech::MemOpStreamPush,
    Mech::HostEvent,
    Mech::AnyOrder,
    Mech::Relay,
    Mech::None,
];

fn case_names() -> Vec<String> {
    let orders = ["interleaved", "side0first", "side1first"];
    let mut names = vec!["probe".to_string(), "busy:alone".to_string()];
    // One graph launch (or stream enqueue) per step: the host between every handoff.
    for mech in MECHANISMS {
        for order in orders {
            names.push(format!("pingpong:{mech:?}:{order}"));
        }
    }
    for mech in [Mech::MemOpLocal, Mech::MemOpPush] {
        names.push(format!("pingpong:{mech:?}_sysfence:interleaved"));
    }
    // The form the engine would use: every step of a shard in one graph, two launches, with
    // the system fence the wait needs. How long can that graph be, and in which launch order?
    for mech in [Mech::None] {
        for order in orders {
            names.push(format!("pingpong:{mech:?}_fused:{order}"));
        }
    }
    for ring in [2, 4, 8, 16, 32, 64, 128, 256, 1024] {
        for mech in [Mech::MemOpLocal, Mech::MemOpPush] {
            for order in orders {
                names.push(format!("fused:{mech:?}:{ring}:{order}"));
            }
        }
    }
    for mech in [Mech::MemOpLocal, Mech::MemOpPush] {
        for order in orders {
            names.push(format!("pingpong:{mech:?}_fused_sysfence:{order}"));
        }
    }
    for mech in [Mech::GraphEvent, Mech::MemOpLocal, Mech::MemOpStreamLocal, Mech::HostEvent, Mech::Relay, Mech::None] {
        names.push(format!("busy:{mech:?}"));
    }
    // `None` is the control: the main stream takes the same kernels and no wait.
    for mech in [Mech::None, Mech::HostEvent, Mech::MemOpLocal, Mech::MemOpPush, Mech::MemOpStreamLocal, Mech::MemOpStreamPush] {
        names.push(format!("held:{mech:?}"));
    }
    names
}

/// Phase A spike: every case in its own child process (a hang is a result), then the table.
#[test]
#[ignore = "needs two ROCm GPUs; run with --ignored --nocapture --test-threads=1"]
fn handoff_spike() {
    let filter = std::env::var("INK_HANDOFF_CASE").unwrap_or_default();
    let exe = std::env::current_exe().expect("test binary path");
    // Rows go to a file as each case ends, so an interrupted run keeps what finished.
    let rows_path = std::env::var("INK_HANDOFF_ROWS").ok().map(|path| {
        let path = std::path::PathBuf::from(path);
        if path.is_absolute() { path } else { std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../").join(path) }
    });
    let keep = |row: &str| {
        if let Some(path) = &rows_path {
            if let Ok(mut file) = std::fs::OpenOptions::new().create(true).append(true).open(path) {
                use std::io::Write;
                let _ = writeln!(file, "{row}");
            }
        }
    };
    let mut rows: Vec<String> = Vec::new();
    for name in case_names() {
        let wanted: Vec<&str> = filter.split(',').filter(|part| !part.is_empty()).collect();
        if !wanted.is_empty() && !wanted.iter().any(|part| name.contains(part)) {
            continue;
        }
        let started = Instant::now();
        let watchdog = env_usize("INK_HANDOFF_WATCHDOG", WATCHDOG_SECS as usize);
        let mut child = std::process::Command::new(&exe)
            .args(["--exact", "driver::handoff_tests::handoff_case", "--ignored", "--nocapture", "--test-threads=1"])
            .env("INK_HANDOFF_CASE", &name)
            .env("INK_HANDOFF_WATCHDOG", watchdog.to_string())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .expect("spawn case");
        let mut timed_out = false;
        loop {
            match child.try_wait() {
                Ok(Some(_)) => break,
                Ok(None) => {
                    // The child's own watchdog leaves on a stall; this is only the absolute cap.
                    if started.elapsed() > Duration::from_secs(env_usize("INK_HANDOFF_CAP", 600) as u64) {
                        let _ = child.kill();
                        timed_out = true;
                        break;
                    }
                    std::thread::sleep(Duration::from_millis(50));
                }
                Err(_) => break,
            }
        }
        let output = child.wait_with_output().expect("case output");
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        let code = output.status.code().unwrap_or(-1);
        let verdict = if timed_out {
            "KILLED (no exit after the watchdog)".to_string()
        } else if code == 97 {
            "HUNG (watchdog)".to_string()
        } else if code != 0 {
            format!("ERROR exit {}", output.status)
        } else {
            "ok".to_string()
        };
        let notes: Vec<&str> = stderr
            .lines()
            .filter(|line| {
                !line.contains("running 1 test") && !line.contains("test result") && !line.trim().is_empty()
            })
            .collect();
        eprintln!("[{:.1}s] {name}: {verdict}", started.elapsed().as_secs_f64());
        if verdict == "ok" {
            // The harness prints "test ... " without a newline, so the first line is glued to it.
            for line in stdout.lines().filter_map(|line| line.find("HANDOFF\t").map(|at| &line[at..])) {
                rows.push(line.to_string());
                keep(line);
            }
            for note in &notes {
                let row = format!("NOTE\t{name}\t{note}");
                rows.push(row.clone());
                keep(&row);
            }
        } else {
            for note in &notes {
                eprintln!("    {note}");
            }
            let row = format!("HANDOFF\t{name}\t{verdict}");
            rows.push(row.clone());
            keep(&row);
        }
    }
    println!();
    println!("=== Phase A handoff spike ===");
    for row in &rows {
        println!("{row}");
    }
}

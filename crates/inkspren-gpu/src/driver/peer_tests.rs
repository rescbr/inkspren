// Two devices in one process: module load + launch on each, then crossing latency per transport.
// Microbenchmark, run explicitly:
//   cargo test --release --locked -p inkspren-gpu --features rocm,iq3,q4,serve,cartridge --lib two_devices -- --ignored --nocapture --test-threads=1
// INK_PEER_TRANSPORT selects phase 1's request (default auto); phase 2 always opts into native
// unless INK_PEER_TEST_NATIVE=0, so the default configuration is measured with peer access off.
use std::time::{Duration, Instant};

use rocmrc::hip::result;

use super::{
    load_module, validate_device, Buffer, Function, LaunchConfig,
    PeerTransport, PushKernelArg, ShardPair, Stream, TransportRequest,
};
use crate::model::abi::{ArgPack, Argument};

const E: usize = 2304;
const KIB: usize = 1024;
const MIB: usize = 1024 * 1024;
const MAX_BYTES: usize = 12 * MIB;
const WARMUP: usize = 10;

// Mirrors RingXferArgs in schedule/wavefront.rs; mode 2 copies A[arena_vec_off] to
// A[ring_vec_off + k * E] per row, count = 0 makes it a no-op launch.
#[repr(C)]
#[derive(Clone, Copy)]
struct RingXferArgs {
    ring_lo: u32,
    ring_hi: u32,
    ring_row_stride: u32,
    ring_vec_off: u32,
    arena_stride: u32,
    arena_vec_off: u32,
    rows: u32,
    mode: u32,
    count: u32,
}
unsafe impl Argument for RingXferArgs {}
const _: () = assert!(std::mem::size_of::<RingXferArgs>() == 36);

struct Side {
    function: Function,
    act: Buffer<f32>,
    other: Buffer<u8>,
}

fn ring_xfer(side: &mut Side, stream: &Stream, args: &RingXferArgs, count: u32) -> crate::Result<()> {
    let pack = ArgPack::new(std::slice::from_ref(args));
    let mut call = stream.launch_builder(&side.function);
    call.arg(&side.other)
        .arg(&side.other)
        .arg(&mut side.act)
        .arg(&side.other)
        .arg(&side.other)
        .arg(&side.other)
        .arg(&pack);
    let config = LaunchConfig {
        grid_dim: ((E / 256) as u32, count.max(1), 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    unsafe { call.launch(config)? };
    Ok(())
}

fn noop(side: &mut Side, stream: &Stream) -> crate::Result<()> {
    let args = RingXferArgs {
        ring_lo: 0,
        ring_hi: 0,
        ring_row_stride: 0,
        ring_vec_off: 0,
        arena_stride: 0,
        arena_vec_off: 0,
        rows: 1,
        mode: 2,
        count: 0,
    };
    ring_xfer(side, stream, &args, 0)
}

fn bench(iters: usize, mut body: impl FnMut() -> crate::Result<()>) -> crate::Result<Duration> {
    for _ in 0..WARMUP {
        body()?;
    }
    let started = Instant::now();
    for _ in 0..iters {
        body()?;
    }
    Ok(started.elapsed() / iters as u32)
}

fn us(time: Duration) -> f64 {
    time.as_secs_f64() * 1e6
}

fn gib(bytes: usize, time: Duration) -> f64 {
    bytes as f64 / time.as_secs_f64() / (1u64 << 30) as f64
}

fn name(transport: PeerTransport) -> &'static str {
    match transport {
        PeerTransport::Dmabuf => "dma-buf",
        PeerTransport::Native => "native",
        PeerTransport::Bounce => "bounce",
    }
}

fn size_label(bytes: usize) -> String {
    format!("{} KiB", bytes / KIB)
}

/// One `ShardPair` from open to drop: per-device module check, transport selection, byte-exact
/// checks per transport in both directions, the latency table, and the ping-pong. Dropping the
/// pair releases its dma-buf state, which is checked for errors afterwards.
fn phase(request: TransportRequest, code: &[u8]) -> crate::Result<()> {
    let mut pair = ShardPair::new(0, 1)?;
    let contexts = pair.ctx.clone();
    println!(
        "devices: [{}] {} | [{}] {}",
        0,
        pair.ctx[0].name()?,
        1,
        pair.ctx[1].name()?
    );
    for ctx in &pair.ctx {
        let _ = validate_device(ctx)?;
    }
    let mut sides = [None, None];
    for i in 0..2 {
        // The same code object, loaded per device and launched on that device.
        let module = load_module(&pair.ctx[i], code)?;
        let stream = &pair.stream[i];
        let mut side = Side {
            function: module.load_function("k_ring_xfer")?,
            act: stream.alloc_zeros(2 * E)?,
            other: stream.alloc_zeros::<u8>(64)?,
        };
        let pattern: Vec<f32> = (0..E).map(|i| i as f32 * 0.25 - 7.0).collect();
        stream.memcpy_htod(&pattern[..], &mut side.act.slice_mut(..E))?;
        let args = RingXferArgs {
            ring_vec_off: E as u32,
            arena_stride: (2 * E) as u32,
            rows: 1,
            mode: 2,
            count: 1,
            ..noop_args()
        };
        ring_xfer(&mut side, stream, &args, 1)?;
        let back = stream.clone_dtoh(&side.act.slice(E..))?;
        stream.synchronize()?;
        assert_eq!(back, pattern, "k_ring_xfer on GPU {i}");
        sides[i] = Some(side);
    }
    let [side0, side1] = &mut sides;
    let (side0, side1) = (side0.as_mut().unwrap(), side1.as_mut().unwrap());
    println!("module state.module loaded and k_ring_xfer verified on both devices");
    for i in 0..2 {
        println!("GPU {i} free VRAM: {:.2} GiB", pair.free_vram(i).unwrap_or(0) as f64 / (1u64 << 30) as f64);
    }

    let can_access = pair.peer_access_supported()?;
    println!(
        "hipDeviceCanAccessPeer: 0 -> 1: {} | 1 -> 0: {}  (requested transport: {request:?})",
        can_access[0], can_access[1]
    );
    let selected = pair.select_transport(request)?;
    println!(
        "transport selected: {} | HIP peer access enabled: {} | dma-buf mapping byte-exact: {}",
        name(selected),
        pair.peer,
        pair.dmabuf_ok
    );
    let transports: Vec<PeerTransport> = [PeerTransport::Dmabuf, PeerTransport::Native, PeerTransport::Bounce]
        .into_iter()
        .filter(|transport| pair.transport_available(*transport))
        .collect();

    let raw = [pair.malloc_shared(0, MAX_BYTES)?, pair.malloc_shared(1, MAX_BYTES)?];
    let streams = [&pair.stream[0], &pair.stream[1]];

    // Byte-exactness per transport, 0 -> 1 and 1 -> 0.
    let bytes = 46 * KIB;
    let pattern: Vec<u8> = (0..bytes).map(|i| (i * 7 % 251) as u8).collect();
    let zeros = vec![0u8; bytes];
    for transport in &transports {
        for (from, to) in [(0usize, 1), (1, 0)] {
            pair.ctx[from].bind_to_thread()?;
            unsafe { result::memcpy_htod_sync(raw[from], &pattern)? };
            pair.ctx[to].bind_to_thread()?;
            unsafe { result::memcpy_htod_sync(raw[to], &zeros)? };
            pair.copy_with(*transport, raw[to], raw[from], bytes, streams[from], streams[to])?;
            pair.sync()?;
            pair.ctx[to].bind_to_thread()?;
            let mut back = vec![0u8; bytes];
            unsafe { result::memcpy_dtoh_sync(&mut back, raw[to])? };
            assert_eq!(back, pattern, "{} copy {from} -> {to}", name(*transport));
        }
    }
    println!(
        "byte-exact 0 -> 1 and 1 -> 0: {}",
        transports.iter().map(|transport| name(*transport)).collect::<Vec<_>>().join(", ")
    );

    let sync_only = bench(200, || pair.sync())?;
    let noop_only = bench(300, || {
        noop(side1, streams[1])?;
        pair.sync()
    })?;
    let event_cross = bench(300, || {
        pair.record_then_wait(streams[0], streams[1])?;
        noop(side1, streams[1])?;
        pair.sync()
    })?;
    let event_same = bench(300, || {
        pair.record_then_wait(streams[1], streams[1])?;
        noop(side1, streams[1])?;
        pair.sync()
    })?;
    println!();
    println!("host overhead: sync both streams {:#.1} us | no-op launch + sync {:#.1} us", us(sync_only), us(noop_only));
    println!(
        "cross-device event record+wait (dependent no-op launch, minus launch+sync): {:#.1} us  [raw {:#.1}; same-device raw {:#.1}]",
        us(event_cross.saturating_sub(noop_only)),
        us(event_cross),
        us(event_same)
    );

    println!();
    println!("end-to-end 0 -> 1 crossing (event wait + copy + host sync), us / GB/s");
    let head: Vec<String> = transports.iter().flat_map(|transport| [format!("{} us", name(*transport)), format!("{} GB/s", name(*transport))]).collect();
    println!("{:>10}  {}", "payload", head.iter().map(|h| format!("{:>13}", h)).collect::<Vec<_>>().join("  "));
    for &bytes in &[9 * KIB, 46 * KIB, 1200 * KIB, MAX_BYTES] {
        let iters = (60 * MIB / bytes).clamp(30, 300);
        let mut cells: Vec<String> = Vec::new();
        for transport in &transports {
            let time = bench(iters, || {
                pair.copy_with(*transport, raw[1], raw[0], bytes, streams[0], streams[1])?;
                pair.sync()
            })?;
            cells.push(format!("{:>13.1}", us(time)));
            cells.push(format!("{:>13.1}", gib(bytes, time)));
        }
        println!("{:>10}  {}", size_label(bytes), cells.join("  "));
    }

    // Per-token pattern: five alternating-direction crossings, each followed by a
    // dependent launch on the receiving device.
    let hops = 5;
    println!();
    for transport in transports {
        let ping_pong = bench(200, || {
            for hop in 0..hops {
                let (from, to) = (hop % 2, 1 - hop % 2);
                pair.copy_with(transport, raw[to], raw[from], 46 * KIB, streams[from], streams[to])?;
                match to {
                    0 => noop(side0, streams[0]),
                    _ => noop(side1, streams[1]),
                }?;
            }
            pair.sync()
        })?;
        println!(
            "ping-pong {hops} x 46 KiB alternating ({}, + no-op launch per hop): {:#.1} us round trip, {:#.1} us per hop",
            name(transport),
            us(ping_pong),
            us(ping_pong) / hops as f64
        );
    }

    pair.sync()?;
    for ctx in &pair.ctx {
        ctx.check_err()?;
    }
    drop(pair);
    println!("pair dropped: streams drained, dma-buf imports and exports unmapped and released");
    for ctx in &contexts {
        ctx.check_err()?;
    }
    Ok(())
}

#[test]
#[ignore = "needs two ROCm GPUs; microbenchmark, run with --ignored --nocapture"]
fn two_devices_peer_crossing() -> crate::Result<()> {
    let code = include_bytes!(concat!(env!("OUT_DIR"), "/state.module"));
    let request = TransportRequest::from_env();
    println!("== phase 1: INK_PEER_TRANSPORT={request:?} (HIP peer access is enabled only for native)");
    phase(request, code)?;
    if request != TransportRequest::Native && std::env::var("INK_PEER_TEST_NATIVE").ok().as_deref() != Some("0") {
        println!();
        println!("== phase 2: native opt-in: hipDeviceEnablePeerAccess on, hipMemcpyPeerAsync over peer-mapped memory");
        phase(TransportRequest::Native, code)?;
    }
    Ok(())
}

fn noop_args() -> RingXferArgs {
    RingXferArgs {
        ring_lo: 0,
        ring_hi: 0,
        ring_row_stride: 0,
        ring_vec_off: 0,
        arena_stride: 0,
        arena_vec_off: 0,
        rows: 1,
        mode: 2,
        count: 0,
    }
}

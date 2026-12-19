//! Pipeline split: shard 1 of the model and the two-device crossing protocol.
use super::super::device::Device;
use super::{Result, VecAlloc, E};
use crate::driver::{DevicePtr, ShardPair};
use arrayvec::ArrayVec;
use inkspren_core::traversal::shard_of;

/// f32 words of the implant signal values (`implant::signal_bus::MAX_SLOTS`).
const BUS_WORDS: u32 = 64;

/// `INKSPREN_TRACE_CROSSING=1`: one stderr line per crossing (rows, bytes, enqueue µs).
fn trace_crossing() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("INKSPREN_TRACE_CROSSING").is_some())
}

/// The second shard of a split engine: its `Device` and the pair both shards launch on.
/// Shard 0 is the engine's primary `Device`. Nothing here launches; every launch binds the
/// thread to its own stream's device.
pub(crate) struct Split {
    /// Declared first so shard 1's buffers drop before the pair tears its shared mappings down.
    pub device: Device,
    pub pair: ShardPair,
    /// Armed by `INKSPREN_TRACE_PIPELINE=1`: GPU timings of the split prefill's segments and crossings.
    pub trace: Option<PipeTrace>,
    /// Pinned one-word readback of shard 0's verify cutoff (`Step::split_cutoff`).
    pub cutoff: std::cell::RefCell<Option<crate::driver::ReadBack<u32>>>,
}

/// `INKSPREN_TRACE_PIPELINE=1`: per-chunk stage timings of the split prefill on stderr.
pub(crate) fn trace_pipeline() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("INKSPREN_TRACE_PIPELINE").is_some())
}

/// `INKSPREN_PIPELINED_PREFILL=0` keeps the split prefill sequential (chunk after chunk).
pub(crate) fn pipelined_prefill() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var_os("INKSPREN_PIPELINED_PREFILL").is_some_and(|v| v == "0"))
}

/// What a traced span measures.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    /// Visits of one segment on their shard's stream (ends before the crossing gather).
    Segment,
    /// Crossing gather on the source shard.
    Gather,
    /// A stream waiting for the other shard: the destination's crossing wait, or the source's
    /// staging guard.
    Stall,
    /// Crossing scatter on the destination shard.
    Scatter,
}

/// One timed span; both events sit on `shard`'s stream.
struct Span {
    kind: Kind,
    shard: usize,
    label: String,
    start: crate::driver::Event,
    end: Option<crate::driver::Event>,
}

/// Segment and crossing timings of a split prefill, one open span per shard stream; read
/// after both streams drain. Events mark FIFO positions, so the spans of a shard are its
/// timeline in order whatever the host enqueue order.
pub(crate) struct PipeTrace {
    spans: Vec<Span>,
    /// Open span of each shard's stream.
    open: [Option<usize>; 2],
    chunk: usize,
    segment: usize,
    /// Host ms (since `new`) at which each chunk's enqueue finished.
    host: Vec<f64>,
    started: std::time::Instant,
}

impl PipeTrace {
    /// An empty trace; host time starts now.
    pub(crate) fn new() -> Self {
        Self {
            spans: Vec::new(),
            open: [None, None],
            chunk: 0,
            segment: 0,
            host: Vec::new(),
            started: std::time::Instant::now(),
        }
    }

    fn event(stream: &crate::driver::Stream) -> crate::driver::Event {
        stream.record_event(Some(0)).expect("timing event")
    }

    /// Host ms at which the current chunk's enqueue finished.
    pub(crate) fn chunk_enqueued(&mut self) {
        self.host.push(self.started.elapsed().as_secs_f64() * 1e3);
    }

    /// The next segment opened on either shard belongs to `chunk`'s segment `segment`.
    pub(crate) fn set_segment(&mut self, chunk: usize, segment: usize) {
        self.chunk = chunk;
        self.segment = segment;
    }

    fn close(&mut self, shard: usize, stream: &crate::driver::Stream) {
        if let Some(index) = self.open[shard].take() {
            self.spans[index].end = Some(Self::event(stream));
        }
    }

    /// Opens a span on `shard`'s stream; a segment ends the one open there, a crossing span
    /// sits between two segments and is closed by `end_last`.
    fn open(&mut self, kind: Kind, shard: usize, stream: &crate::driver::Stream) {
        if kind == Kind::Segment {
            self.close(shard, stream);
        }
        let label = format!("c{}.{}", self.chunk, self.segment);
        let start = Self::event(stream);
        self.spans.push(Span { kind, shard, label, start, end: None });
        if kind == Kind::Segment {
            self.open[shard] = Some(self.spans.len() - 1);
        }
    }

    fn end_last(&mut self, kind: Kind, shard: usize, stream: &crate::driver::Stream) {
        let end = Self::event(stream);
        if let Some(index) = self.spans.iter().rposition(|s| s.kind == kind && s.shard == shard && s.end.is_none()) {
            self.spans[index].end = Some(end);
            if self.open[shard] == Some(index) {
                self.open[shard] = None;
            }
        }
    }

    /// Opens the first segment of the current chunk, on shard 0's stream.
    pub(crate) fn begin(&mut self, stream: &crate::driver::Stream) {
        self.open(Kind::Segment, 0, stream);
    }

    /// Closes the segment on shard `from` and opens the next on `to` (each shard's own stream).
    pub(crate) fn switch(&mut self, from: usize, to: usize, source: &crate::driver::Stream, target: &crate::driver::Stream) {
        self.close(from, source);
        self.open(Kind::Segment, to, target);
    }

    /// Closes the open segment of shard `shard`'s stream.
    pub(crate) fn finish(&mut self, shard: usize, stream: &crate::driver::Stream) {
        self.close(shard, stream);
    }

    /// The source's staging guard: shard `from` waits for the destination's last staging read.
    pub(crate) fn guard(&mut self, from: usize, stream: &crate::driver::Stream, wait: impl FnOnce() -> crate::Result<()>) -> crate::Result<()> {
        self.open(Kind::Stall, from, stream);
        wait()?;
        self.end_last(Kind::Stall, from, stream);
        Ok(())
    }

    /// Crossing gather on `from`.
    pub(crate) fn gather<T>(&mut self, from: usize, stream: &crate::driver::Stream, f: impl FnOnce() -> crate::Result<T>) -> crate::Result<T> {
        self.open(Kind::Gather, from, stream);
        let value = f()?;
        self.end_last(Kind::Gather, from, stream);
        Ok(value)
    }

    /// The destination `to` waiting for the source's event.
    pub(crate) fn wait(&mut self, to: usize, stream: &crate::driver::Stream, f: impl FnOnce() -> crate::Result<()>) -> crate::Result<()> {
        self.open(Kind::Stall, to, stream);
        f()?;
        self.end_last(Kind::Stall, to, stream);
        Ok(())
    }

    /// Crossing scatter on `to`.
    pub(crate) fn scatter<T>(&mut self, to: usize, stream: &crate::driver::Stream, f: impl FnOnce() -> crate::Result<T>) -> crate::Result<T> {
        self.open(Kind::Scatter, to, stream);
        let value = f()?;
        self.end_last(Kind::Scatter, to, stream);
        Ok(value)
    }

    /// Prints each shard's timeline (ms per segment, `w` = crossing wait, `g`/`p` = gather and
    /// scatter) and its busy / waiting totals; both streams must be idle.
    pub(crate) fn report(&self) -> crate::Result<()> {
        let wall = self.started.elapsed().as_secs_f64() * 1e3;
        for shard in 0..2 {
            let mut line = String::new();
            let (mut busy, mut stall) = (0f64, 0f64);
            let mut origin = None;
            let mut timed = Vec::new();
            for span in self.spans.iter().filter(|s| s.shard == shard) {
                let Some(end) = span.end.as_ref() else { continue };
                let Ok(raw) = span.start.elapsed_ms(end) else { continue };
                timed.push((span, raw as f64));
            }
            for &(span, value) in &timed {
                let since = match origin {
                    None => {
                        origin = Some(&span.start);
                        0.0
                    }
                    Some(first) => first.elapsed_ms(&span.start).map_or(0.0, |ms| ms as f64),
                };
                match span.kind {
                    Kind::Segment => line.push_str(&format!(" {}@{since:.0}={value:.0}", span.label)),
                    Kind::Gather => line.push_str(&format!(" g={value:.1}")),
                    Kind::Scatter => line.push_str(&format!(" p={value:.1}")),
                    Kind::Stall => {
                        if value >= 0.5 {
                            line.push_str(&format!(" w={value:.0}"));
                        }
                        stall += value;
                    }
                }
                if !matches!(span.kind, Kind::Stall) {
                    busy += value;
                }
            }
            eprintln!("[pipe] shard {shard}:{line}");
            // A shard's waits sit inside its segment spans: they are idle time, not work.
            busy -= stall;
            eprintln!(
                "[pipe] shard {shard}: busy {:.0} ms | crossing wait {:.0} ms | idle {:.0} ms | host wall {wall:.0} ms",
                busy,
                stall,
                (wall - busy - stall).max(0.0)
            );
        }
        if !self.host.is_empty() {
            let times: Vec<String> = self.host.iter().map(|t| format!("{t:.0}")).collect();
            eprintln!("[pipe] host enqueued the last sub-chunk at {} ms", times.last().map(|t| t.as_str()).unwrap_or("0"));
        }
        Ok(())
    }
}

/// Vectors the next shard reads after a device boundary: the current residual, every live
/// block start and the pass pins, without duplicates.
fn crossing_set(cur: usize, blocks: &[usize], pinned: &[usize]) -> ArrayVec<usize, 9> {
    let mut set = ArrayVec::new();
    for vector in std::iter::once(cur).chain(blocks.iter().copied()).chain(pinned.iter().copied()) {
        if !set.contains(&vector) {
            set.push(vector);
        }
    }
    set
}

/// One row group of a crossing: `(source address, words per row, rows, source stride)`.
pub(crate) type Group = (u64, u32, u32, u32);

/// A device boundary of a split forward. The host replays it between the two segment graphs
/// with the crossing protocol.
#[derive(Clone)]
pub(crate) struct Crossing {
    pub(crate) to: usize,
    /// Arena vectors stale on `to`, in staging order.
    vectors: ArrayVec<usize, 9>,
    /// Every live vector at the boundary (`crossing_set`), staged order: a staggered step
    /// carries all of them, since another request's segments ran on `to` in between.
    live: ArrayVec<usize, 9>,
    row_base: u32,
    rows: u32,
    /// Draft taps (bit `tap`) written on the source shard since its last crossing; they ride
    /// this one into the head shard's tap lease, which the drafter reads.
    taps: u8,
    /// First lease row of the chunk's taps (pipelined prefill gives each sub-chunk its own).
    tap_row: u32,
    /// The scatter into the destination arena is the first node of the destination segment's
    /// graph and reads the fixed capture staging buffer; the host only gathers and orders.
    in_graph: bool,
}

impl Crossing {
    /// Whether the destination segment's graph scatters this crossing itself (solo replay).
    pub(super) fn scatter_in_graph(&self) -> bool {
        self.in_graph
    }
}

/// Stream capture of a split forward: one graph per segment, each on its shard's stream.
pub(super) struct SegmentCapture {
    pub(super) current: std::sync::Arc<crate::driver::Stream>,
    pub(super) segments: Vec<super::decode_graph::DecodeGraph>,
    pub(super) cuts: Vec<Crossing>,
    pub(super) total_nodes: usize,
}

impl SegmentCapture {
    /// Ends the last segment on the current stream. Binds the thread to that stream's device.
    pub(super) fn finish(mut self) -> Result<Self> {
        let graph = crate::driver::end_graph_capture(&self.current)?;
        self.total_nodes += crate::driver::graph_nodes(&self.current, graph)?;
        self.segments
            .push(super::GraphBuilder::finish_captured(&self.current, graph)?);
        Ok(self)
    }
}

impl super::Shards<'_> {
    /// Selected shard index: always 0 without a split.
    #[inline]
    pub(super) fn index(&self) -> usize {
        match self {
            Self::Single(_) => 0,
            #[cfg(all(feature = "rocm", feature = "iq3"))]
            Self::Split { shard, .. } => *shard,
        }
    }

    /// Device of shard `index`; only shard 0 exists without a split.
    pub(super) fn shard(&mut self, index: usize) -> Option<&mut Device> {
        match self {
            Self::Single(device) => (index == 0).then_some(&mut **device),
            #[cfg(all(feature = "rocm", feature = "iq3"))]
            Self::Split { first, second, .. } => match index {
                0 => Some(&mut **first),
                _ => Some(&mut second.device),
            },
        }
    }

    /// Selects shard `index` for the next launches without a visit (split only).
    pub(super) fn set_shard(&mut self, index: usize) {
        if let Self::Split { shard, .. } = self {
            *shard = index;
        }
    }

    /// Shared twin of `shard`.
    pub(super) fn shard_ref(&self, index: usize) -> Option<&Device> {
        match self {
            Self::Single(device) => (index == 0).then_some(&**device),
            #[cfg(all(feature = "rocm", feature = "iq3"))]
            Self::Split { first, second, .. } => match index {
                0 => Some(&**first),
                _ => Some(&second.device),
            },
        }
    }

    /// The shard owning the output head (shard 1, else the single device).
    pub(super) fn tail_ref(&self) -> &Device {
        self.shard_ref(1).unwrap_or_else(|| self.shard_ref(0).expect("shard 0"))
    }

    /// Whether every shard can capture whole-step decode graphs.
    pub(super) fn can_capture_whole(&self) -> bool {
        self.shard_ref(0).is_some_and(Device::can_capture_whole_decode)
            && self.shard_ref(1).is_none_or(Device::can_capture_whole_decode)
    }

    /// The split's prefill trace when `INKSPREN_TRACE_PIPELINE=1` armed one.
    pub(super) fn trace_mut(&mut self) -> Option<&mut PipeTrace> {
        match self {
            #[cfg(all(feature = "rocm", feature = "iq3"))]
            Self::Split { second, .. } => second.trace.as_mut(),
            _ => None,
        }
    }

    /// The split's armed prefill trace, taken out for the closure.
    pub(super) fn with_trace<R>(&mut self, f: impl FnOnce(Option<&mut PipeTrace>, &Self) -> R) -> R {
        let trace = self.take_trace();
        let mut trace = trace;
        let value = f(trace.as_mut(), self);
        self.put_trace(trace);
        value
    }

    /// Takes the split's armed prefill trace out, so both shards stay borrowable.
    pub(super) fn take_trace(&mut self) -> Option<PipeTrace> {
        match self {
            #[cfg(all(feature = "rocm", feature = "iq3"))]
            Self::Split { second, .. } => second.trace.take(),
            _ => None,
        }
    }

    /// Shard 0's verify cutoff readback, allocated on first use (split only).
    pub(super) fn cutoff_readback(&self) -> Option<&std::cell::RefCell<Option<crate::driver::ReadBack<u32>>>> {
        match self {
            Self::Split { second, .. } => Some(&second.cutoff),
            _ => None,
        }
    }

    /// Puts back a trace taken by `take_trace`.
    pub(super) fn put_trace(&mut self, trace: Option<PipeTrace>) {
        if let Self::Split { second, .. } = self {
            second.trace = trace;
        }
    }

    /// Streams of shards `from` and `1 - from` with the pair; split only.
    fn streams(&self, from: usize) -> (std::sync::Arc<crate::driver::Stream>, std::sync::Arc<crate::driver::Stream>, &ShardPair) {
        let Self::Split { first, second, .. } = self else {
            unreachable!("crossing without a split")
        };
        let (source, target): (&Device, &Device) = match from {
            0 => (&**first, &second.device),
            _ => (&second.device, &**first),
        };
        (source.stream.clone(), target.stream.clone(), &second.pair)
    }

    /// Host-enqueued crossing `from`→`1 - from` of `groups` into `targets` (same order and
    /// sizes): staging gather on the source stream, one cross-device event wait, then the
    /// peer scatter on the destination stream unless `in_graph` (then it is the first node of
    /// the destination's segment graph and reads the fixed capture staging buffer). Binds the
    /// thread to each stream's device; no host sync.
    pub(super) fn cross(
        &mut self,
        from: usize,
        groups: &[Group],
        targets: &[Group],
        in_graph: bool,
    ) -> Result<Option<u64>> {
        let started = trace_crossing().then(std::time::Instant::now);
        let (source_stream, target_stream, pair) = self.streams(from);
        // The source's staging buffer may still be read by the destination's last scatter:
        // only a second crossing in the same direction needs the guard (the opposite-direction
        // crossing in between already waited on that read).
        let guard = pair.staging_needs_guard(from);
        // `pair` borrows both shards, so the trace steps out for the duration.
        let mut trace = self.take_trace();
        let crossing = self.cross_traced(
            from,
            &source_stream,
            &target_stream,
            guard,
            groups,
            targets,
            in_graph,
            trace.as_mut(),
        );
        self.put_trace(trace);
        let staged = crossing?;
        if let Some(started) = started {
            let bytes: usize = groups.iter().map(|g| g.1 as usize * g.2 as usize * 4).sum();
            eprintln!(
                "[crossing] {from}->{} groups={} rows={} bytes={bytes} in_graph={in_graph} enqueue_us={:.0}",
                1 - from,
                groups.len(),
                groups.first().map_or(0, |g| g.2),
                started.elapsed().as_secs_f64() * 1e6
            );
        }
        Ok(staged)
    }

    /// Guard, gather, event wait and scatter of one crossing; each stage is bracketed by two
    /// events on its own shard's stream when `trace` is armed.
    #[allow(clippy::too_many_arguments)]
    fn cross_traced(
        &mut self,
        from: usize,
        source_stream: &std::sync::Arc<crate::driver::Stream>,
        target_stream: &std::sync::Arc<crate::driver::Stream>,
        guard: bool,
        groups: &[Group],
        targets: &[Group],
        in_graph: bool,
        mut trace: Option<&mut PipeTrace>,
    ) -> Result<Option<u64>> {
        let Self::Split { second, .. } = self else {
            unreachable!("crossing without a split")
        };
        let pair = &second.pair;
        if groups.is_empty() {
            return Ok(None);
        }
        // Several staging slots order a gather behind the scatter that frees its own slot.
        let guard = if !in_graph && pair.order_gather(from, source_stream, target_stream)? {
            false
        } else {
            guard
        };
        let run = |trace: &mut Option<&mut PipeTrace>| -> Result<Option<u64>> {
            if guard {
                let wait = || pair.record_then_wait(target_stream, source_stream);
                match trace {
                    Some(trace) => trace.guard(from, source_stream, wait)?,
                    None => wait()?,
                }
            }
            let stage = || pair.stage_groups(source_stream, groups, in_graph);
            let staged = match trace {
                Some(trace) => trace.gather(from, source_stream, stage)?,
                None => stage()?,
            };
            let Some(staged) = staged.into_iter().next() else {
                return Ok(None);
            };
            let wait = || pair.record_then_wait(source_stream, target_stream);
            match trace {
                Some(trace) => trace.wait(1 - from, target_stream, wait)?,
                None => wait()?,
            }
            if !in_graph {
                let scatter = || {
                    let mut copies = Vec::with_capacity(targets.len());
                    let mut offset = 0usize;
                    for (target, (_, words, rows, _)) in targets.iter().zip(groups) {
                        copies.push((target.0, staged + offset as u64, *words, *rows, target.3));
                        offset += *words as usize * *rows as usize * 4;
                    }
                    pair.copy_rows_many(target_stream, &copies)
                };
                match trace {
                    Some(trace) => trace.scatter(1 - from, target_stream, scatter)?,
                    None => scatter()?,
                }
                // The destination has read this staging slot; the gather `stage_slots` later
                // may refill it.
                pair.scatter_done(from, target_stream)?;
            }
            Ok(Some(staged))
        };
        run(&mut trace)
    }
}

impl super::Step<'_> {
    /// Device-boundary crossing before a visit: copies the vectors of arena rows `rows` that
    /// shard `to` reads next (current residual, block starts, pins, stale draft taps) from the
    /// shard that last wrote them into the same ids on `to`, then selects `to` for the next
    /// launches. Host enqueues only. While a split forward is captured the boundary ends the
    /// source segment's capture, gathers eagerly, and starts the destination segment's capture
    /// with the scatter as its first node. No-op without a split (shard 0 always).
    pub(super) fn enter_shard(
        &mut self,
        layer: usize,
        cur: usize,
        blocks: &[usize],
        pinned: &[usize],
        va: &mut VecAlloc,
        rows: std::ops::Range<usize>,
    ) -> Result<()> {
        let to = shard_of(layer);
        if !self.device.is_split() {
            va.shard = 0;
            return Ok(());
        }
        let from = self.device.index();
        va.shard = to;
        self.device.select(layer);
        #[cfg(all(feature = "rocm", feature = "iq3"))]
        {
            self.verifier_prefix = self.verifier_journals[self.device.index()];
        }
        if to != from {
            self.device.with_trace(|trace, shards| {
                if let Some(trace) = trace {
                    let (source, target, _) = shards.streams(from);
                    trace.switch(from, to, &source, &target);
                }
            });
        }
        if to == from {
            return Ok(());
        }

        let mut cut = Crossing {
            to,
            vectors: ArrayVec::new(),
            live: ArrayVec::new(),
            row_base: (rows.start * self.ar.stride as usize) as u32,
            rows: rows.len() as u32,
            taps: self.taps_stale,
            tap_row: self.tap_row as u32,
            // A staggered step shares the fixed capture staging buffer with another step in
            // flight: its scatters stay eager and take rotating staging slots instead.
            in_graph: self.split_capture.is_some() && !self.carry_all,
        };
        self.taps_stale = 0;
        cut.live = crossing_set(cur, blocks, pinned);
        if std::env::var_os("INKSPREN_DBG_ALLV").is_some() {
            cut.live = (0..8).collect();
            eprintln!("[dbgv] n={} live={:?} vectors={:?}", va.n, cut.live, cut.vectors);
        }
        for vector in cut.live.iter().copied() {
            let bit = 1u32 << vector;
            // Staggered steps share the arena rows: a vector the far shard already holds is
            // still carried, since another request's segments may have overwritten it here.
            if va.dirty[from] & bit == 0 || (!self.carry_all && va.dirty[to] & bit != 0) {
                continue;
            }
            cut.vectors.push(vector);
            va.dirty[to] |= bit;
        }
        let Some(mut capture) = self.split_capture.take() else {
            return self.cross(&cut).map(|_| ());
        };
        // End the source segment, gather and order eagerly, then let the capture continue on
        // the destination stream with the scatter as its first node. On failure the caller's
        // `capture_split` ends whatever capture is still open and discards the graphs.
        let next = self.device.shard_ref(to).expect("crossing into a split shard").stream.clone();
        let switched = (|| -> Result<()> {
            let graph = crate::driver::end_graph_capture(&capture.current)?;
            capture.total_nodes += crate::driver::graph_nodes(&capture.current, graph)?;
            capture.segments.push(super::GraphBuilder::finish_captured(&capture.current, graph)?);
            capture.cuts.push(cut.clone());
            let Some(staged) = self.cross(&cut)? else {
                return Ok(());
            };
            let (groups, targets) = self.crossing_groups_live(&cut, false)?;
            let mut copies = Vec::with_capacity(targets.len());
            let mut offset = 0usize;
            for (target, (_, words, rows, _)) in targets.iter().zip(&groups) {
                copies.push((target.0, staged + offset as u64, *words, *rows, target.3));
                offset += *words as usize * *rows as usize * 4;
            }
            capture.current = next.clone();
            crate::driver::begin_graph_capture(&next)?;
            if cut.in_graph {
                let (_, target_stream, pair) = self.device.streams(1 - cut.to);
                pair.copy_rows_many(&target_stream, &copies)
            } else {
                Ok(())
            }
        })();
        self.split_capture = Some(capture);
        switched
    }

    /// Row groups of `cut`: sources on shard `1 - to`, destinations on `to`, in staging order
    /// (arena vectors, carried draft taps, the implant signal values). `live` carries every
    /// live vector (staggered replay), else those stale on `to`; the implant signals come
    /// from `self.stagger_signals` when set (the members of a staggered round).
    fn crossing_groups_live(&self, cut: &Crossing, live: bool) -> Result<(Vec<Group>, Vec<Group>)> {
        let vectors: &ArrayVec<usize, 9> = if live { &cut.live } else { &cut.vectors };
        let from = 1 - cut.to;
        let stride = self.ar.stride;
        let mut groups = Vec::with_capacity(cut.vectors.len() + 4);
        let mut targets = Vec::with_capacity(cut.vectors.len() + 4);
        let at = |shard: usize, offset: usize| -> u64 {
            let device = self.device.shard_ref(shard).unwrap();
            let (pointer, _guard) = device.active_act().device_ptr(&device.stream);
            crate::driver::address(pointer) as u64 + (cut.row_base as usize + offset) as u64 * 4
        };
        for vector in vectors.iter().copied() {
            groups.push((at(from, vector * E), E as u32, cut.rows, stride));
            targets.push((at(cut.to, vector * E), E as u32, cut.rows, stride));
        }
        // The LoopCD-Hidden reference (written at layer 17, read at layer 18, both on shard 1)
        // sits outside the vector bank. A staggered round shares the arena rows: another
        // member's segments on that shard overwrite it between the two, so every crossing of
        // a staggered replay carries it along, from whichever shard holds the member's copy.
        if live {
            if let Some(reference) = self.ar.loopcd_reference {
                let (words, rows, pitch) = (2 * E as u32, cut.rows, 2 * E as u32);
                groups.push((at(from, reference as usize), words, rows, pitch));
                targets.push((at(cut.to, reference as usize), words, rows, pitch));
            }
        }
        // Draft taps 0 and 1 (slots 5 and 29) are produced on shard 0; the drafter reads the
        // whole lease on shard 1.
        for tap in 0..4 {
            if cut.taps & (1 << tap) == 0 {
                continue;
            }
            if let Some((group, target)) = self
                .device
                .shard_ref(from)
                .and_then(|device| device.tap_group(cut.rows, tap, cut.tap_row as usize))
                .zip(
                    self.device
                        .shard_ref(cut.to)
                        .and_then(|device| device.tap_group(cut.rows, tap, cut.tap_row as usize)),
                )
            {
                groups.push(group);
                targets.push(target);
            }
        }
        // Implant signals: a sensor on one shard gates actuators on the other.
        let signal = |shard: usize| match self.stagger_signals {
            Some(addresses) => addresses[shard],
            None => self.device.shard_ref(shard).and_then(Device::signal_bus_address),
        };
        if let Some(src) = signal(from) {
            groups.push((src, BUS_WORDS, 1, BUS_WORDS));
            targets.push((signal(cut.to).expect("both shards hold one plan"), BUS_WORDS, 1, BUS_WORDS));
        }
        Ok((groups, targets))
    }

    /// Staggered replay: the gather of the boundary before segment `i` (`i > 0`) on the
    /// shard that ran segment `i - 1`; returns the staging base and event slot for
    /// `stagger_scatter`. Binds the thread to that shard.
    pub(crate) fn stagger_gather(&mut self, graph: &crate::device::whole_decode::SegmentGraph, i: usize) -> Result<Option<(u64, usize)>> {
        let cut = &graph.cuts[i - 1];
        let (groups, _) = self.crossing_groups_live(cut, true)?;
        if groups.is_empty() {
            return Ok(None);
        }
        let (source, target, pair) = self.device.streams(1 - cut.to);
        pair.cross_gather(1 - cut.to, &source, &target, &groups).map_err(Into::into)
    }

    /// Staggered replay: the destination's wait for the gather and its eager scatter,
    /// right before segment `i` of `graph` runs there. Binds the thread to the destination.
    pub(crate) fn stagger_scatter(&mut self, graph: &crate::device::whole_decode::SegmentGraph, i: usize, staged: (u64, usize)) -> Result<()> {
        let cut = &graph.cuts[i - 1];
        let (groups, targets) = self.crossing_groups_live(cut, true)?;
        let (_, target, pair) = self.device.streams(1 - cut.to);
        pair.cross_scatter(1 - cut.to, &target, &groups, &targets, staged.0, staged.1).map_err(Into::into)
    }

    /// Replays a recorded boundary with the eager protocol on the current arena; returns the
    /// staging base of a captured crossing (whose scatter sits in the destination graph).
    pub(super) fn cross(&mut self, cut: &Crossing) -> Result<Option<u64>> {
        let (groups, targets) = self.crossing_groups_live(cut, false)?;
        if groups.is_empty() {
            return Ok(None);
        }
        self.device.cross(1 - cut.to, &groups, &targets, cut.in_graph)
    }

    /// After a forward that ended on shard 1: copies its implant signal values to shard 0, whose
    /// prelude of the next step gates on them before any crossing. No-op without a split.
    /// Staggered replay: after a member's forward ended on shard 1, its own implant signal
    /// values (not the live sequence's) go to its shard 0 copy through the same staged
    /// crossing protocol. No-op without a plan.
    pub(crate) fn stagger_mirror(&mut self) -> Result<()> {
        let Some(addresses) = self.stagger_signals else {
            return self.finish_on_shard_1();
        };
        let (Some(src), Some(dst)) = (addresses[1], addresses[0]) else {
            return Ok(());
        };
        let (source, target, pair) = self.device.streams(1);
        let groups = [(src, BUS_WORDS, 1, BUS_WORDS)];
        let targets = [(dst, BUS_WORDS, 1, BUS_WORDS)];
        if let Some((base, slot)) = pair.cross_gather(1, &source, &target, &groups)? {
            pair.cross_scatter(1, &target, &groups, &targets, base, slot)?;
        }
        Ok(())
    }

    /// Staggered launch: per shard, the implant signal values of the live sequence, for
    /// the crossings of its replay (`stagger_signals`); `None` without a plan.
    pub(crate) fn stagger_signal_addresses(&self) -> Option<[Option<u64>; 2]> {
        let addresses: [Option<u64>; 2] = [0, 1].map(|shard| {
            self.device
                .shard_ref(shard)
                .and_then(|device| device.signal_bus_address())
        });
        addresses.iter().any(Option::is_some).then_some(addresses)
    }

    /// Selects shard 1 (where a forward ends) and mirrors its implant signal values.
    pub(crate) fn finish_on_shard_1(&mut self) -> Result<()> {
        self.device.set_shard(1);
        self.mirror_signal_bus()
    }

    pub(crate) fn mirror_signal_bus(&mut self) -> Result<()> {
        let super::Shards::Split { shard, first, second } = &mut self.device else {
            return Ok(());
        };
        if *shard != 1 {
            return Ok(());
        }
        let Some(src) = second.device.signal_bus_address() else {
            return Ok(());
        };
        let (source_stream, target_stream) = (second.device.stream.clone(), first.stream.clone());
        let stage = second.pair.stage_groups(&source_stream, &[(src, BUS_WORDS, 1, BUS_WORDS)], false)?[0];
        second.pair.record_then_wait(&source_stream, &target_stream)?;
        let dst = first.signal_bus_address().expect("both shards hold one plan");
        second.pair.copy_rows(&target_stream, dst, stage, BUS_WORDS, 1, BUS_WORDS)
    }
}

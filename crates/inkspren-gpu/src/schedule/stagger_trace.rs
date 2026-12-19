//! `INKSPREN_TRACE_STAGGER` (levels: [`level`]) on the serve worker thread. Level 1: host
//! phases and segment time per shard of every staggered round. Level 3 also records a timing
//! event on the owning shard's stream around each segment, gather, wait and scatter, and
//! prints per-shard timelines plus the attribution of the round for the rounds of
//! `INKSPREN_TRACE_STAGGER_ROUNDS` (default `4-7`). No-op when off; a traced round is slower
//! than production, so read its ratios next to the untraced throughput.

use crate::driver::Stream;
use crate::Result;
use std::collections::BTreeMap;
use std::time::Instant;

/// Idle gaps (µs) below this are not attributed in the timelines.
const GAP_US: f64 = 15.0;

/// One event on a shard's stream, recorded at `host_us` (µs since the round began).
struct Mark {
    shard: usize,
    label: &'static str,
    /// `(member, block)` of the replay step the mark belongs to.
    at: (usize, usize),
    host_us: f64,
    event: crate::driver::Event,
}

/// The trace of the round in progress.
struct Trace {
    started: Instant,
    members: usize,
    /// This round records its timeline (level 3, inside the round window).
    timeline: bool,
    marks: Vec<Mark>,
    /// `(label, µs since the round began)`: end of each host phase.
    hosts: Vec<(&'static str, f64)>,
    /// µs the host blocked in each member's token readback.
    waits: Vec<f64>,
    /// Host µs between the previous round's last collect and this round's start.
    between: Option<f64>,
    /// Milliseconds from the first round's start to this round's start.
    since_first: Option<f64>,
    /// `(member, block)` of the replay step being enqueued.
    at: (usize, usize),
}

/// What a shard's stream did between two of its marks.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Class {
    Segment,
    Gather,
    Scatter,
    /// The source's staging guard: waiting for the destination's last scatter.
    Guard,
    /// Idle because the host had not enqueued the next work yet.
    Host,
    /// Idle behind a wait for the other shard's gather.
    Cross,
    /// After the round's last work until the end of the replay.
    Tail,
}

const CLASSES: usize = 7;

thread_local! {
    static LEVEL: u8 = level();
    static CURRENT: std::cell::RefCell<Option<Trace>> = const { std::cell::RefCell::new(None) };
}

fn parse_range(raw: Option<std::ffi::OsString>) -> (usize, usize) {
    let text = raw.and_then(|value| value.into_string().ok()).unwrap_or_default();
    let mut parts = text.split('-').map(|part| part.trim().parse::<usize>().ok());
    match (parts.next(), parts.next()) {
        (Some(Some(first)), Some(Some(last))) => (first, last),
        (Some(Some(only)), None) => (only, only + 3),
        _ => (4, 7),
    }
}

/// First round of the detailed window (`INKSPREN_TRACE_STAGGER_ROUNDS`).
pub(crate) fn first_traced_round() -> u64 {
    parse_range(std::env::var_os("INKSPREN_TRACE_STAGGER_ROUNDS")).0 as u64
}

/// 0 = off. Read once per process.
pub(crate) fn level() -> u8 {
    std::env::var_os("INKSPREN_TRACE_STAGGER")
        .and_then(|raw| raw.to_str().and_then(|text| text.trim().parse::<u8>().ok()))
        .unwrap_or(1)
        .min(3)
}

/// `round` is inside `INKSPREN_TRACE_STAGGER_ROUNDS`.
pub(crate) fn in_window(round: u64) -> bool {
    let (first, last) = parse_range(std::env::var_os("INKSPREN_TRACE_STAGGER_ROUNDS"));
    (first..=last).contains(&(round as usize))
}

/// Host µs since the round began at the end of its phase `label`.
pub(crate) fn host_us(label: &str) -> Option<f64> {
    CURRENT.with_borrow(|current| current.as_ref().and_then(|trace| trace.hosts.iter().rev().find(|(at, _)| *at == label).map(|(_, us)| *us)))
}

/// `INKSPREN_TRACE_STAGGER` is set.
pub(crate) fn on() -> bool {
    LEVEL.with(|level| *level != 0)
}

/// This round records its timeline (`INKSPREN_TRACE_STAGGER=3`, inside the round window).
pub(crate) fn detail() -> bool {
    CURRENT.with_borrow(|current| current.as_ref().is_some_and(|trace| trace.timeline))
}

thread_local! {
    static LAST_END: std::cell::Cell<Option<Instant>> = const { std::cell::Cell::new(None) };
    static FIRST_START: std::cell::Cell<Option<Instant>> = const { std::cell::Cell::new(None) };
}

/// Arms the trace of `round` with `members` requests that began at `started`.
pub(crate) fn begin(round: u64, members: usize, started: Instant) {
    if !on() {
        return;
    }
    flush();
    let (first, last) = parse_range(std::env::var_os("INKSPREN_TRACE_STAGGER_ROUNDS"));
    // Host time between the previous round's last collect and this round's start.
    let since_first = FIRST_START.with(|first| {
        if first.get().is_none() {
            first.set(Some(started));
        }
        first.get().map(|first| started.duration_since(first).as_secs_f64() * 1e3)
    });
    let between = LAST_END.with(|last| last.replace(Some(started)).map(|end| started.duration_since(end).as_micros() as f64));
    CURRENT.with_borrow_mut(|current| {
        *current = Some(Trace {
            started,
            members,
            timeline: LEVEL.with(|level| *level >= 3) && (first..=last).contains(&(round as usize)),
            marks: Vec::new(),
            hosts: Vec::new(),
            waits: Vec::new(),
            at: (0, 0),
            between,
            since_first,
        })
    });
}

/// Selects the member and block the following marks belong to.
pub(crate) fn at(block: usize, member: usize) {
    if detail() {
        CURRENT.with_borrow_mut(|current| {
            if let Some(trace) = current.as_mut() {
                trace.at = (member, block);
            }
        });
    }
}

/// End of a host phase of the round (`launch`, `replay`, `collect`).
pub(crate) fn host(label: &'static str) {
    if on() {
        CURRENT.with_borrow_mut(|current| {
            if let Some(trace) = current.as_mut() {
                let us = trace.since();
                trace.hosts.push((label, us));
            }
        });
    }
}

/// A blocking wait of `us` (one token readback).
pub(crate) fn wait(us: f64) {
    if on() {
        CURRENT.with_borrow_mut(|current| {
            if let Some(trace) = current.as_mut() {
                trace.waits.push(us);
            }
        });
    }
}

/// Records an event at the tail of `shard`'s stream. `pre` and `seg` (around a segment graph)
/// at every level; `up` (after a member's launch), `stall`, `g0`, `g1` (a gather on the
/// source shard), `w`, `x` (the destination's wait and scatter) and `end` only with the
/// timeline.
pub(crate) fn mark(label: &'static str, shard: usize, stream: &Stream) -> Result<()> {
    if !on() || !matches!(label, "pre" | "seg") && !detail() {
        return Ok(());
    }
    let event = stream.record_event(Some(0))?;
    CURRENT.with_borrow_mut(|current| {
        if let Some(trace) = current.as_mut() {
            trace.marks.push(Mark { shard, label, at: trace.at, host_us: trace.since(), event });
        }
    });
    Ok(())
}

/// Timeline only, once per round window at the start of the first traced replay, with both
/// shard streams idle: probes how this runtime stamps timing events. `a` then a 1 ms host
/// sleep then `b` on shard 0 (`first`) tells an idle marker's stamp from its enqueue; then a
/// cross-device ping-pong `c` (shard 1, `second`) -> `d` (shard 0) -> `e` (shard 1) measures
/// the wake latency. Binds the thread to each shard.
pub(crate) fn probe(first: &Stream, second: &Stream, round: u64) -> Result<()> {
    // Both shard streams are idle at the start of every replay (the previous round's
    // readbacks drained them).
    // The round before the window, so the printed rounds stay clean (it sleeps 1 ms).
    if !on() || LEVEL.with(|level| *level < 3) || round + 1 != parse_range(std::env::var_os("INKSPREN_TRACE_STAGGER_ROUNDS")).0 as u64 {
        return Ok(());
    }
    let a = first.record_event(Some(0))?;
    std::thread::sleep(std::time::Duration::from_millis(1));
    let b = first.record_event(Some(0))?;
    let c = second.record_event(Some(0))?;
    first.wait(&c)?;
    let d = first.record_event(Some(0))?;
    second.wait(&d)?;
    let e = second.record_event(Some(0))?;
    e.synchronize()?;
    WAKE.with(|wake| wake.set((b.elapsed_ms(&d).unwrap_or(0.0) as f64 * 1e3).max(1.0)));
    eprintln!(
        "[stagger-d] event stamp probe (round {round}): shard 0 mark, 1 ms host sleep, mark = {:.0} us; shard 1 mark -> shard 0 waits it, mark = {:.0} us; back to shard 1 = {:.0} us",
        a.elapsed_ms(&b).unwrap_or(0.0) * 1e3,
        b.elapsed_ms(&d).unwrap_or(0.0) * 1e3,
        c.elapsed_ms(&e).unwrap_or(0.0) * 1e3,
    );
    Ok(())
}



/// Timeline only: the end of the replay on both shard streams, shard 0 (`first`) first.
pub(crate) fn end(first: &Stream, second: &Stream) -> Result<()> {
    if !detail() {
        return Ok(());
    }
    let event = first.record_event(Some(0))?;
    push(0, "end", event);
    let event = second.record_event(Some(0))?;
    push(1, "end", event);
    Ok(())
}

fn push(shard: usize, label: &'static str, event: crate::driver::Event) {
    CURRENT.with_borrow_mut(|current| {
        if let Some(trace) = current.as_mut() {
            trace.marks.push(Mark { shard, label, at: trace.at, host_us: trace.since(), event });
        }
    })
}

impl Trace {
    fn since(&self) -> f64 {
        self.started.elapsed().as_secs_f64() * 1e6
    }

    /// Host time (µs since the round began) at which the work before `marks[index]` was
    /// fully enqueued: a segment's launch follows its `pre` mark and is done by its `seg`.
    fn ready(&self, index: usize, order: &[usize]) -> f64 {
        if self.marks[index].label == "pre" {
            let next = order.iter().position(|&other| other == index).and_then(|at| order.get(at + 1)).unwrap_or(&index);
            return self.marks[*next].host_us;
        }
        self.marks[index].host_us
    }
}

thread_local! {
    static PENDING: std::cell::RefCell<Option<(Trace, u64, u64)>> = const { std::cell::RefCell::new(None) };
    static READY: std::cell::RefCell<Option<(Trace, u64, u64)>> = const { std::cell::RefCell::new(None) };
}

/// Ends the round's trace and returns its per-shard busy µs (zero when the report is
/// deferred). Reading the marks' timestamps blocks until they ran, which a round that
/// streams into the next one cannot afford: the report is printed by the next `begin`.
pub(crate) fn report(round: u64, tokens: u64) -> [f64; 2] {
    let Some(mut trace) = CURRENT.with_borrow_mut(std::mem::take) else {
        return [0.0; 2];
    };
    trace.hosts.push(("round", trace.since()));
    LAST_END.with(|last| last.set(Some(trace.started + std::time::Duration::from_micros(trace.since() as u64))));
    PENDING.with_borrow_mut(|pending| *pending = Some((trace, round, tokens)));
    [0.0; 2]
}

/// Prints the report of the round whose trace ended last.
fn flush() {
    // One round later still: the round right after the traced one must not wait either.
    if let Some((trace, round, tokens)) = READY.with_borrow_mut(std::mem::take) {
        emit(round, tokens, trace);
    }
    if let Some(done) = PENDING.with_borrow_mut(std::mem::take) {
        READY.with_borrow_mut(|ready| *ready = Some(done));
    }
}

fn emit(round: u64, tokens: u64, trace: Trace) -> [f64; 2] {
    let phases = |labels: &[&str]| -> String {
        trace.hosts.iter().filter(|(label, _)| labels.contains(label)).map(|(_, us)| format!("{us:.0}")).collect::<Vec<_>>().join("/")
    };
    let waits = trace.waits.iter().map(|us| format!("{us:.0}")).collect::<Vec<_>>().join("/");
    let orders = [order(&trace, 0), order(&trace, 1)];
    let (times, _) = host_times(&trace, &orders);
    // From the first segment start to the last work of each shard, on the host clock when
    // the timeline armed the round, else from that shard's own first mark.
    let span = |shard: usize| {
        let first = orders[shard].first().map_or(0.0, |&first| times[first]);
        let last = orders[shard].iter().copied().filter(|&index| trace.marks[index].label != "end").next_back().map_or(first, |last| times[last]);
        last - first
    };
    let mut busy = [0.0; 2];
    for shard in 0..2 {
        for pair in orders[shard].windows(2) {
            let label = trace.marks[pair[1]].label;
            if label == "seg" || (trace.timeline && matches!(label, "g1" | "x")) {
                busy[shard] += times[pair[1]] - times[pair[0]];
            }
        }
    }
    eprintln!(
        "[stagger] round={round} members={} tokens={tokens} host_us: launch={} replay={} collect={} readback_wait={} round={} between_rounds_us={} since_first_ms={:.1} | gpu_span_us=({:.0}, {:.0}) busy_us=({:.0}, {:.0}) ({})",
        trace.members,
        phases(&["launch"]),
        phases(&["replay"]),
        phases(&["collect"]),
        waits,
        phases(&["round"]),
        trace.between.map_or_else(|| "?".to_owned(), |us| format!("{us:.0}")),
        trace.since_first.unwrap_or(0.0),
        span(0),
        span(1),
        busy[0],
        busy[1],
        if trace.timeline { "segments + gathers + scatters" } else { "segments" },
    );
    if trace.timeline {
        timeline(&trace);
    }
    busy
}

// Cross-device wake (µs): a stream waiting on the other shard's event resumes this long
// after it was recorded; measured by `probe`.
thread_local! {
    static WAKE: std::cell::Cell<f64> = const { std::cell::Cell::new(9.0) };
}

/// Each mark's GPU timestamp on the host clock (µs since the round began). Shard 0 was idle
/// when its first segment was enqueued, so that graph starts at its `seg` mark's host time.
/// Shard 1 is anchored twice: by causality (its first wait resolves one wake after shard
/// 0's first gather; the early bound) and by its last mark preceding the first readback,
/// whose polling wait returned at `readback` (the late bound). Both are returned with the
/// times so the crossing latencies can be read against either.
fn host_times(trace: &Trace, orders: &[Vec<usize>; 2]) -> (Vec<f64>, f64) {
    let mut times = vec![0.0; trace.marks.len()];
    let mut firsts = [0.0; 2];
    for shard in 0..2 {
        let Some(&first) = orders[shard].first() else { continue };
        let _ = trace.marks[first].event.context().bind_to_thread();
        for &index in &orders[shard] {
            times[index] = trace.marks[first].event.elapsed_ms(&trace.marks[index].event).map_or(0.0, |ms| ms as f64 * 1e3);
        }
        firsts[shard] = times[first];
    }
    let anchor = |shard: usize, label: &str| orders[shard].iter().copied().find(|&index| trace.marks[index].label == label);
    let mut shift = [0.0; 2];
    if let (Some(pre), Some(seg)) = (anchor(0, "pre"), anchor(0, "seg")) {
        shift[0] = trace.marks[seg].host_us - times[pre];
    }
    // Causal anchor: the early bound on where shard 1's clock sits.
    let mut causal = 0.0;
    if let (Some(gather), Some(wait)) = (anchor(0, "g1"), anchor(1, "w")) {
        causal = times[gather] + shift[0] + WAKE.with(std::cell::Cell::get) - times[wait];
    }
    // Tail anchor: the late bound (the readback copy and the poll's return add to it).
    let tail = match (trace.hosts.iter().find(|(label, _)| *label == "readback"), orders[1].iter().copied().filter(|&index| trace.marks[index].label != "end").next_back()) {
        (Some((_, returned)), Some(last)) => returned - times[last],
        _ => causal,
    };
    shift[1] = tail;
    for shard in 0..2 {
        for &index in &orders[shard] {
            times[index] += shift[shard] - firsts[shard];
        }
    }
    (times, tail - causal)
}

/// Indices of `shard`'s marks in stream order.
fn order(trace: &Trace, shard: usize) -> Vec<usize> {
    trace.marks.iter().enumerate().filter(|(_, mark)| mark.shard == shard).map(|(index, _)| index).collect()
}

/// The idle gap before an entry of a timeline, when it is worth a mention (`h`: the host had
/// not enqueued the next work yet; `x`: waiting for the other shard).
fn idle_prefix(gap: f64, host: bool) -> String {
    if gap > GAP_US {
        format!(" ^{gap:.0}{}", if host { "h" } else { "x" })
    } else {
        String::new()
    }
}

/// Level 3: per-shard attribution, the GPU-only critical path and one line per shard and
/// block in aligned time order (`m<k>@`: member k's wait resolved at that time; `seg`, `g`,
/// `x`: its segment graph, gather and scatter durations; `stall`: the staging guard).
fn timeline(trace: &Trace) {
    let orders = [order(trace, 0), order(trace, 1)];
    let (times, anchors) = host_times(trace, &orders);
    let clock = |index: usize| times[index];
    // End of every gather, per shard and block, for the crossing latencies.
    let mut gathers: BTreeMap<(usize, usize, usize), f64> = BTreeMap::new();
    for shard in 0..2 {
        for pair in orders[shard].windows(2) {
            if trace.marks[pair[1]].label == "g1" {
                gathers.insert((shard, trace.marks[pair[0]].at.1, trace.marks[pair[0]].at.0), clock(pair[1]));
            }
        }
    }
    let mut sums = [[0.0f64; CLASSES]; 2];
    let mut lines: BTreeMap<(usize, usize), String> = BTreeMap::new();
    let mut firsts: BTreeMap<(usize, usize), f64> = BTreeMap::new();
    let mut crossings: Vec<f64> = Vec::new();
    let mut uploads = [0.0f64; 2];
    for shard in 0..2 {
        let order = order(trace, shard);
        for pair in order.windows(2) {
            let (a, b) = (pair[0], pair[1]);
            let next = &trace.marks[b];
            let (ta, tb) = (clock(a), clock(b));
            let starved = (trace.ready(b, &order) - clock(a)).clamp(0.0, tb - ta);
            let gap = tb - ta;
            if std::env::var_os("INKSPREN_TRACE_STAGGER_MARKS").is_some() {
                eprintln!("[stagger-m] s{shard} {}@{:?} end={:.0} gap={gap:.0} ready={:.0}", next.label, next.at, tb, trace.ready(b, &order));
            }
            let text = match next.label {
                "up" => {
                    uploads[shard] += gap;
                    String::new()
                }
                "seg" => {
                    sums[shard][Class::Segment as usize] += gap;
                    format!(" seg{gap:.0}")
                }
                "stall" => {
                    sums[shard][Class::Guard as usize] += gap;
                    format!(" stall{gap:.0}")
                }
                "g1" => {
                    sums[shard][Class::Gather as usize] += gap;
                    format!(" g{gap:.0}")
                }
                "x" => {
                    sums[shard][Class::Scatter as usize] += gap;
                    format!(" x{gap:.0}")
                }
                "w" => {
                    firsts.entry((shard, next.at.1)).or_insert(tb);
                    // Cross-device wake: this shard was idle (its last work ended at `ta`,
                    // before the other shard's gather) and its wait resolved at `tb`.
                    if let Some(&gather) = gathers.get(&(1 - shard, next.at.1.saturating_sub(1), next.at.0)) {
                        if gather > ta + GAP_US {
                            crossings.push(tb - gather);
                        }
                    }
                    let host = starved > GAP_US;
                    sums[shard][if host { Class::Host } else { Class::Cross } as usize] += gap;
                    format!("{} m{}@{:.0}", idle_prefix(gap, host), next.at.0, tb)
                }
                "pre" => {
                    firsts.entry((shard, next.at.1)).or_insert(tb);
                    sums[shard][Class::Host as usize] += gap;
                    idle_prefix(gap, true)
                }
                "end" => {
                    sums[shard][Class::Tail as usize] += gap;
                    format!(" | tail{gap:.0}")
                }
                _ => String::new(),
            };
            lines.entry((shard, next.at.1)).or_default().push_str(&text);
        }
    }
    let busy = |shard: usize| sums[shard][Class::Segment as usize] + sums[shard][Class::Gather as usize] + sums[shard][Class::Scatter as usize];
    let wake = crossings.iter().cloned().reduce(f64::min);
    // The token copies: each one's enqueue on the host clock and its stamp on shard 1's
    // clock, relative to the first copy's stamp.
    let mut copies = Vec::new();
    // The last output-head graph's end on shard 1's clock anchors them: a copy stamped
    // before it ran behind its own head; one after it waited for every head.
    let last_head = orders[1].iter().copied().filter(|&index| trace.marks[index].label == "seg").next_back().map(|last| clock(last));
    let first = orders[1].iter().copied().find(|&index| trace.marks[index].label == "tk").map(|first| clock(first)).unwrap_or(0.0);
    for &index in orders[1].iter().filter(|&&index| trace.marks[index].label == "tk") {
        copies.push(format!(
            "m{} enq={:.0} after_own_head={:.0} after_last_head={:.0} first=+{:.0}",
            trace.marks[index].at.0,
            trace.marks[index].host_us,
            (0..index).rev().find(|&other| trace.marks[other].shard == 1 && trace.marks[other].label == "seg").map_or(f64::NAN, |own| clock(index) - clock(own)),
            last_head.map_or(f64::NAN, |last| clock(index) - last),
            clock(index) - first
        ));
    }
    if !copies.is_empty() {
        eprintln!("[stagger-d] token copies (shard 1 clock, us): {}", copies.join(" | "));
    }
    for shard in 0..2 {
        let [segment, gather, scatter, guard, host, cross, tail] = sums[shard];
        eprintln!(
            "[stagger-d] s{shard}: segment={segment:.0} gather={gather:.0} scatter={scatter:.0} guard_stall={guard:.0} idle_host={host:.0} idle_cross={cross:.0} tail={tail:.0} upload={:.0} us",
            uploads[shard]
        );
    }
    // GPU-only critical path: every segment, gather and scatter back to back with the
    // shortest observed crossing latency (last gather end -> waiting shard's wait resolved).
    let critical = busy(0) + busy(1) + crossings.len() as f64 * wake.unwrap_or(0.0);
    let wakes = || {
        let mut sorted = crossings.clone();
        sorted.sort_by(f64::total_cmp);
        format!("min={:.0} med={:.0} max={:.0}", sorted.first().copied().unwrap_or(0.0), sorted[sorted.len() / 2], sorted.last().copied().unwrap_or(0.0))
    };
    eprintln!(
        "[stagger-d] critical path: busy=({:.0}, {:.0}) us + {} crossings x min latency = {critical:.0} us; cross-device wake (idle shard's wait on the other shard's gather, µs): {}; shard 1 clock: tail anchor - causal anchor = {anchors:.0} us",
        busy(0),
        busy(1),
        crossings.len(),
        wakes(),
    );
    let mut sorted: Vec<(f64, usize, usize, String)> = lines.into_iter().map(|((shard, block), text)| (firsts.get(&(shard, block)).copied().unwrap_or(0.0), shard, block, text)).collect();
    sorted.sort_by(|a, b| a.0.total_cmp(&b.0));
    for (first, shard, block, text) in sorted {
        eprintln!("[stagger-d] s{shard} blk{block} @{first:.0}:{text}");
    }
}

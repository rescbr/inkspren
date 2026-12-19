#[cfg(feature = "cartridge")]
use super::cartridge_store;
use super::{
    check_budget, prefix, quantum, tool_codec, tool_prefix, vision, Failure, Opts, Protocol,
    Result, Sampler, Tokenizer,
};
use crate::serve::concurrent_state::{ActiveBudget, Capacity, Live};
use crate::Engine;
use inkspren_serve::prefix::PrefixAccess;
use inkspren_serve::{Completion, Job, Output, OutputReady, QueueLimits, Worker};
use std::{
    collections::VecDeque,
    time::{Duration, Instant},
};
use tokio::sync::mpsc::error::TryRecvError;

struct Waiting {
    output: Output,
    completion: Completion,
    queued_at: Instant,
    access: PrefixAccess,
    decoder: tool_codec::Decoder<'static>,
    tokens: Vec<u32>,
    images: Vec<crate::ImageRows>,
    bounds: prefix::Boundaries,
    max_tokens: usize,
    sampling: inkspren_serve::Sampling,
    charge: usize,
    pack: Option<tool_prefix::Plan>,
    tool_lookup: bool,
}

impl Waiting {
    fn image_bytes(&self) -> usize {
        self.images.iter().map(crate::ImageRows::bytes).sum()
    }

    fn start(
        job: Job,
        engine: &Engine,
        opts: &Opts,
        tk: &Tokenizer,
        protocol: &Protocol,
        effort: &str,
        files: &tool_prefix::ApprovedFiles,
        vision: &mut vision::Vision,
    ) -> Option<Self> {
        let queued_at = Instant::now();
        let (request, output, completion) = job.start_parts();
        if output.cancelled() {
            completion.finish(output, Err(Failure::Cancelled));
            return None;
        }
        let mut prepare = || {
            let prompt = vision.prompt(protocol, tk, &request, effort)?;
            check_budget(
                prompt.tokens.len(),
                request.max_tokens,
                opts.n_set.then_some(opts.n),
                engine.position_limit(),
            )?;
            Ok(prompt)
        };
        let vision::Prompt { tokens, bounds, images } = match prepare() {
            Ok(tokens) => tokens,
            Err(error) => {
                completion.finish(output, Err(error));
                return None;
            }
        };
        let charge = engine.sequence_charge(
            engine.live_extent(tokens.len(), request.max_tokens),
            engine.draft_charge(),
        ) + images
            .iter()
            .map(crate::ImageRows::bytes)
            .sum::<usize>();
        // Idle tool packing rebuilds from token IDs alone. Image rows use the
        // regular checkpoint path, which binds their actual payload identity.
        let tool_lookup = images.is_empty() && !files.is_empty() && request.prefix_access != PrefixAccess::Cold;
        let cache_boundary = bounds.marks.last().map_or(tokens.len(), |mark| mark.tokens);
        let pack = tool_lookup.then(|| files.schedule(
            &request, &bounds.tool_bodies, &tokens, cache_boundary, engine.prefill_width,
        )).flatten();
        Some(Self {
            output,
            completion,
            queued_at,
            access: request.prefix_access,
            decoder: tool_codec::Decoder::owned(request.tools, opts.concurrency.strict_tool_json),
            tokens,
            images,
            bounds,
            max_tokens: request.max_tokens,
            sampling: request.sampling,
            charge,
            pack,
            tool_lookup,
        })
    }

    fn admit(mut self, engine: &Engine, opts: &Opts, cache: &mut prefix::Cache) -> Option<Active> {
        if !self.output.start(self.tokens.len()) {
            self.completion.finish(self.output, Err(Failure::Cancelled));
            return None;
        }
        let state = match engine.new_live_sized(self.tokens.len(), self.max_tokens) {
            Ok(state) => state,
            Err(error) => {
                self.completion
                    .finish(self.output, Err(quantum::internal(error)));
                return None;
            }
        };
        let access = std::mem::take(&mut self.access);
        let claim = prefix::claim(cache, access, &self.tokens, &self.bounds, engine, self.tool_lookup);
        let sampler = Sampler::new(
            self.sampling.temp,
            self.sampling.top_k,
            self.sampling.top_p,
            engine.model.softcap,
            super::request_seed(opts, self.completion.request_id()),
        );
        Some(Active {
            waiting: self,
            claim,
            sampler,
            live: state,
            phase: Phase::Setup,
            blocked: false,
            token_digest: 0xcbf29ce484222325,
            solo_prefill_planned: false,
            solo_decode_started: false,
            width: 0,
            drafted: None,
            used_tool_cut: false,
            progress_at: Instant::now(),
            progress_gen: 0,
            progress_pos: 0,
            log_section: 0,
            #[cfg(feature = "cartridge")]
            splices: VecDeque::new(),
        })
    }
}

#[derive(Clone, Copy)]
enum Phase {
    Setup,
    Prefill { capture: Option<prefix::Capture> },
    Capture(prefix::Capture),
    Decode,
}

impl Phase {
    fn label(self) -> &'static str {
        match self {
            Self::Setup => "setup",
            Self::Prefill { .. } => "prefill",
            Self::Capture(_) => "capture",
            Self::Decode => "decode",
        }
    }
}

struct Active {
    waiting: Waiting,
    claim: Option<prefix::RequestClaim>,
    sampler: Sampler,
    live: Live,
    phase: Phase,
    blocked: bool,
    token_digest: u64,
    solo_prefill_planned: bool,
    solo_decode_started: bool,
    width: usize,
    drafted: Option<(&'static str, u64, u64)>,
    used_tool_cut: bool,
    progress_at: Instant,
    progress_gen: usize,
    progress_pos: usize,
    log_section: u8,
    #[cfg(feature = "cartridge")]
    splices: VecDeque<cartridge_store::Splice>,
}

impl Active {
    fn request(&self) -> &str {
        self.waiting.completion.request_id()
    }

    fn step(
        &mut self,
        engine: &mut Engine,
        cache: &mut prefix::Cache,
        tk: &Tokenizer,
        protocol: &Protocol,
        active: usize,
        solo: bool,
        log_tokens: bool,
        #[cfg(feature = "cartridge")] cartridges: &cartridge_store::CartridgeStore,
    ) -> std::result::Result<bool, Failure> {
        let tool_request = self.waiting.pack.is_some();
        let Waiting {
            tokens,
            images,
            bounds,
            output,
            max_tokens,
            decoder,
            completion,
            ..
        } = &mut self.waiting;
        let cancel = || output.cancelled();
        match self.phase {
            Phase::Setup => {
                let plan = engine
                    .with_live(&mut self.live, tk.eos, |session| {
                        #[cfg(all(feature = "rocm", feature = "iq3"))]
                        if !images.is_empty() {
                            session.engine.bypass_drafting("image input", false)?;
                        }
                        prefix::prepare_claim(
                            session,
                            cache,
                            self.claim.as_mut(),
                            tokens,
                            bounds,
                            completion.request_id(),
                            tool_request,
                            &cancel,
                        )
                    })
                    .map_err(quantum::internal)?
                    .ok_or(Failure::Cancelled)?;
                self.used_tool_cut = plan.tool_reused != 0;
                if let Some(claim) = &self.claim {
                    eprintln!("[concurrency] event=cache-read request={} active={active} revision={} claim_revision={} reused={} restored_bytes={} tool_reused={}",
                        completion.request_id(), claim.source_revision().unwrap_or(0), claim.revision(), plan.reused, plan.restored_bytes, plan.tool_reused);
                }
                #[cfg(feature = "cartridge")]
                if images.is_empty() && !cartridges.is_empty() && self.live.pos < tokens.len() {
                    let splice_end = tokens.len().saturating_sub(1);
                    self.splices = cartridges
                        .plan_splices(tokens, self.live.pos, splice_end)
                        .into();
                }
                self.phase = Phase::Prefill {
                    capture: plan.capture,
                };
            }
            Phase::Prefill { capture } => {
                let capture_at = capture.map(|plan| plan.at);
                #[cfg(feature = "cartridge")]
                {
                    while self
                        .splices
                        .front()
                        .is_some_and(|s| s.dst.start < self.live.pos)
                    {
                        self.splices.pop_front();
                    }
                    if self
                        .splices
                        .front()
                        .is_some_and(|s| s.dst.start == self.live.pos)
                    {
                        let mut splice = self.splices.pop_front().unwrap();
                        if let Some(cap_pos) = capture_at {
                            if cap_pos > splice.dst.start && cap_pos < splice.dst.end {
                                let delta = cap_pos - splice.dst.start;
                                let rem = cartridge_store::Splice {
                                    dst: cap_pos..splice.dst.end,
                                    cart_idx: splice.cart_idx,
                                    src: (splice.src.start + delta)..splice.src.end,
                                    is_eof: splice.is_eof,
                                };
                                splice.dst.end = cap_pos;
                                splice.src.end = splice.src.start + delta;
                                splice.is_eof = false;
                                self.splices.push_front(rem);
                            }
                        }
                        let entry = cartridges.entry(splice.cart_idx);
                        let started = Instant::now();
                        let spliced = engine
                            .with_live(&mut self.live, tk.eos, |session| {
                                session.engine.splice_cartridge_range(
                                    &entry.cart,
                                    &tokens[splice.dst.clone()],
                                    splice.src.clone(),
                                    splice.dst.start,
                                    splice.is_eof,
                                )
                            })
                            .map_err(quantum::internal)?;
                        if let Some(mode) = spliced {
                            let elapsed = started.elapsed();
                            self.live.pos = splice.dst.end;
                            self.live.stats.prompt_time += elapsed;
                            self.width = splice.dst.len();
                            self.solo_prefill_planned = false;
                            eprintln!(
                                "[cartridge-serve] event=splice request={} cart={} src={}..{} dst={}..{} rows={} eof={} mode={} elapsed_ms={:.3}",
                                completion.request_id(),
                                entry.name,
                                splice.src.start,
                                splice.src.end,
                                splice.dst.start,
                                splice.dst.end,
                                splice.dst.len(),
                                usize::from(splice.is_eof),
                                mode,
                                elapsed.as_secs_f64() * 1000.0
                            );
                            if let Some(plan) = capture.filter(|plan| plan.at == self.live.pos) {
                                self.phase = Phase::Capture(plan);
                            }
                            return Ok(false);
                        } else {
                            self.splices.clear();
                        }
                    }
                }
                #[cfg(feature = "cartridge")]
                let stop_at = match (
                    capture_at,
                    self.splices.front().map(|s| s.dst.start),
                ) {
                    (Some(c), Some(s)) => Some(c.min(s)),
                    (a, b) => a.or(b),
                };
                #[cfg(not(feature = "cartridge"))]
                let stop_at = capture_at;
                let plan_wide =
                    solo && !self.solo_prefill_planned && (!tool_request || self.used_tool_cut);
                self.solo_prefill_planned = solo;
                let had_wide = engine.device.has_wide_prefill();
                let prev_pos = self.live.pos;
                self.width = engine.with_live(&mut self.live, tk.eos, |session| {
                    quantum::prefill(
                        session,
                        tokens,
                        images,
                        stop_at,
                        plan_wide,
                        &mut self.sampler,
                        cancel,
                    )
                })?;
                if engine.uses_wht_pager()
                    && !engine.device.has_wide_prefill()
                    && ((had_wide || self.width > engine.prefill_width)
                        || (self.live.pos / 4_096 != prev_pos / 4_096))
                {
                    self.solo_prefill_planned = false;
                }
                if let Some(plan) = capture.filter(|plan| plan.at == self.live.pos) {
                    self.phase = Phase::Capture(plan);
                    self.solo_prefill_planned = false;
                } else if self.live.pos == tokens.len() {
                    images.clear();
                    self.phase = Phase::Decode;
                }
            }
            Phase::Capture(capture) => {
                engine
                    .with_live(&mut self.live, tk.eos, |session| {
                        prefix::capture_claim(
                            session,
                            cache,
                            self.claim.as_mut().unwrap(),
                            tokens,
                            &bounds.images,
                            capture,
                            completion.request_id(),
                            &cancel,
                        )
                    })
                    .map_err(quantum::internal)?;
                if cancel() {
                    return Err(Failure::Cancelled);
                }
                self.phase = if self.live.pos == tokens.len() {
                    images.clear();
                    Phase::Decode
                } else {
                    Phase::Prefill { capture: None }
                };
            }
            Phase::Decode => {
                let begin_solo = solo && !self.solo_decode_started;
                self.solo_decode_started = solo;
                self.width = 1;
                let mut sink = Sink {
                    token_digest: &mut self.token_digest,
                    log_section: &mut self.log_section,
                    req_id: completion.request_id(),
                    output,
                    decoder,
                    protocol,
                    tk,
                    log_tokens,
                    trace_buf: Vec::new(),
                };
                let outcome = engine.with_live(&mut self.live, tk.eos, |session| {
                    quantum::decode(
                        session,
                        *max_tokens,
                        begin_solo,
                        &mut self.sampler,
                        |token| sink.token(token),
                    )
                });
                sink.flush_log();
                return outcome;
            }
        }
        Ok(false)
    }

    fn finish(
        self,
        protocol: &Protocol,
        cache: &mut prefix::Cache,
        now: Duration,
        active: usize,
        charged: usize,
        result: std::result::Result<(), Failure>,
    ) -> Option<tool_prefix::Plan> {
        let Self {
            waiting,
            claim,
            live,
            token_digest,
            ..
        } = self;
        let Waiting {
            mut output,
            completion,
            decoder,
            pack,
            bounds,
            ..
        } = waiting;
        let result = result.and_then(|()| {
            if output.cancelled() {
                return Err(Failure::Cancelled);
            }
            let reply = protocol.reply(
                decoder,
                live.stats,
                live.pending,
                |kind, text| match kind {
                    tool_codec::EmitKind::Text => output.delta(text),
                    tool_codec::EmitKind::Thinking => output.thinking_delta(text),
                },
            )?;
            if output.cancelled() {
                return Err(Failure::Cancelled);
            }
            Ok(reply)
        });
        if let Some(claim) = claim {
            let revision = claim.revision();
            let published = result.is_ok() && prefix::complete_claim(claim, cache, now);
            let event = if published { "cache-put" } else { "cache-skip" };
            eprintln!(
                "[concurrency] event={event} request={} active={active} revision={revision}",
                completion.request_id()
            );
        }
        let outcome = match &result {
            Ok(_) => "complete",
            Err(Failure::Cancelled) => "cancelled",
            Err(_) => "error",
        };
        let pos = live.pos;
        let stats = live.stats;
        let (drafter, windows, kept) = self.drafted.unwrap_or(("off", 0, 0));
        let whole_b1 = live.whole_b1_replays();
        drop(live);
        eprintln!("[concurrency] event=retire request={} active={active} outcome={outcome} pos={pos} total_charge_bytes={charged} token_digest={token_digest:016x} drafter={drafter} W4_windows={windows} W4_kept={kept} whole_B1={whole_b1} gen_tokens={} prefill_us={} decode_us={} request_us={}", completion.request_id(), stats.gen_tokens, stats.prompt_time.as_micros(), stats.gen_time.as_micros(), waiting.queued_at.elapsed().as_micros());
        let done = result.is_ok();
        completion.finish(output, result);
        if done {
            pack.map(|mut plan| {
                plan.ttl = bounds.marks.last().map(|mark| mark.ttl);
                plan
            })
        } else {
            None
        }
    }
}

/// Decode-phase token sink of one request: FNV digest, cancel check, the live token log
/// and SSE emission; `Err` ends the turn.
struct Sink<'a> {
    token_digest: &'a mut u64,
    log_section: &'a mut u8,
    req_id: &'a str,
    output: &'a mut Output,
    decoder: &'a mut tool_codec::Decoder<'static>,
    protocol: &'a Protocol,
    tk: &'a Tokenizer,
    log_tokens: bool,
    trace_buf: Vec<u8>,
}

impl Sink<'_> {
    fn token(&mut self, token: u32) -> std::result::Result<(), Failure> {
        *self.token_digest = (*self.token_digest ^ u64::from(token)).wrapping_mul(0x100000001b3);
        if self.output.cancelled() {
            return Err(Failure::Cancelled);
        }
        if self.log_tokens {
            use std::io::Write as _;
            let section = &mut *self.log_section;
            if token == self.protocol.thinking {
                *section = 1;
                let _ = write!(self.trace_buf, "\n[serve req={} thinking] ", self.req_id);
            } else if token == self.protocol.text {
                *section = 2;
                let _ = write!(self.trace_buf, "\n[serve req={} output] ", self.req_id);
            } else if token == self.protocol.invoke || token == self.protocol.xml {
                *section = 3;
                let _ = write!(self.trace_buf, "\n[serve req={} tool] ", self.req_id);
            } else if token == self.tk.eos || token == self.protocol.end_message {
                if *section != 0 {
                    self.trace_buf.push(b'\n');
                    *section = 0;
                }
            } else if !self.tk.is_special(token) {
                self.trace_buf.extend_from_slice(self.tk.decode_bytes(token));
            }
        }
        if token == self.tk.eos {
            return Ok(());
        }
        self.decoder
            .push(
                self.protocol,
                token,
                self.tk.is_special(token),
                || self.tk.decode_bytes(token),
                |kind, text| match kind {
                    tool_codec::EmitKind::Text => self.output.delta(text),
                    tool_codec::EmitKind::Thinking => self.output.thinking_delta(text),
                },
            )?
            .then_some(())
            .ok_or(Failure::Cancelled)
    }

    /// Writes the live token log collected so far to stderr.
    fn flush_log(&mut self) {
        if !self.trace_buf.is_empty() {
            use std::io::Write as _;
            let mut err = std::io::stderr().lock();
            let _ = err.write_all(&self.trace_buf);
            let _ = err.flush();
            self.trace_buf.clear();
        }
    }
}

/// One request of a staggered decode round: the member popped from the queue and what its
/// launch left to do.
struct Staggered {
    request: Active,
    launch: Option<std::result::Result<crate::StaggerLaunch, Failure>>,
    /// Index of the member's graph in the round's replay list, after its launch.
    replayed: Option<usize>,
    /// The member's next step, launched with its first blocks queued (`stagger_round`).
    next: Option<Box<crate::StaggerMember>>,
}

struct Scheduler<'a> {
    engine: &'a mut Engine,
    opts: &'a Opts,
    tk: &'a Tokenizer,
    protocol: &'a Protocol,
    effort: &'a str,
    cache: prefix::Cache,
    budget: ActiveBudget,
    device_cap: Option<usize>,
    origin: Instant,
    requests: VecDeque<Active>,
    waiting: Option<Waiting>,
    approved: tool_prefix::ApprovedFiles,
    #[cfg(feature = "cartridge")]
    cartridges: cartridge_store::CartridgeStore,
    packs: VecDeque<tool_prefix::Plan>,
    packing: Option<tool_prefix::Pack>,
    /// Per-quantum telemetry is opt-in (`--serve-trace` / `INKSPREN__SERVE_TRACE`): it costs a formatted
    /// line on the critical path of every decode step.
    trace: bool,
    /// Periodic live console telemetry during long prefill/decode (`--serve-progress-secs` / `INKSPREN__SERVE_PROGRESS_SECS`, default 5s, 0 disables).
    progress_interval: Option<Duration>,
    /// Stream decoded thinking + output tokens live to stderr (`--serve-log-tokens` / `INKSPREN__SERVE_LOG_TOKENS`).
    log_tokens: bool,
    /// Decode steps interleaved on the two shard streams (`Engine::staggered_decode`; 0 off).
    stagger: usize,
    /// `INKSPREN_TRACE_STAGGER=1`: rounds, tokens and per-shard busy ms so far.
    stagger_stats: (u64, u64, [f64; 2]),
    /// Requests whose next step is partly queued on the shard streams, with that step:
    /// the continuation of a round that streamed into the next one.
    inflight: Vec<(String, Box<crate::StaggerMember>)>,
    vision: vision::Vision,
}

impl Scheduler<'_> {
    /// Drains both shards, then finishes a request that left the queue (`terminal` is its
    /// last quantum's result) and queues its tool-prefix plan.
    fn retire(&mut self, request: Active, terminal: std::result::Result<(), Failure>) -> Result<()> {
        // No live owner can retire while queued kernels still name its allocations.
        if self.engine.device.has_wide_prefill() {
            self.engine.finish_wide_prefill(false)?;
        }
        // Both shards must be idle before the owner's buffers (on either) go away.
        self.engine.sync_all()?;
        if request.solo_decode_started {
            self.engine
                .device
                .finish_hot_turn(terminal.is_ok() && request.live.pending == Some(self.tk.eos));
        }
        if matches!(&terminal, Err(Failure::Internal(_))) {
            // Native expert failure status belongs to the one shared scratch owner.
            self.engine.reset()?;
        }
        self.budget.release(request.waiting.charge);
        let pack = request.finish(
            self.protocol,
            &mut self.cache,
            self.origin.elapsed(),
            self.budget.active,
            self.budget.bytes,
            terminal,
        );
        if let Some(plan) = pack {
            let patch_key = self.engine.device.patch_cache_key();
            if self.packs.len() < 2
                && !self.packs.iter().any(|other| other.tokens == plan.tokens)
                && !prefix::has_tool_cut(&self.cache, &plan.tokens, plan.start, patch_key)
            {
                eprintln!("[tool-prefix] event=queued kind=exact rows={}", plan.tokens.len());
                self.packs.push_back(plan);
            }
        }
        Ok(())
    }

    /// One staggered round when the front requests are decoding and may interleave: up to
    /// `stagger` of them launch one scalar token, the forwards run segment by segment on
    /// both shard streams, then each reads its token back. `false` when nothing qualified
    /// and the caller runs the front request's ordinary quantum instead.
    fn stagger_round(&mut self) -> std::result::Result<bool, Failure> {
        let stagger = self.stagger;
        if stagger < 2 {
            return Ok(false);
        }
        // Steps left partly queued by the previous round go first, whatever else waits: no
        // other work may run between their first blocks and the rest.
        let continuing = self.inflight.len();
        if continuing == 0 && self.requests.len() < 2 {
            return Ok(false);
        }
        let now = Instant::now();
        let mut members: Vec<Staggered> = Vec::new();
        if continuing > 0 {
            for _ in 0..continuing {
                let (id, step) = self.inflight.remove(0);
                let position = self
                    .requests
                    .iter()
                    .position(|request| request.waiting.completion.request_id() == id);
                if let Some(position) = position {
                    members.push(Staggered {
                        request: self.requests.remove(position).expect("position was just found"),
                        launch: Some(Ok(crate::StaggerLaunch::Graph(step))),
                        replayed: None,
                        next: None,
                    });
                }
            }
            if members.is_empty() {
                return Ok(false);
            }
        } else {
            // Consecutive decoding, unblocked, eligible requests from the front of the queue.
            let (engine, requests) = (&self.engine, &mut self.requests);
            let mut count = 0;
            for request in requests.iter_mut().take(stagger) {
                let eligible = matches!(request.phase, Phase::Decode)
                    && matches!(request.waiting.output.ready(now), OutputReady::Ready)
                    && engine.stagger_eligible(request.sampler.greedy());
                if !eligible {
                    break;
                }
                count += 1;
            }
            if count < 2 {
                return Ok(false);
            }
            for _ in 0..count {
                members.push(Staggered {
                    request: self.requests.pop_front().unwrap(),
                    launch: Some(Ok(crate::StaggerLaunch::Stopped)),
                    replayed: None,
                    next: None,
                });
            }
        }
        let started = Instant::now();
        crate::schedule::stagger_trace::begin(self.stagger_stats.0 + 1, members.len(), started);
        crate::schedule::stagger_readback::begin(started);
        let round = self.stagger_stats.0 + 1;
        let trace = self.engine.trace_stagger();
        self.engine.set_serve_graphs(self.budget.active == 1).map_err(quantum::internal)?;
        // A prefill resets the crossing staging slots to one: back to one per step in flight.
        self.engine.arm_staggered_decode(stagger).map_err(quantum::internal)?;
        // Every member grows and enqueues first, alone with the engine: no graph of a step
        // in flight is retired under another's growth.
        let queued: usize = self.requests.iter().map(|other| other.live.bytes().0).sum();
        let live: usize = members.iter().map(|member| member.request.live.bytes().0).sum();
        for member in &mut members {
            if matches!(member.launch, Some(Ok(crate::StaggerLaunch::Graph(_)))) {
                continue;
            }
            let request = &mut member.request;
            let fixed = request.live.draft_bytes() + request.waiting.image_bytes();
            if let Err(error) = self.grow_charge(request) {
                member.launch = Some(Err(error));
                continue;
            }
            self.engine.set_live_capacity(
                self.device_cap.map(|cap| (cap, queued + live - request.live.bytes().0 + request.live.draft_bytes())),
                self.budget.limit_with_others(request.waiting.charge).map(|limit| (limit, fixed)),
            );
            let Waiting { output, decoder, completion, max_tokens, .. } = &mut request.waiting;
            let mut sink = Sink {
                token_digest: &mut request.token_digest,
                log_section: &mut request.log_section,
                req_id: completion.request_id(),
                output,
                decoder,
                protocol: self.protocol,
                tk: self.tk,
                log_tokens: self.log_tokens,
                trace_buf: Vec::new(),
            };
            let phase = Instant::now();
            let launched = self.engine.with_live(&mut request.live, self.tk.eos, |session| {
                session.stagger_launch(*max_tokens, &mut request.sampler, |token| sink.token(token).is_ok())
            });
            request.live.stats.gen_time += phase.elapsed();
            sink.flush_log();
            self.engine.set_live_capacity(None, None);
            member.launch = Some(launched.map_err(quantum::internal));
            if trace {
                crate::schedule::stagger_trace::host("launch");
                crate::schedule::stagger_trace::mark("up", 0, &self.engine.device.stream).map_err(quantum::internal)?;
            }
        }
        // Segment by segment: member 0's, member 1's, ... on each shard's stream.
        let mut graphs: Vec<crate::StaggerMember> = Vec::with_capacity(members.len());
        for member in &mut members {
            if let Some(Ok(crate::StaggerLaunch::Graph(graph))) = &mut member.launch {
                graphs.push(*std::mem::replace(graph, Box::new(crate::StaggerMember::empty())));
                member.replayed = Some(graphs.len() - 1);
            }
        }
        // `INKSPREN_STAGGER_STREAM=1` (experimental, off by default): when nothing else could
        // run in its place, each member's next step starts as soon as its own token is back,
        // under the last blocks of the later members. NOT EXACT: one request per run differs
        // from sequential (`stagger-parity-s5`, with and without patches), and with the
        // loop-escape implant it is no faster than a self-contained round: each member's
        // mirror scatter waits on shard 0 ahead of the next step's first block, so that
        // block still starts only after the last head (without implants: 179 against 138).
        static STREAM: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let stream = *STREAM.get_or_init(|| std::env::var_os("INKSPREN_STAGGER_STREAM").is_some_and(|v| v == "1"))
            && members.len() >= 2
            && self
                .requests
                .iter_mut()
                .all(|request| !matches!(request.waiting.output.ready(now), OutputReady::Ready | OutputReady::Cancelled));
        // A failed replay fails every member; each report carries the diagnostic.
        let mut replay: Option<crate::Error> = None;
        let mut failure: Option<crate::Error> = None;
        let blocks = graphs.iter().filter_map(|graph| graph.graph.as_ref()).map(crate::schedule::Step::stagger_count).max().unwrap_or(0);
        if let Err(error) = self.engine.stagger_replay(&mut graphs, blocks, round) {
            replay = Some(error);
        }
        if trace {
            crate::schedule::stagger_trace::host("replay");
        }
        // Readbacks in launch order: each waits only for its own member's last block, so a
        // member's next step is queued while the later members' output heads still run.
        let mut spare = crate::StaggerMember::empty();
        let mut results: Vec<std::result::Result<bool, Failure>> = Vec::with_capacity(members.len());
        for (position, member) in members.iter_mut().enumerate() {
            let has_graph = member.replayed.is_some();
            let request = &mut member.request;
            let Waiting { output, decoder, completion, max_tokens: _, .. } = &mut request.waiting;
            let mut sink = Sink {
                token_digest: &mut request.token_digest,
                log_section: &mut request.log_section,
                req_id: completion.request_id(),
                output,
                decoder,
                protocol: self.protocol,
                tk: self.tk,
                log_tokens: self.log_tokens,
                trace_buf: Vec::new(),
            };
            let phase = Instant::now();
            // The replayed graph goes back into this request's list with its readback.
            let mut graph = std::mem::replace(
                member.replayed.map_or(&mut spare, |index| &mut graphs[index]),
                crate::StaggerMember::empty(),
            );
            // The readback ticket is keyed by the member's slot in the replay list.
            let graph_position = member.replayed.unwrap_or(position);
            let collected = match (member.launch.take().expect("every member launched"), replay.as_ref()) {
                (Err(error), _) => Err(error),
                (_, Some(error)) => Err(Failure::Internal(format!("staggered replay: {error:?}"))),
                (Ok(crate::StaggerLaunch::Stopped), _) => Ok(true),
                (Ok(_), _) => self
                    .engine
                    .with_live(&mut request.live, self.tk.eos, |session| {
                        session.stagger_collect(&mut graph, graph_position, &mut request.sampler).map(|_| false)
                    })
                    .map_err(quantum::internal),
            };
            request.live.stats.gen_time += phase.elapsed();
            sink.flush_log();
            if trace {
                crate::schedule::stagger_trace::host("collect");
            }
            // As the common advance: EOS ends the turn and is emitted once, here.
            let collected = collected.and_then(|done| {
                if done && request.live.pending == Some(self.tk.eos) {
                    sink.token(self.tk.eos)?;
                }
                Ok(done)
            });
            request.width = 1;
            // The next step of a member that goes on: launched and its first two blocks
            // queued, so shard 0 works while the later members' output heads still run.
            if stream && has_graph && replay.is_none() && matches!(collected, Ok(false)) {
                let Waiting { output, decoder, completion, max_tokens, .. } = &mut request.waiting;
                let mut sink = Sink {
                    token_digest: &mut request.token_digest,
                    log_section: &mut request.log_section,
                    req_id: completion.request_id(),
                    output,
                    decoder,
                    protocol: self.protocol,
                    tk: self.tk,
                    log_tokens: self.log_tokens,
                    trace_buf: Vec::new(),
                };
                let launched = self.engine.with_live(&mut request.live, self.tk.eos, |session| {
                    session.stagger_launch(*max_tokens, &mut request.sampler, |token| sink.token(token).is_ok())
                });
                sink.flush_log();
                match launched {
                    Ok(crate::StaggerLaunch::Graph(mut next)) => {
                        if let Err(error) = self.engine.stagger_start(&mut next, position) {
                            replay = Some(error);
                        } else {
                            member.next = Some(next);
                        }
                    }
                    Ok(_) => {}
                    Err(error) => failure = Some(error),
                }
            }
            results.push(collected);
        }
        crate::schedule::stagger_readback::report(round);
        let tokens = results.iter().filter(|result| matches!(result, Ok(false))).count() as u64;
        if trace {
            let busy = crate::schedule::stagger_trace::report(self.stagger_stats.0 + 1, tokens);
            self.stagger_stats = (
                self.stagger_stats.0 + 1,
                self.stagger_stats.1 + tokens,
                [self.stagger_stats.2[0] + busy[0] / 1e3, self.stagger_stats.2[1] + busy[1] / 1e3],
            );
        }
        // Every member leaves the round: back to the queue (with its step in flight, if
        // any), or retired after both shards drain.
        for (member, result) in members.into_iter().zip(results) {
            match (result, member.next) {
                (Ok(false), Some(step)) => {
                    let id = member.request.waiting.completion.request_id().to_owned();
                    self.inflight.push((id, step));
                    self.requests.push_back(member.request);
                }
                (Ok(false), None) => self.requests.push_back(member.request),
                (finished, step) => {
                    // A step queued for a member that stopped is left to complete unused;
                    // nothing of it is collected, and the drain below orders after it.
                    drop(step);
                    if let Err(error) = self.retire(member.request, finished.map(|_| ())) {
                        failure = Some(error);
                    }
                }
            }
        }
        if replay.is_some() {
            // The streams hold work whose steps were dropped: nothing may run under it.
            if let Err(sync) = self.engine.sync_all() {
                failure = Some(sync);
            }
        }
        match failure {
            Some(error) => Err(quantum::internal(error)),
            None => Ok(true),
        }
    }

    fn admit(&mut self, worker: &mut Worker) -> Result<(bool, bool)> {
        if self.waiting.is_none() {
            match worker.try_recv() {
                Ok(job) => {
                    self.waiting = Waiting::start(
                        job,
                        self.engine,
                        self.opts,
                        self.tk,
                        self.protocol,
                        self.effort,
                        &self.approved,
                        &mut self.vision,
                    )
                }
                Err(TryRecvError::Empty) => return Ok((false, false)),
                Err(TryRecvError::Disconnected) => return Ok((false, true)),
            }
        }
        let Some(waiting) = self.waiting.take() else {
            return Ok((true, false));
        };
        if self.packing.take().is_some() {
            eprintln!("[tool-prefix] event=preempted kind=exact");
        }
        if waiting.output.cancelled() {
            waiting
                .completion
                .finish(waiting.output, Err(Failure::Cancelled));
            return Ok((true, false));
        }
        let device_minimum = self
            .engine
            .live_device_minimum(self.engine.live_extent(waiting.tokens.len(), waiting.max_tokens));
        let device_used: usize = self
            .requests
            .iter()
            .map(|request| request.live.bytes().0)
            .sum();
        let capacity = match self.budget.check(waiting.charge) {
            Capacity::Available => match self.device_cap {
                Some(cap) if device_minimum > cap => Capacity::TooLarge,
                Some(cap) if device_minimum > cap.saturating_sub(device_used) => Capacity::Wait,
                _ => Capacity::Available,
            },
            other => other,
        };
        match capacity {
            Capacity::Available => {
                if let Some(incumbent) = self
                    .requests
                    .front_mut()
                    .filter(|_| self.budget.active == 1)
                {
                    if self.engine.device.has_wide_prefill() {
                        self.engine.finish_wide_prefill(false)?;
                    }
                    incumbent.solo_prefill_planned = false;
                    if std::mem::take(&mut incumbent.solo_decode_started) {
                        self.engine.device.finish_hot_turn(false);
                        self.engine.device.release_hot_pairs()?;
                    }
                }
                if let Some(request) = waiting.admit(self.engine, self.opts, &mut self.cache) {
                    let charge = request.waiting.charge;
                    self.budget.acquire(charge);
                    eprintln!("[concurrency] event=admit request={} active={} charge_bytes={charge} total_charge_bytes={} queued_us={}",
                        request.request(), self.budget.active, self.budget.bytes, request.waiting.queued_at.elapsed().as_micros());
                    self.requests.push_back(request);
                }
                Ok((true, false))
            }
            Capacity::TooLarge => {
                waiting.completion.finish(
                    waiting.output,
                    Err(Failure::Invalid(
                        "request exceeds the configured live KV budget".into(),
                    )),
                );
                Ok((true, false))
            }
            Capacity::Wait => {
                self.waiting = Some(waiting);
                Ok((false, false))
            }
        }
    }

    fn grow_charge(&mut self, request: &mut Active) -> std::result::Result<(), Failure> {
        let live = &request.live;
        let forwards = matches!(request.phase, Phase::Decode)
            && live.pending != Some(self.tk.eos)
            && request.waiting.max_tokens.saturating_sub(live.stats.gen_tokens) > 1
            && live.pos + 1 < self.engine.position_limit();
        if !forwards {
            return Ok(());
        }
        // The grouped verifier only uses already reserved rows; at most the next
        // scalar forward can allocate more state.
        let extent = live.pos + 1;
        let charge = if live.is_sparse() {
            live.total_bytes() + request.waiting.image_bytes()
        } else {
            self.engine.sequence_charge(extent, live.draft_bytes()).max(live.total_bytes())
        };
        if !self.budget.resize(request.waiting.charge, charge) {
            return Err(Failure::Capacity(
                "live KV budget exhausted while growing an overlapping request",
            ));
        }
        request.waiting.charge = charge;
        Ok(())
    }

    fn advance(&mut self) -> Result<(bool, Option<Instant>)> {
        let mut wake = None;
        for _ in 0..self.requests.len() {
            let outcome = self.stagger_round();
            match outcome {
                Ok(true) => return Ok((true, wake)),
                Ok(false) => {}
                // Every member of a failed round was already retired by `stagger_round`.
                Err(_) => return Ok((true, wake)),
            }
            let mut request = self.requests.pop_front().unwrap();
            let started = Instant::now();
            let mut terminal = Ok(());
            match request.waiting.output.ready(started) {
                OutputReady::Cancelled => terminal = Err(Failure::Cancelled),
                OutputReady::Blocked(deadline) => {
                    if !request.blocked {
                        request.blocked = true;
                        eprintln!(
                            "[concurrency] event=blocked request={} active={}",
                            request.request(),
                            self.budget.active
                        );
                    }
                    wake = Some(wake.map_or(deadline, |old: Instant| old.min(deadline)));
                    self.requests.push_back(request);
                    continue;
                }
                OutputReady::Ready => {
                    request.blocked = false;
                    let phase = request.phase.label();
                    request.width = 0;
                    let solo = self.budget.active == 1;
                    self.engine.set_serve_graphs(solo)?;
                    let before = request.live.pos;
                    let other_device: usize =
                        self.requests.iter().map(|other| other.live.bytes().0).sum();
                    // Each shard holds the same request state, so one per-shard limit serves both.
                    self.engine.set_live_capacity(
                        self.device_cap.map(|cap| (cap, other_device + request.live.draft_bytes())),
                        self.budget
                            .limit_with_others(request.waiting.charge)
                            .map(|fixed| (fixed, request.live.draft_bytes() + request.waiting.image_bytes())),
                    );
                    let mut step = self.grow_charge(&mut request).and_then(|()| {
                        request.step(
                            self.engine,
                            &mut self.cache,
                            self.tk,
                            self.protocol,
                            self.budget.active,
                            solo,
                            self.log_tokens,
                            #[cfg(feature = "cartridge")]
                            &self.cartridges,
                        )
                    });
                    self.engine.set_live_capacity(None, None);
                    if step.is_ok() && request.live.is_sparse() {
                        let charge = request.live.total_bytes() + request.waiting.image_bytes();
                        if self.budget.resize(request.waiting.charge, charge) {
                            request.waiting.charge = charge;
                        } else {
                            step = Err(Failure::Capacity("live KV budget exhausted while growing a sparse request"));
                        }
                    }
                    #[cfg(all(feature = "rocm", feature = "iq3"))]
                    let (drafter, windows, kept, delta) = {
                        let updated = request.live.draft_counts().or(request.drafted);
                        let delta = updated.map_or(0, |(_, w, _)| w - request.drafted.map_or(0, |(_, w, _)| w));
                        request.drafted = updated;
                        let (drafter, windows, kept) = updated.unwrap_or(("off", 0, 0));
                        (drafter, windows, kept, delta)
                    };
                    #[cfg(not(all(feature = "rocm", feature = "iq3")))]
                    let (drafter, windows, kept, delta) = ("off", 0, 0, 0);
                    if self.trace {
                        let (device, host) = request.live.bytes();
                        let all_device = request.live.all_device_bytes();
                        let (total_device, total_host) = self
                            .requests
                            .iter()
                            .map(|p| p.live.bytes())
                            .fold((device, host), |(a, b), (c, d)| (a + c, b + d));
                        let path = if request.live.pager.is_some() {
                            "paged"
                        } else {
                            "dense"
                        };
                        let encoding = if self.engine.cache.encoding().is_kv8() {
                            "kv8"
                        } else {
                            "fp16"
                        };
                        let (
                            encoding,
                            page_origin,
                            gpu_pages,
                            ram_pages,
                            disk_pages,
                            gpu_page_bytes,
                            ram_page_bytes,
                            disk_page_bytes,
                            populated_rows,
                            h2d_bytes,
                            d2h_bytes,
                            packed_pages,
                        ) = request.live.pager.as_ref().map_or(
                            (encoding, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
                            |pager| {
                                let (gpu, ram, disk, rows) = pager.serving_memory();
                                if let Some(pool) = &pager.wht {
                                    let bytes = pool.mode.page_bytes();
                                    let traffic = &pool.cold.traffic;
                                    return ("kv4", pager.resident_rows, gpu / bytes, ram / bytes, disk / bytes,
                                        gpu, ram, disk, rows, traffic.h2d, traffic.d2h, rows / super::super::cache::pager::wht::PAGE_ROWS);
                                }
                                let packed = pager.total_packed_pages();
                                (
                                    if packed > 0 { "v8" } else { encoding },
                                    pager.resident_rows,
                                    pager.traffic.gpu_pages,
                                    pager.traffic.ram_pages,
                                    pager.traffic.disk_pages,
                                    gpu,
                                    ram,
                                    disk,
                                    rows,
                                    pager.traffic.h2d,
                                    pager.traffic.d2h,
                                    packed,
                                )
                            },
                        );
                        let (parked_ram, parked_disk) =
                            (self.cache.ram_bytes(), self.cache.disk_bytes());
                        let width = request.width;
                        let graphs = request.live.graph_count();
                        eprintln!("[concurrency] event=quantum request={} active={} phase={phase} pos={} device_bytes={device} all_shards_device_bytes={all_device} host_bytes={host} total_device_bytes={total_device} total_host_bytes={total_host} elapsed_us={} t_us={} forward={} path={path} drafter={drafter} W4_windows={windows} W4_kept={kept} W4_delta={delta} encoding={encoding} origin={page_origin} gpu_pages={gpu_pages} ram_pages={ram_pages} disk_pages={disk_pages} gpu_page_bytes={gpu_page_bytes} ram_page_bytes={ram_page_bytes} disk_page_bytes={disk_page_bytes} populated_rows={populated_rows} h2d_bytes={h2d_bytes} d2h_bytes={d2h_bytes} packed_pages={packed_pages} parked_ram_bytes={parked_ram} parked_disk_bytes={parked_disk} width={width} solo={} graphs={graphs}",
                            request.request(), self.budget.active, request.live.pos, started.elapsed().as_micros(), self.origin.elapsed().as_micros(), usize::from(phase == "decode" && request.live.pos > before), usize::from(solo));
                    } else if let Some(interval) = self.progress_interval {
                        let dt = request.progress_at.elapsed();
                        if dt >= interval && (phase == "prefill" || phase == "decode") {
                            let enc = request.live.pager.as_ref().map_or(
                                if self.engine.cache.encoding().is_kv8() { "kv8" } else { "fp16" },
                                |p| if p.wht.is_some() { "kv4" } else if p.total_packed_pages() > 0 { "v8" } else { "paged" },
                            );
                            let elapsed_s = request.waiting.queued_at.elapsed().as_secs_f64();
                            let (gpu_p, ram_p, disk_p, h2d_mib, c_hits, c_misses) =
                                request.live.pager.as_ref().map_or(
                                    (0usize, 0usize, 0usize, 0.0f64, 0u64, 0u64),
                                    |p| {
                                        let (g, r, d, _) = p.serving_memory();
                                        if let Some(w) = &p.wht {
                                            let pb = w.mode.page_bytes().max(1);
                                            (
                                                g / pb,
                                                r / pb,
                                                d / pb,
                                                w.cold.traffic.h2d as f64 / (1024.0 * 1024.0),
                                                w.cold.traffic.cache_hits,
                                                w.cold.traffic.cache_misses,
                                            )
                                        } else {
                                            (
                                                p.traffic.gpu_pages,
                                                p.traffic.ram_pages,
                                                p.traffic.disk_pages,
                                                p.traffic.h2d as f64 / (1024.0 * 1024.0),
                                                0,
                                                0,
                                            )
                                        }
                                    },
                                );
                            let top_tag = request
                                .live
                                .pager
                                .as_ref()
                                .and_then(|p| p.wht.as_ref())
                                .and_then(|w| w.selection.as_ref())
                                .map_or(String::new(), |sel| {
                                    let far = crate::cache::pager::wht::far_pages(request.live.pos);
                                    format!(" top={}", sel.current_top(phase != "prefill", far))
                                });
                            let cache_tag = if c_hits + c_misses > 0 {
                                format!(
                                    " cold_hit={:.1}%({c_hits}/{})",
                                    100.0 * c_hits as f64 / (c_hits + c_misses) as f64,
                                    c_hits + c_misses
                                )
                            } else {
                                String::new()
                            };
                            let lead = if self.log_tokens && request.log_section != 0 {
                                "\n"
                            } else {
                                ""
                            };
                            if phase == "prefill" {
                                let total = request.waiting.tokens.len().max(1);
                                let dpos = request.live.pos.saturating_sub(request.progress_pos);
                                let rate = dpos as f64 / dt.as_secs_f64().max(1e-6);
                                eprintln!(
                                    "{lead}[serve] req={} phase=prefill pos={}/{} ({:.0}%) tok/s={:.0} w={} kv={enc}{top_tag} pages={gpu_p}/{ram_p}/{disk_p} h2d={h2d_mib:.1}MiB{cache_tag} elapsed={elapsed_s:.1}s",
                                    request.request(), request.live.pos, total,
                                    100.0 * request.live.pos as f64 / total as f64, rate, request.width,
                                );
                            } else {
                                let gen = request.live.stats.gen_tokens;
                                let dgen = gen.saturating_sub(request.progress_gen);
                                let recent = dgen as f64 / dt.as_secs_f64().max(1e-6);
                                let avg = gen as f64 / request.live.stats.gen_time.as_secs_f64().max(1e-6);
                                eprintln!(
                                    "{lead}[serve] req={} phase=decode pos={} gen={gen} tok/s={recent:.1} (avg {avg:.1}) kv={enc}{top_tag} pages={gpu_p}/{ram_p}/{disk_p} h2d={h2d_mib:.1}MiB{cache_tag} elapsed={elapsed_s:.1}s",
                                    request.request(), request.live.pos,
                                );
                            }
                            request.progress_at = Instant::now();
                            request.progress_gen = request.live.stats.gen_tokens;
                            request.progress_pos = request.live.pos;
                        }
                    }
                    match step {
                        Ok(false) => {
                            self.requests.push_back(request);
                            return Ok((true, wake));
                        }
                        Ok(true) => {}
                        Err(error) => terminal = Err(error),
                    }
                }
            }
            self.retire(request, terminal)?;
            return Ok((true, wake));
        }
        Ok((false, wake))
    }

    fn pack_idle(&mut self) -> Result<bool> {
        if self.packing.is_none() {
            let Some(plan) = self.packs.pop_front() else { return Ok(false) };
            let extent = plan.tokens.len();
            let charge = self.engine.sequence_charge(extent, self.engine.draft_charge());
            if !self.budget.fits_empty(charge)
                || self.device_cap.is_some_and(|cap| self.engine.live_device_minimum(extent) > cap)
            {
                eprintln!("[tool-prefix] event=skipped kind=exact reason=budget rows={extent}");
                return Ok(true);
            }
            match tool_prefix::Pack::new(self.engine, plan) {
                Ok(pack) => self.packing = Some(pack),
                Err(error) => {
                    quantum::fail_if_context_lost(&error);
                    self.engine.device.stream.synchronize()?;
                    eprintln!("[tool-prefix] event=skipped kind=exact reason=allocation rows={extent}");
                    return Ok(true);
                }
            }
        }
        let mut pack = self.packing.take().unwrap();
        let draft = self.engine.draft_charge();
        self.engine.set_live_capacity(self.device_cap.map(|cap| (cap, draft)), None);
        let advanced = pack.advance(self.engine, &mut self.cache, self.tk.eos, self.origin.elapsed());
        self.engine.set_live_capacity(None, None);
        match advanced {
            Ok(true) => self.packing = Some(pack),
            Ok(false) => {},
            Err(error) => {
                quantum::fail_if_context_lost(&error);
                self.engine.sync_all()?;
                self.engine.reset()?;
                eprintln!("[tool-prefix] event=skipped kind=exact reason=preparation error={error}");
            }
        }
        Ok(true)
    }

    fn drive(&mut self, mut worker: Worker) -> Result<()> {
        loop {
            prefix::maintain(&mut self.cache, self.origin.elapsed());
            let (admitted, closed) = self.admit(&mut worker)?;
            let (advanced, blocked_until) = self.advance()?;
            if closed && self.requests.is_empty() {
                return Ok(());
            }
            if !admitted && !advanced {
                if self.requests.is_empty() && self.waiting.is_none() && self.pack_idle()? {
                    continue;
                }
                let maintenance =
                    prefix::next_deadline(&self.cache).and_then(|t| self.origin.checked_add(t));
                worker.wait(blocked_until.into_iter().chain(maintenance).min());
            }
        }
    }
}

pub(super) fn run(
    opts: &Opts,
    tk: &Tokenizer,
    protocol: &Protocol,
    effort: &str,
    engine: &mut Engine,
) -> Result<()> {
    let cfg = &opts.concurrency;
    let approved = tool_prefix::ApprovedFiles::load(&opts.tool_prefix_files)?;
    if !approved.is_empty() && !tool_prefix::supported(engine) {
        return Err(crate::ServeGpuError::ToolPrefixUnsupportedEngine.into());
    }
    #[cfg(feature = "cartridge")]
    let cartridges = cartridge_store::CartridgeStore::load(
        &opts.cartridge_dirs,
        opts.cartridge_min_tokens,
        opts.cartridge_warm_tail,
        engine.model.n_vocab,
    )?;
    let limits = QueueLimits::new(cfg.admitted_requests, cfg.output_buffer_kib * 1024)?;
    let bytes = cfg.active_kv_mib * 1024 * 1024;
    let device_cap = cfg.active_device_kv_mib.map(|mib| mib * 1024 * 1024);
    let idle_kv = engine.enter_sequence_mode()?;
    let (_, shard_weights, staging, embedding) = engine.device.weight_report();
    let split = engine.split.is_some();
    let resident = shard_weights * (1 + split as usize);
    eprintln!("[concurrency] event=start idle_kv_released_bytes={idle_kv} split={split} weight_owners=1 weight_bytes={resident} weight_staging_bytes={staging} embedding_bytes={embedding} max_active={} kv_budget_bytes={bytes} device_kv_cap_bytes={}", cfg.active_requests, device_cap.unwrap_or(0));
    // Staggered decode: split only, drafter off; both shards get one embedding tile row
    // and as many crossing staging slots as steps in flight.
    let stagger = engine.staggered_decode();
    if stagger > 1 {
        engine.arm_staggered_decode(stagger)?;
        eprintln!("[stagger] enabled members={stagger}");
    }
    let mut scheduler = Scheduler {
        engine,
        opts,
        tk,
        protocol,
        effort,
        cache: prefix::cache(opts.parking.limits()?),
        budget: ActiveBudget::new(cfg.active_requests, bytes),
        device_cap,
        origin: Instant::now(),
        requests: VecDeque::new(),
        waiting: None,
        approved,
        #[cfg(feature = "cartridge")]
        cartridges,
        packs: VecDeque::new(),
        packing: None,
        trace: cfg.serve_trace,
        progress_interval: (cfg.serve_progress_secs > 0)
            .then(|| Duration::from_secs(cfg.serve_progress_secs)),
        log_tokens: cfg.serve_log_tokens,
        stagger: stagger,
        stagger_stats: (0, 0, [0.; 2]),
        inflight: Vec::new(),
        vision: vision::Vision::with_trace(cfg.serve_trace),
    };
    Ok(inkspren_serve::run_worker_on(
        std::net::SocketAddr::from((opts.host, opts.port)),
        limits,
        inkspren_serve::Sampling::of(opts),
        |worker| {
            scheduler.drive(worker).map_err(Into::into)
        },
    )?)
}

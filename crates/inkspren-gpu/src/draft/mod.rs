pub(crate) mod native;
pub(crate) mod spec_width;
#[cfg(all(feature = "rocm", feature = "iq3"))]
pub(crate) mod step_trace;

use self::native::Drafter;
use self::spec_width::AdaptiveSpecWidth;
use crate::schedule::verify_graph::{Verify, WIDTH};
use crate::{Device, Engine, Guidance, Opts, Result, Sampler, Session};
use inkspren_core::assets::{self, DraftKind};
use inkspren_core::{DrafterChoice, InferenceSession};
use std::path::Path;
use std::ptr::NonNull;
use std::sync::{Arc, Mutex};
use std::time::Instant;

#[derive(Clone, Copy)]
enum Detector {
    Ready,
    CheckLive,
    Scalar { pos: usize, id: u32 },
}

pub(super) struct DraftRuntime {
    // Its journal is bound into the target graph. Remove the tap binding and retire
    // that graph before dropping the verifier or releasing the producer.
    verify: Verify,
    producer: Arc<Mutex<Drafter>>,
    tap_rows: usize,
    windows: u64,
    accepted: u64,
    detector: Detector,
    mode: &'static str,
    spec_width: AdaptiveSpecWidth,
}

impl DraftRuntime {
    pub(super) fn counts(&self) -> (&'static str, u64, u64) {
        (self.mode, self.windows, self.accepted)
    }

    #[cfg(feature = "serve")]
    pub(super) fn live_bytes(&self, e: &Engine) -> usize {
        self.producer.lock().unwrap().context_bytes() + Verify::sequence_bytes(e)
            + super::device::whole_decode::VerifyBuffers::DEVICE_BYTES
            + self.tap_rows * super::device::draft_taps::TAP_ROW_WORDS * size_of::<u16>()
    }

    fn tap_rows(e: &Engine) -> usize {
        e.position_limit().min(super::prefill::FAST_PREFILL_WIDTH).max(WIDTH)
    }

    fn consumer(&self) -> Box<super::device::draft_taps::Consume> {
        let producer = Arc::downgrade(&self.producer);
        Box::new(move |stream, pos, ids, buf| {
            producer.upgrade().expect("bound drafter").lock().unwrap().commit(stream, pos, ids, buf)
        })
    }

    /// Attaches the tap lease on the head shard; in a split, shard 0 gets a tap-0 mirror of the
    /// same size that the first crossing of every forward copies into shard 1's lease.
    fn bind(&self, e: &mut Engine, start: usize) -> Result<()> {
        let consumer = self.consumer();
        let capacity = self.tap_rows;
        let mirror: Box<super::device::draft_taps::Consume> =
            Box::new(|_: &std::sync::Arc<crate::driver::Stream>, _: usize, _: &[u32], _: &crate::driver::Buffer<u16>| Ok(()));
        let second = e.split.as_ref().is_some();
        if second {
            e.device.attach_draft_taps(capacity, start, mirror)?;
        }
        e.tail().attach_draft_taps(capacity, start, consumer)
    }

    fn open(e: &mut Engine, kind: DraftKind, model: &Path, registered: bool, start: usize) -> Result<Self> {
        let q6_dflash2 =
            kind == DraftKind::DFlash2 && e.model.output.ty == inkspren_core::gguf::T_Q6_K;
        if !q6_dflash2 && !registered && !assets::is_draft_target(model)? {
            return Err(crate::DraftError::RequiresRegisteredIq3Target.into());
        }
        let paths = assets::resolve_draft(kind)?;
        let tap_rows = Self::tap_rows(e);
        // Engine owns the mapped GGUF and resident output head; the Runtime retires
        // its producer before those owners are released or rebound.
        let producer = Arc::new(Mutex::new(unsafe { Drafter::open(e, &paths)? }));
        if start > 0 && !producer.lock().unwrap().seek_empty(start)? {
            return Err(crate::DraftError::RequestedDrafterUnavailable {
                reason: "drafter does not support deferred tail attach",
            }
            .into());
        }
        let verify = Verify::new(e)?;
        let mode = match kind {
            DraftKind::DSpark => "dspark",
            DraftKind::DFlash2 => "dflash2",
        };
        let spec_width = AdaptiveSpecWidth::new();
        let verifier_label = spec_width.label();
        let result = Self {
            verify,
            producer,
            tap_rows,
            windows: 0,
            accepted: 0,
            detector: Detector::Ready,
            mode,
            spec_width,
        };
        if let Err(error) = result.bind(e, start) {
            e.device.release_verify()?;
            return Err(error);
        }
        let [workspace, extra] = result.producer.lock().unwrap().bytes();
        eprintln!(
            "[inkspren] drafter={mode} verifier={verifier_label} tap_rows={tap_rows} producer_bytes={workspace} operand_bytes={extra}"
        );
        Ok(result)
    }
}

pub(super) const DFLASH2_WINDOW: usize = 2048;

pub(super) struct DeferredDraft {
    candidates: &'static [DraftKind],
    model: std::path::PathBuf,
    registered: bool,
    explicit: bool,
}

#[cfg(feature = "serve")]
pub(super) struct DraftSource {
    producer: Arc<Mutex<Drafter>>,
    tap_rows: usize,
    mode: &'static str,
    charge: usize,
}

#[cfg(feature = "serve")]
impl DraftSource {
    fn open(e: &mut Engine, kind: DraftKind, model: &Path, registered: bool) -> Result<Self> {
        let q6_dflash2 =
            kind == DraftKind::DFlash2 && e.model.output.ty == inkspren_core::gguf::T_Q6_K;
        if !q6_dflash2 && !registered && !assets::is_draft_target(model)? {
            return Err(crate::DraftError::RequiresRegisteredIq3Target.into());
        }
        let paths = assets::resolve_draft(kind)?;
        let tap_rows = DraftRuntime::tap_rows(e);
        let producer = unsafe { Drafter::open(e, &paths)? };
        e.device.load_speculation(e.cache.encoding())?;
        e.device.load_verify_graph(&e.model, WIDTH, e.cache.encoding(), true)?;
        // As `Verify::new`: a split's head shard runs the verifier's pack, head and trial kernels.
        let split = e.split.is_some();
        if let Some(second) = e.split.as_mut() {
            let encoding = e.cache.encoding();
            second.device.load_speculation(encoding)?;
            second.device.load_verify_graph(&e.model, WIDTH, encoding, !split)?;
        }
        let mode = match kind { DraftKind::DSpark => "dspark", DraftKind::DFlash2 => "dflash2" };
        let lease = tap_rows * super::device::draft_taps::TAP_ROW_WORDS * size_of::<u16>();
        let charge = producer.context_bytes() + Verify::sequence_bytes(e)
            + super::device::whole_decode::VerifyBuffers::DEVICE_BYTES
            + lease
            + split as usize * lease;
        let [native, operands] = producer.bytes();
        eprintln!("[concurrency] event=drafter-owner drafter={mode} owners=1 native_bytes={native} operands_bytes={operands} sequence_draft_device_bytes={charge}");
        Ok(Self { producer: Arc::new(Mutex::new(producer)), tap_rows, mode, charge })
    }

    pub(super) fn charge(&self) -> usize {
        self.charge
    }

    pub(super) fn attach(&self, e: &Engine, cache: &super::Geometry, buffers: &mut super::device::SequenceBuffers) -> Result<DraftRuntime> {
        let producer = Drafter::fork_context(&self.producer)?;
        let runtime = DraftRuntime {
            verify: Verify::for_sequence(e, cache)?,
            producer: Arc::new(Mutex::new(producer)),
            tap_rows: self.tap_rows,
            windows: 0,
            accepted: 0,
            detector: Detector::Ready,
            mode: self.mode,
            spec_width: AdaptiveSpecWidth::new(),
        };
        let stream = &e.device.stream;
        buffers.whole.verify = Some(e.device.whole_decode.verify.as_ref().expect("shared verifier table").for_sequence(stream)?);
        buffers.whole.enabled = true;
        // As `bind`: the lease the drafter reads sits on the head shard; shard 0 holds a tap-0
        // mirror that the first crossing of every forward copies into it.
        match (&e.split, buffers.replica.as_deref_mut()) {
            (Some(_), Some(replica)) => {
                let mirror: Box<super::device::draft_taps::Consume> = Box::new(|_: &std::sync::Arc<crate::driver::Stream>, _: usize, _: &[u32], _: &crate::driver::Buffer<u16>| Ok(()));
                buffers.taps = Some(super::device::draft_taps::DraftTaps::new(stream, self.tap_rows, 0, mirror)?);
                replica.whole.enabled = true;
                replica.taps = Some(super::device::draft_taps::DraftTaps::new(&e.tail_ref().stream, self.tap_rows, 0, runtime.consumer())?);
            }
            _ => {
                buffers.taps = Some(super::device::draft_taps::DraftTaps::new(stream, self.tap_rows, 0, runtime.consumer())?);
            }
        }
        Ok(runtime)
    }
}

impl Engine {
    pub(super) fn configure_decode(
        &mut self,
        opts: &Opts,
        command: &str,
        exclusive: bool,
    ) -> Result<()> {
        let valid_command = matches!(command, "run" | "chat" | "serve");
        let blocked = if !valid_command {
            Some("drafting requires run, chat, or serve")
        } else if !self.prefill.is_fast() || self.guidance() != Guidance::Hidden {
            Some("drafting requires the Fast GPU profile and Hidden guidance")
        } else if self.model.uses_mixed_iq()
            || (!self.device.uses_native_iq3_prefill() && !self.device.can_verify_native())
        {
            Some("drafting requires resident native IQ3 or Q4/Q3_K weights")
        } else {
            None
        };
        // `INKSPREN_SPLIT_GRAPHS=0`: the split stays on eager launches (debug and A/B switch).
        let split = self.split.is_some();
        let graphs = std::env::var_os("INKSPREN_SPLIT_GRAPHS").is_none_or(|value| value != "0");
        self.each_shard(|device| {
            device.whole_decode.enabled = blocked.is_none() && (graphs || !split);
            Ok(())
        })?;
        let blocked = blocked.or_else(|| {
            (!self.tail_ref().can_verify_native())
                .then_some("drafting needs native IQ3 experts, a resident output head and the standard arena")
        });
        if opts.drafter == DrafterChoice::Off || !valid_command {
            return Ok(());
        }
        if let Some(reason) = blocked {
            if opts.drafter.explicit() {
                return Err(crate::DraftError::RequestedDrafterUnavailable { reason }.into());
            }
            let fallback = if self.device.can_capture_whole_decode() && self.tail_ref().can_capture_whole_decode() {
                "whole B1 where eligible"
            } else {
                "ordinary decode"
            };
            eprintln!("[inkspren] drafter auto: {fallback} ({reason})");
            return Ok(());
        }
        if self.split.is_some() {
            eprintln!(
                "[inkspren] split (INK_ROCM_DEVICES): HIP graphs per segment{}; INKSPREN_SPLIT_GRAPHS=0 selects eager launches",
                if opts.drafter != DrafterChoice::Off { " and DFlash2 on shard 1" } else { "" }
            );
        }
        let candidates: &[DraftKind] = match opts.drafter {
            DrafterChoice::Auto if self.model.output.ty == inkspren_core::gguf::T_Q6_K => {
                &[DraftKind::DFlash2]
            }
            DrafterChoice::Auto => &[DraftKind::DFlash2, DraftKind::DSpark],
            DrafterChoice::DFlash2 => &[DraftKind::DFlash2],
            DrafterChoice::DSpark => &[DraftKind::DSpark],
            DrafterChoice::Off => unreachable!(),
        };
        #[cfg(feature = "serve")]
        if !exclusive {
            let mut last_error = None;
            for &kind in candidates {
                match DraftSource::open(self, kind, Path::new(&opts.model), opts.registered_iq3) {
                    Ok(source) => {
                        self.draft_source = Some(source);
                        return Ok(());
                    }
                    Err(error) if !opts.drafter.explicit() => {
                        super::reload::drain(&self.device.stream)?;
                        self.each_shard(Device::release_verify)?;
                        last_error = Some(error);
                    }
                    Err(error) => return Err(error),
                }
            }
            if let Some(error) = last_error {
                eprintln!("[inkspren] drafter auto: ordinary decode ({error})");
            }
            return Ok(());
        }
        #[cfg(not(feature = "serve"))]
        let _ = exclusive;
        if candidates.first() == Some(&DraftKind::DFlash2) {
            // Defer DFlash2 allocation until the final 2048-token sliding window of prefill
            // so long prefills keep +549 MiB VRAM and skip redundant ring overwrites.
            if opts.drafter.explicit() {
                let q6_dflash2 = self.model.output.ty == inkspren_core::gguf::T_Q6_K;
                if !q6_dflash2 && !opts.registered_iq3 && !assets::is_draft_target(Path::new(&opts.model))? {
                    return Err(crate::DraftError::RequiresRegisteredIq3Target.into());
                }
                assets::resolve_draft(DraftKind::DFlash2)?;
            }
            self.deferred_draft = Some(DeferredDraft {
                candidates,
                model: Path::new(&opts.model).to_path_buf(),
                registered: opts.registered_iq3,
                explicit: opts.drafter.explicit(),
            });
            return Ok(());
        }
        let mut last_error = None;
        for &kind in candidates {
            match DraftRuntime::open(self, kind, Path::new(&opts.model), opts.registered_iq3, 0) {
                Ok(runtime) => {
                    self.draft = Some(runtime);
                    return Ok(());
                }
                Err(error) if !opts.drafter.explicit() => {
                    // No target work was submitted. Only continue if the stream remains usable.
                    super::reload::drain(&self.device.stream)?;
                    self.each_shard(Device::release_verify)?;
                    last_error = Some(error);
                }
                Err(error) => {
                    return Err(crate::DraftError::OpenFailed { source: error }.into());
                }
            }
        }
        if let Some(error) = last_error {
            eprintln!("[inkspren] drafter auto: whole B1 ({error})");
        }
        Ok(())
    }

    pub(super) fn activate_deferred_draft(&mut self, start: usize) -> Result<()> {
        let Some(deferred) = self.deferred_draft.take() else {
            return Ok(());
        };
        let mut last_error = None;
        for &kind in deferred.candidates {
            if start > 0 && kind != DraftKind::DFlash2 {
                continue;
            }
            match DraftRuntime::open(self, kind, &deferred.model, deferred.registered, start) {
                Ok(runtime) => {
                    self.draft = Some(runtime);
                    return Ok(());
                }
                Err(error) if !deferred.explicit => {
                    super::reload::drain(&self.device.stream)?;
                    self.each_shard(Device::release_verify)?;
                    last_error = Some(error);
                }
                Err(error) => {
                    return Err(crate::DraftError::OpenFailed { source: error }.into());
                }
            }
        }
        if let Some(error) = last_error {
            eprintln!("[inkspren] drafter auto: whole B1 ({error})");
        }
        Ok(())
    }

    #[cfg(feature = "cartridge")]
    pub(super) fn configure_cartridge_drafter(
        &mut self,
        model: &Path,
        registered_iq3: bool,
        choice: DrafterChoice,
    ) -> Result<()> {
        let blocked = if !self.prefill.is_fast() || self.guidance() != Guidance::Hidden {
            Some("drafting requires the Fast GPU profile and Hidden guidance")
        } else if self.model.uses_mixed_iq()
            || (!self.device.uses_native_iq3_prefill() && !self.device.can_verify_native())
        {
            Some("drafting requires resident native IQ3 or Q4/Q3_K weights")
        } else {
            None
        };
        self.device.whole_decode.enabled = blocked.is_none();
        let blocked = blocked.or_else(|| {
            (!self.device.can_verify_native())
                .then_some("drafting needs native IQ3 experts, a resident output head and the standard arena")
        });
        if choice == DrafterChoice::Off {
            return Ok(());
        }
        if let Some(reason) = blocked {
            if choice.explicit() {
                return Err(crate::DraftError::RequestedDrafterUnavailable { reason }.into());
            }
            let fallback = if self.device.can_capture_whole_decode() {
                "whole B1 where eligible"
            } else {
                "ordinary decode"
            };
            eprintln!("[inkspren] drafter auto: {fallback} ({reason})");
            return Ok(());
        }
        let candidates: &[DraftKind] = match choice {
            DrafterChoice::Auto => &[DraftKind::DFlash2, DraftKind::DSpark],
            DrafterChoice::DFlash2 => &[DraftKind::DFlash2],
            DrafterChoice::DSpark => &[DraftKind::DSpark],
            DrafterChoice::Off => unreachable!(),
        };
        let mut last_error = None;
        for &kind in candidates {
            match DraftRuntime::open(self, kind, model, registered_iq3, 0) {
                Ok(runtime) => {
                    self.draft = Some(runtime);
                    return Ok(());
                }
                Err(error) if !choice.explicit() => {
                    super::reload::drain(&self.device.stream)?;
                    self.each_shard(Device::release_verify)?;
                    last_error = Some(error);
                }
                Err(error) => {
                    return Err(crate::DraftError::OpenFailed { source: error }.into());
                }
            }
        }
        if let Some(error) = last_error {
            eprintln!("[inkspren] drafter auto: whole B1 ({error})");
        }
        Ok(())
    }

    pub(super) fn reset_drafting(&mut self) -> Result<()> {
        let Some(mut runtime) = self.draft.take() else {
            return Ok(());
        };
        runtime.detector = Detector::Ready;
        runtime.spec_width.reset_acceptance();
        let reset = (|| {
            if self.tail_ref().draft_capacity().is_some() {
                self.tail().align_draft_taps(0)?;
                runtime.producer.lock().unwrap().reset()
            } else {
                runtime.producer.lock().unwrap().reset()?;
                runtime.bind(self, 0)
            }
        })();
        self.draft = Some(runtime);
        reset
    }

    pub(super) fn draft_checkpoint_bytes(&self, pos: usize) -> Option<u64> {
        self.tail_ref().draft_capacity()?;
        self.draft
            .as_ref()?
            .producer
            .lock()
            .unwrap()
            .checkpoint_bytes(pos)
    }

    pub(super) fn capture_draft_checkpoint(
        &mut self,
        pos: usize,
    ) -> Result<super::native_draft::Checkpoint> {
        self.tail().check_draft_frontier(pos)?;
        self.draft
            .as_ref()
            .expect("eligible drafter")
            .producer
            .lock()
            .unwrap()
            .save_checkpoint(pos)
    }

    pub(super) fn resume_draft_checkpoint(
        &mut self,
        pos: usize,
        checkpoint: &super::native_draft::Checkpoint,
    ) -> Result<Option<bool>> {
        let Some(mut runtime) = self.draft.take() else {
            return Ok(None);
        };
        runtime.detector = Detector::Ready;
        runtime.spec_width.reset_acceptance();
        let result = (|| {
            let Some(live) = runtime
                .producer
                .lock()
                .unwrap()
                .restore_checkpoint(pos, checkpoint)?
            else {
                return Ok(None);
            };
            if self.tail_ref().draft_capacity().is_some() {
                self.tail().align_draft_taps(pos)?;
            } else {
                runtime.bind(self, pos)?;
            }
            Ok(Some(live))
        })();
        self.draft = Some(runtime);
        result
    }

    #[cfg(feature = "serve")]
    pub(super) fn draft_supports_seek_empty(&self) -> bool {
        self.draft
            .as_ref()
            .is_some_and(|runtime| runtime.producer.lock().unwrap().supports_seek_empty())
    }

    pub(super) fn seek_draft_empty(&mut self, pos: usize) -> Result<bool> {
        let Some(mut runtime) = self.draft.take() else {
            return Ok(false);
        };
        runtime.detector = Detector::Ready;
        runtime.spec_width.reset_acceptance();
        let result = (|| {
            let supported = runtime.producer.lock().unwrap().seek_empty(pos)?;
            if !supported {
                return Ok(false);
            }
            if self.tail_ref().draft_capacity().is_some() {
                self.tail().align_draft_taps(pos)?;
            } else {
                runtime.bind(self, pos)?;
            }
            Ok(true)
        })();
        self.draft = Some(runtime);
        result
    }

    pub(super) fn restore_draft_or_bypass(
        &mut self,
        pos: usize,
        checkpoint: Option<&super::native_draft::Checkpoint>,
        bypass_reason: &str,
    ) -> Result<()> {
        if self.draft.is_none() {
            return Ok(());
        }
        if let Some(ckpt) = checkpoint {
            if self.resume_draft_checkpoint(pos, ckpt)?.is_some() {
                return Ok(());
            }
        }
        if self.seek_draft_empty(pos)? {
            return Ok(());
        }
        self.bypass_drafting(bypass_reason, false)
    }

    pub(super) fn bypass_drafting(&mut self, reason: &str, release: bool) -> Result<()> {
        if self.draft.is_some() {
            let active = self.tail_ref().draft_capacity().is_some();
            self.each_shard(|device| device.remove_draft_taps())?;
            if release {
                self.each_shard(Device::release_verify)?;
                self.draft = None;
            }
            if active {
                eprintln!("[inkspren] drafter bypass: {reason}");
            }
        }
        Ok(())
    }

    pub(super) fn draft_counts(&self) -> Option<(&'static str, u64, u64)> {
        self.draft.as_ref().map(DraftRuntime::counts)
    }

    pub(super) fn draft_width_hist(&self) -> Option<String> {
        self.draft.as_ref().map(|d| d.spec_width.format_hist())
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        // Device owns pointer-bearing executable objects and the tap closure. Drain and
        // retire both before the borrowed resident head/model or journal can be dropped.
        if self.draft.is_some() {
            if let Err(error) = self.bypass_drafting("session retired", true) {
                eprintln!("[inkspren] drafter teardown: {error}");
            }
        }
    }
}

pub(super) enum Group {
    Scalar,
    Progress { consumed: usize, next: u32 },
    Stopped,
}

impl Session<'_> {
    pub(super) fn draft_group(
        &mut self,
        root: u32,
        remaining: usize,
        sampler: &mut Sampler,
        on_token: &mut impl FnMut(u32) -> bool,
    ) -> Result<Group> {
        let e = &self.engine;
        let pos = self.pos;
        let detector = e.draft.as_ref().map(|d| d.detector);
        if matches!(detector, Some(Detector::Scalar { pos: cut, id }) if (cut, id) == (pos, root)) {
            self.engine.draft.as_mut().unwrap().detector = Detector::CheckLive;
            return Ok(Group::Scalar);
        }
        let ctx = self.ctx_left();
        if root == self.eos || remaining == 1 || ctx == 0 {
            self.offer_token(root, remaining, on_token);
            return Ok(Group::Stopped);
        }
        // A typed policy owns its armed one-shot vocabulary projection.
        if self.engine.device.policy_armed() {
            return Ok(Group::Scalar);
        }
        let max_allowed = WIDTH.min(remaining - 1).min(ctx);
        // The tap lease, the head and the verifier's receipt live on the head shard.
        let tail = e.tail_ref();
        if e.draft.is_none() || tail.draft_capacity().is_none() || !tail.can_verify_native() {
            return Ok(Group::Scalar);
        }
        let mut runtime = self.engine.draft.take().expect("bound taps own a drafter");
        let mut traced = (0, 0);
        let result: Result<Group> = (|| {
            step_trace::begin(trace_streams(self.engine));
            let device = &self.engine.device;
            if matches!(runtime.detector, Detector::CheckLive)
                && device.implants.initial_verify_gate(&device.stream)?
            {
                return Ok(Group::Scalar);
            }
            runtime.detector = Detector::Ready;
            self.engine.tail().check_draft_frontier(pos)?;
            let paged = self.engine.pager.is_some();
            let conf_gate = runtime.spec_width.conf_gate_enabled();
            let pack_limit = if conf_gate {
                max_allowed
            } else {
                runtime.spec_width.choose(pos, paged, max_allowed)
            };
            let builds_before = self
                .engine
                .tail_ref()
                .whole_decode
                .verify
                .as_ref()
                .map_or(0, |v| v.builds);
            let step_started = Instant::now();
            let sampled = !sampler.greedy();
            let (draft_temp, draft_top_p, draft_seed) = if sampled {
                (sampler.temp, sampler.top_p, sampler.next_seed())
            } else {
                (0.0, 1.0, 0)
            };
            let t0 = Instant::now();
            step_trace::mark("frontier");
            let (rows_ptr, conf_ptr, has_dists) = runtime
                .producer
                .lock()
                .unwrap()
                .propose_device(root, pos, draft_temp, draft_top_p, draft_seed)?;
            let t1 = Instant::now();
            step_trace::mark("draft");
            let rows = NonNull::new(rows_ptr.cast_mut()).ok_or(crate::DraftError::NullProposal)?;
            // The loop diagnostic reads the head's rows on the single device only.
            if self.engine.split.is_none() {
                if let Some(diag) = self.engine.device.loop_diag.as_mut() {
                    diag.begin_step(pos, self.stats.gen_tokens);
                }
            }
            let checked = runtime.verify.check_width_with_conf(
                self.engine,
                pos,
                root,
                self.eos,
                rows,
                conf_gate.then_some(conf_ptr).flatten(),
                sampled,
                pack_limit,
                |valid_cap, parsed_conf| {
                    if conf_gate {
                        runtime
                            .spec_width
                            .choose_with_conf(pos, paged, valid_cap, parsed_conf)
                    } else {
                        valid_cap
                    }
                },
            )?;
            let t2 = Instant::now();
            checked.diag_finish_step(self.engine, self.eos)?;
            let receipt = &checked.receipt;
            let offered = receipt[7] as usize;
            assert!((1..=WIDTH).contains(&offered));
            let valid = offered.min(checked.safe_rows);
            let grouped = checked.width > 1;
            runtime.windows += u64::from(grouped);
            if valid == 0 {
                runtime.verify.commit(self.engine, pos, 0)?;
                self.engine.each_shard(|device| device.check_experts())?;
                runtime.detector = Detector::CheckLive;
                return Ok(Group::Scalar);
            }
            let mut ids = [root; WIDTH];
            ids[1..valid].copy_from_slice(&receipt[..valid - 1]);
            let attempted = if sampled && has_dists && valid > 1 {
                let dists = runtime.producer.lock().unwrap().read_dists(valid - 1)?;
                walk_rejection(
                    self,
                    &ids[..valid],
                    |session, id, row| session.offer_token(id, remaining - row, on_token),
                    |session, row, draft_tok| match draft_tok {
                        Some(tok) => {
                            checked.verify_draft(session.engine, row, tok, &dists[row], sampler)
                        }
                        None => checked.predict(session.engine, row, sampler).map(Err),
                    },
                )
            } else {
                walk(
                    self,
                    &ids[..valid],
                    |session, id, row| session.offer_token(id, remaining - row, on_token),
                    |session, row| checked.predict(session.engine, row, sampler),
                )
            };
            step_trace::mark("walk");
            let t3 = Instant::now();
            let Walk { keep, next } = match attempted {
                Ok(walk) => walk,
                Err(error) => {
                    runtime.verify.commit(self.engine, pos, 0)?;
                    return Err(error);
                }
            };
            runtime.verify.commit_selected(self.engine, pos, keep, sampled.then_some(next).flatten())?;
            if keep == 0 || next.is_none() {
                self.engine.each_shard(|device| device.check_experts())?;
            }
            if let Some(id) = checked.crossing_offer(keep, next) {
                runtime.detector = Detector::Scalar { pos: pos + keep, id };
            }
            for &tok in &ids[..keep] {
                self.engine.tail().observe_committed_token(tok);
            }
            if let Some(tok) = next {
                self.engine.tail().observe_committed_token(tok);
            }
            if self.engine.device.flush_cycle_escape()? {
                runtime.detector = Detector::CheckLive;
            }
            let t4 = Instant::now();
            step_trace::mark("commit");
            if std::env::var_os("INKSPREN_TRACE_DRAFT").is_some() {
                eprintln!(
                    "[draft-trace] pos={pos} width={} keep={keep} propose_us={} verify_us={} walk_us={} commit_us={}",
                    checked.width,
                    (t1 - t0).as_secs_f64() * 1e6,
                    (t2 - t1).as_secs_f64() * 1e6,
                    (t3 - t2).as_secs_f64() * 1e6,
                    (t4 - t3).as_secs_f64() * 1e6
                );
            }
            if keep > 0 {
                self.engine.tail().publish_draft(pos, &ids[..keep])?;
                step_trace::mark("published");
                self.pos = pos + keep;
                if grouped {
                    runtime.accepted += keep as u64;
                }
            }
            traced = (checked.width, keep);
            if grouped {
                let builds_after = self
                    .engine
                    .tail_ref()
                    .whole_decode
                    .verify
                    .as_ref()
                    .map_or(0, |v| v.builds);
                let step_ms = step_started.elapsed().as_secs_f64() * 1000.0;
                runtime.spec_width.observe(
                    pos,
                    paged,
                    checked.width,
                    keep,
                    step_ms,
                    builds_after > builds_before,
                    checked.conf,
                );
            }
            Ok(match next {
                None => Group::Stopped,
                Some(next) => Group::Progress { consumed: keep, next },
            })
        })();
        self.engine.draft = Some(runtime);
        step_trace::report(pos, traced.0, traced.1);
        result
    }
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Walk {
    pub keep: usize,
    pub next: Option<u32>,
}

/// Follow the target's selection from each consumed row. A callback stop leaves
/// that token pending and does not draw from its distribution.
pub(crate) fn walk<S>(
    state: &mut S,
    ids: &[u32],
    mut consume: impl FnMut(&mut S, u32, usize) -> bool,
    mut predict: impl FnMut(&mut S, usize) -> Result<u32>,
) -> Result<Walk> {
    for (row, &id) in ids.iter().enumerate() {
        if !consume(state, id, row) {
            return Ok(Walk { keep: row, next: None });
        }
        let next = predict(state, row)?;
        if ids.get(row + 1) != Some(&next) {
            return Ok(Walk { keep: row + 1, next: Some(next) });
        }
    }
    unreachable!("a verifier window always contains a root")
}

/// Lossless stochastic speculative walk: verifies each drafted token against its
/// target distribution via `verify_draft` (`min(1, p/q)` + residual bonus on reject),
/// and samples a bonus token from the final verified row when all drafts are accepted.
fn walk_rejection<S>(
    state: &mut S,
    ids: &[u32],
    mut consume: impl FnMut(&mut S, u32, usize) -> bool,
    mut check: impl FnMut(&mut S, usize, Option<u32>) -> Result<std::result::Result<(), u32>>,
) -> Result<Walk> {
    for (row, &id) in ids.iter().enumerate() {
        if !consume(state, id, row) {
            return Ok(Walk { keep: row, next: None });
        }
        if let Err(bonus) = check(state, row, ids.get(row + 1).copied())? {
            return Ok(Walk { keep: row + 1, next: Some(bonus) });
        }
    }
    unreachable!("a verifier window always contains a root")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sampled_walk_matches_scalar_selection_and_resume() {
        const ROWS: [[f32; 8]; WIDTH] = [
            [0.0, 1.7, 1.2, 0.1, -1.4, 0.7, 1.4, -4.0],
            [1.1, -8.0, 1.2, 0.1, 1.2, 1.7, -1.0, 0.4],
            [1.4, 0.1, 0.3, 1.0, 1.4, 1.1, 0.8, -8.0],
            [-3.0, 1.1, 1.5, 1.5, 0.7, 1.2, 1.3, -9.0],
            [0.5, -1.2, 1.6, 0.4, 1.3, -0.8, 0.9, -2.5],
            [-0.7, 1.4, -0.3, 1.8, 0.2, 1.1, -1.5, 0.6],
            [1.2, 0.8, -2.1, 0.5, 1.5, -0.4, 1.0, -3.2],
            [-1.8, 0.9, 1.1, -0.6, 0.3, 1.6, 1.4, -5.0],
        ];
        for seed in 0..32 {
            for (temperature, top_k, top_p, softcap) in [(1.0, 4, 0.95, 0.0), (0.61, 2, 0.5, 1.3), (1.47, 8, 1.0, 0.6)] {
                let sampler = || Sampler::new(temperature, top_k, top_p, softcap, seed);
                let mut scalar = sampler();
                // Start with a draw already made by the prompt or a previous turn.
                let root = scalar.sample(&ROWS[1]);
                let starting_rng = scalar.rng();
                let picks = ROWS.map(|row| scalar.sample(&row));
                for width in 1..=WIDTH {
                    for reject_at in 0..width {
                        for callback_stop in 0..=width {
                            let mut proposal: [u32; WIDTH] = std::array::from_fn(|i| {
                                if i == 0 { root } else { picks[i - 1] }
                            });
                            if reject_at + 1 < width {
                                proposal[reject_at + 1] = (picks[reject_at] + 1) % ROWS[0].len() as u32;
                            }
                            // Reference: ordinary single-token rollout stops before advancing an
                            // unconsumed offer, or after drawing the first off-proposal choice.
                            let rows_before_mismatch = reject_at + 1;
                            let committed = callback_stop.min(rows_before_mismatch);
                            let expected_pending = (callback_stop >= rows_before_mismatch).then(|| picks[reject_at]);
                            let offered = (committed + usize::from(expected_pending.is_none())).min(width);
                            let mut expected = sampler();
                            expected.set_rng(starting_rng);
                            for row in &ROWS[..committed] {
                                expected.sample(row);
                            }
                            let mut target = sampler();
                            target.set_rng(starting_rng);
                            let mut trace = (target, Vec::new(), Vec::new());
                            let got = walk(
                                &mut trace,
                                &proposal[..width],
                                |(_, offered, _), id, row| { offered.push(id); row != callback_stop },
                                |(sampler, _, rows), row| { rows.push(row); Ok(sampler.sample(&ROWS[row])) },
                            ).unwrap();
                            assert_eq!(got, Walk { keep: committed, next: expected_pending });
                            assert_eq!(trace.1, proposal[..offered]);
                            assert_eq!(trace.2, (0..committed).collect::<Vec<_>>());
                            // A new scheduler owner must resume from the advanced RNG, not seed/reset.
                            let mut resumed = sampler();
                            resumed.set_rng(trace.0.rng());
                            for row in ROWS.iter().cycle().take(16) {
                                assert_eq!(resumed.sample(row), expected.sample(row));
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Shard streams for the step trace: shard 0's and, under a split, shard 1's (the head shard).
#[cfg(all(feature = "rocm", feature = "iq3"))]
fn trace_streams(e: &Engine) -> [Option<Arc<crate::driver::Stream>>; 2] {
    [Some(e.device.stream.clone()), e.split.as_ref().map(|s| s.device.stream.clone())]
}

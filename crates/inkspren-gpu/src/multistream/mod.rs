use super::device::multistream::AdapterKernels;
use super::model::{EXT, NKV};

pub(crate) mod adapter;
#[cfg(feature = "rocm")]
pub(crate) mod runner;
use super::*;
use adapter::BoundAdapter;
use inkspren_core::implant::{FireTrace, ModelFingerprint, PatchPlan};
use inkspren_core::multistream::tick::{ChannelLayout, MsSamplerCfg, Row, TickOut, TickState, OUTPUTS};
use inkspren_core::multistream::webui::{AdapterMeta, MultistreamBackend};
use serde_json::{json, Value};

const INKLING_SILENCE: u32 = 200007;
const INKLING_EOM: u32 = 200010;
const INKLING_TOOL: u32 = 200049;
const INKLING_PEER: u32 = 200009;

/// Optional comma-separated extra KV-sparse token IDs (e.g. `INK_MS_SPARSE_IDS=200011`
/// to make `<sh_sil>` KV-sparse alongside `<l_sil>` for empirical ablations).
fn env_sparse_ids() -> Vec<u32> {
    std::env::var("INK_MS_SPARSE_IDS")
        .ok()
        .map(|s| {
            s.split(',')
                .filter_map(|tok| tok.trim().parse::<u32>().ok())
                .collect()
        })
        .unwrap_or_default()
}

pub(crate) struct NativeAdapter {
    pub path: String,
    pub spec: BoundAdapter,
    pub kernels: AdapterKernels,
}

// This opt-in dense FP16 schedule uses u32 device offsets; it never spills.
const MAX_KEYS: usize = 32768;

pub(super) struct TickReceipt {
    pub tick: u32,
    pub emitted: Vec<u32>,
    pub n_kv: usize,
    pub rows: Vec<Row>,
}

pub use inkspren_core::Scheduling;

fn scheduling_name(s: Scheduling) -> &'static str {
    match s {
        Scheduling::Adaptive => "adaptive",
        Scheduling::Strict => "strict",
    }
}

pub(super) struct Multistream {
    model: RuntimeModel,
    /// Declared before `device` so shard 1 drops first (see `Engine::split`).
    #[cfg(all(feature = "rocm", feature = "iq3"))]
    split: Option<schedule::Split>,
    device: Device,
    cache: Geometry,
    arena: Arena,
    prefill: PrefillPolicy,
    tokenizer: Tokenizer,
    clock: TickState,
    scheduling: Scheduling,
    cap: usize,
    broken: bool,
    extra_patches: Vec<String>,
    no_patch: bool,
}

impl Multistream {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn load_with_patches(
        path: &str,
        adapter: Option<&str>,
        cap: usize,
        ordinal: usize,
        layout: Option<ChannelLayout>,
        scheduling: Scheduling,
        explicit_patches: &[String],
        no_patch: bool,
    ) -> Result<Self> {
        if !(64..=MAX_KEYS).contains(&cap) {
            return Err(MultistreamGpuError::MaxKvOutOfRange {
                min: 64,
                max: MAX_KEYS,
            }
            .into());
        }
        if adapter.is_some() && layout.is_some() {
            return Err(MultistreamGpuError::AdapterOwnsLayout.into());
        }
        let model = RuntimeModel::load_runtime(path)?;
        let parsed = adapter
            .map(|p| -> Result<_> {
                Ok((
                    p.to_string(),
                    inkspren_core::multistream::imsa::Adapter::parse(fs::read(p)?).map_err(
                        |detail| MultistreamGpuError::InvalidAdapterArchive {
                            detail: detail.into(),
                        },
                    )?,
                ))
            })
            .transpose()?;
        Self::load_bound_inner(
            model,
            parsed,
            cap,
            ordinal,
            layout,
            scheduling,
            explicit_patches,
            no_patch,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn load_bound_inner(
        model: RuntimeModel,
        adapter: Option<(String, inkspren_core::multistream::imsa::Adapter)>,
        cap: usize,
        ordinal: usize,
        layout: Option<ChannelLayout>,
        scheduling: Scheduling,
        explicit_patches: &[String],
        no_patch: bool,
    ) -> Result<Self> {
        if model.uses_mixed_iq() {
            return Err(MultistreamGpuError::MixedIqUnsupported.into());
        }
        let silence = adapter
            .as_ref()
            .map_or(INKLING_SILENCE, |(_, raw)| raw.silence_id);
        let adapter_bytes = adapter.as_ref().map_or(0, |(_, raw)| raw.payload.len());
        let tokenizer = Tokenizer::load(&model.g);
        if (silence as usize >= model.n_vocab)
            || !tokenizer.is_special(silence)
            || tokenizer.eos == silence
        {
            return Err(MultistreamGpuError::MissingSilenceToken.into());
        }
        let layout = adapter
            .as_ref()
            .map(|(_, raw)| raw.layout.clone())
            .or(layout)
            .unwrap_or_else(ChannelLayout::legacy);
        let channels = layout.channels().len();
        let prefill = crate::prefill::resolve_profile(Profile::Fast, false);
        // Size the multistream arena to full prefill width (256 rows) so multi-tick
        // teacher-forced dumping hits full B256 WMMA throughput.
        let arena_rows = prefill.width().max(channels);
        assert!(channels <= prefill.width());
        let arena = Arena::new(8, model.output.rows as usize, arena_rows, Guidance::Hidden);
        let cache = Geometry::new(&model, cache::Encoding::Fp16);
        // Charge the growing shared cache against optional weight residency,
        // not admission. The minimum KV storage is small and grows as needed.
        let kv_workspace_bytes =
            cap * N_SLOT * 2 * NKV * model::HD * size_of::<u16>() + adapter_bytes;
        let open = |ordinal| {
            Self::open_shard(&model, &cache, arena, kv_workspace_bytes, channels, prefill, ordinal)
        };
        #[cfg(not(all(feature = "rocm", feature = "iq3")))]
        let (mut device, split) = (open(ordinal)?, Option::<schedule::Split>::None);
        #[cfg(all(feature = "rocm", feature = "iq3"))]
        let (device, split) = match driver::split_devices()? {
            None => (open(ordinal)?, None),
            Some(ordinals) => {
                let mut pair = driver::ShardPair::new(ordinals[0], ordinals[1])?;
                let transport = pair.select_transport(driver::TransportRequest::from_env())?;
                if transport != driver::PeerTransport::Dmabuf {
                    return Err(ScheduleError::UnsupportedOption {
                        option: "INK_ROCM_DEVICES",
                        requirement: "the pipeline split needs the dma-buf peer transport (INK_PEER_TRANSPORT=auto or dmabuf)",
                    }
                    .into());
                }
                // Up to nine vectors of a full 256-row chunk per crossing.
                pair.warm_crossing(9 * arena_rows * E * 4)?;
                eprintln!(
                    "[inkspren] pipeline split over GPU {} (shard 0) and GPU {} (shard 1), crossing at layer {}",
                    ordinals[0],
                    ordinals[1],
                    inkspren_core::traversal::SPLIT_LAYER
                );
                let shard = |index, pair: &driver::ShardPair| {
                    Device::load_shard(
                        &model,
                        arena,
                        channels * N_SLOT * NCH * 3,
                        cache.allocation(),
                        cache.encoding(),
                        kv_workspace_bytes,
                        prefill,
                        &inkspren_core::runtime::SparseOptions::default(),
                        index,
                        pair,
                    )
                };
                let first = shard(0, &pair)?;
                let second = shard(1, &pair)?;
                (first, Some(schedule::Split { device: second, pair, trace: None, cutoff: std::cell::RefCell::new(None) }))
            }
        };
        let (mut device, mut split) = (device, split);
        #[cfg(feature = "iq3")]
        if model.uses_packed_iq() && !device.uses_native_iq3_prefill() {
            return Err(MultistreamGpuError::RequiresNativeIq3Experts.into());
        }
        device.load_multistream_attention()?;
        if let Some(split) = split.as_mut() {
            split.device.load_multistream_attention()?;
            split.pair.sync()?;
        }


        let mut ms = Self {
            model,
            #[cfg(all(feature = "rocm", feature = "iq3"))]
            split,
            device,
            cache,
            arena,
            prefill,
            tokenizer,
            clock: TickState::with_layout(silence, cap, EXT, layout)
                .with_sparse_ids(env_sparse_ids()),
            scheduling,
            cap,
            broken: false,
            extra_patches: explicit_patches.to_vec(),
            no_patch,
        };
        ms.install_plan_with_raw(adapter, explicit_patches, no_patch)?;
        ms.sync_all()?;
        ms.warm_preamble()?;
        Ok(ms)
    }

    /// Opens the whole model on GPU `ordinal`, or with `INK_ROCM_DEVICES` set shard 0 of the
    /// split on its first device. Both shards run every multistream kernel; shard 1 also gets
    /// `load_multistream_attention` from the caller.
    #[allow(clippy::too_many_arguments)]
    fn open_shard(
        model: &RuntimeModel,
        cache: &Geometry,
        arena: Arena,
        kv_workspace_bytes: usize,
        channels: usize,
        prefill: PrefillPolicy,
        ordinal: usize,
    ) -> Result<Device> {
        Device::new(
            model,
            ordinal,
            arena,
            channels * N_SLOT * NCH * 3,
            cache.allocation(),
            cache.encoding(),
            kv_workspace_bytes,
            prefill,
            reload::Placement::Untracked,
        )
    }

    /// Runs `f` on shard 0 and then on shard 1 (state both replicas hold: KV, `cs`, `toks`,
    /// the patch plan and the adapter).
    fn each_shard(&mut self, mut f: impl FnMut(&mut Device) -> Result<()>) -> Result<()> {
        f(&mut self.device)?;
        #[cfg(all(feature = "rocm", feature = "iq3"))]
        if let Some(split) = self.split.as_mut() {
            f(&mut split.device)?;
        }
        Ok(())
    }

    /// Drains every shard's stream (the one device without a split).
    fn sync_all(&mut self) -> Result<()> {
        self.each_shard(|device| device.stream.synchronize().map_err(Into::into))
    }

    /// Grows the multistream FP16 KV to `required` keys on shard 0 and replays the same growth
    /// on shard 1, so both replicas keep one layout.
    fn reserve_kv(&mut self, required: usize) -> Result<()> {
        let before = self.cache.capacities_now();
        self.cache
            .reserve_multistream(required, self.cap, &mut self.device)?;
        #[cfg(all(feature = "rocm", feature = "iq3"))]
        if let Some(split) = self.split.as_mut() {
            let now = self.cache.capacities_now();
            if now != before && !self.cache.resize_replica(&mut split.device, before, now)? {
                return Err(ScheduleError::UnsupportedOption {
                    option: "INK_ROCM_DEVICES",
                    requirement: "shard 1 could not grow its KV replica",
                }
                .into());
            }
        }
        Ok(())
    }

    /// Stamps tick `tick` on the newly occupied key tape slots `range` of every shard.
    fn upload_ticks(&mut self, range: std::ops::Range<usize>, tick: i32) -> Result<()> {
        let ticks = [tick; inkspren_core::multistream::tick::MAX_CHANNELS];
        self.upload_tape(range, &ticks)
    }

    /// Uploads `ticks[..range.len()]` into the key tape slots `range` of every shard, growing
    /// both tapes first so they keep one layout.
    fn upload_tape(&mut self, range: std::ops::Range<usize>, ticks: &[i32]) -> Result<()> {
        let cap = self.cap;
        self.each_shard(|device| {
            device.reserve_tokens(range.end, cap)?;
            device
                .stream
                .memcpy_htod(
                    &ticks[..range.len()],
                    &mut device.toks.slice_mut(range.clone()),
                )
                .map_err(Into::into)
        })
    }

    /// The plan and the adapter are the same on both shards; the adapter payload is one
    /// buffer the kernels index with absolute offsets, so shard 1 gets its own copy.
    fn install_replica(
        &mut self,
        #[cfg(all(feature = "rocm", feature = "iq3"))] plan: &inkspren_core::implant::PatchPlan,
        #[cfg(all(feature = "rocm", feature = "iq3"))] adapter: Option<&str>,
    ) -> Result<()> {
        #[cfg(not(all(feature = "rocm", feature = "iq3")))]
        return Ok(());
        #[cfg(all(feature = "rocm", feature = "iq3"))]
        if let Some(split) = self.split.as_mut() {
            split.device.set_patch_plan(&self.model, plan.clone())?;
            if let Some(path) = adapter {
                let raw = inkspren_core::multistream::imsa::Adapter::parse(fs::read(path)?)
                    .map_err(|detail| MultistreamGpuError::InvalidAdapterArchive {
                        detail: detail.into(),
                    })?;
                split.device.attach_imsa_raw(&self.model, path.to_string(), raw)?;
            }
        }
        Ok(())
    }

    fn install_plan_with_raw(
        &mut self,
        adapter: Option<(String, inkspren_core::multistream::imsa::Adapter)>,
        explicit_patches: &[String],
        no_patch: bool,
    ) -> Result<()> {
        let fp = ModelFingerprint::from_gguf(&self.model.g);
        let non_imsa: Vec<String> = explicit_patches
            .iter()
            .filter(|s| !s.trim().starts_with("imsa:"))
            .cloned()
            .collect();
        let plan = PatchPlan::resolve_for_cli("multistream", &non_imsa, no_patch, &fp)
            .map_err(|detail| ImplantGpuError::PatchPlan {
                detail: detail.into(),
            })?;
        for (name, reason) in &plan.skipped {
            eprintln!("[implant] skipped {name:?} (incompatible): {reason}");
        }
        self.device.set_patch_plan(&self.model, plan.clone())?;
        let adapter_path = adapter.as_ref().map(|(path, _)| path.clone());
        if let Some((path, raw)) = adapter {
            self.device.attach_imsa_raw(&self.model, path, raw)?;
        }
        self.install_replica(&plan, adapter_path.as_deref())?;
        let active = self.device.patch_plan();
        if !active.is_empty() {
            eprintln!(
                "[implant] active: {} (cache_key=0x{:016x})",
                active.summary(),
                self.device.patch_cache_key()
            );
        }
        Ok(())
    }

    #[cfg(feature = "rocm")]
    pub(super) fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }

    pub(super) fn layout(&self) -> &ChannelLayout {
        self.clock.layout()
    }

    #[cfg(feature = "rocm")]
    pub(super) fn clone_tokenizer(&self) -> Tokenizer {
        self.tokenizer.clone()
    }

    pub(super) fn report_config(&self) -> Value {
        let ad = self.device.imsa_adapter();
        json!({"backend":driver::BACKEND_NAME,"guidance":if self.arena.loopcd_reference.is_some(){"Hidden"}else{"Off"},
            "profile":"Fast","mode":if self.layout() == &ChannelLayout::legacy() {"seven-channel"} else {"multistream"},"channels":self.layout().json(),"kv":"fp16-compact","scheduling":scheduling_name(self.scheduling),"n_vocab":self.model.n_vocab,
            "silence_id":self.silence(),"eom_id":ad.map_or(INKLING_EOM,|a|a.spec.raw.eom_id),"eos_id":self.tokenizer.eos,
            "max_kv":self.cap,"adapter":ad.map(|a|json!({"native_framing":a.spec.raw.native_framing,"lora_alpha":a.spec.raw.lora_alpha})),
            "patch_cache_key":format!("0x{:016x}", self.device.patch_cache_key()),
            "output_initialisation":"silence-feedback; greedy independent outputs"})
    }

    pub(super) fn reset(&mut self) -> Result<()> {
        self.each_shard(|device| {
            device.reset_implants()?;
            device.reset()
        })?;
        self.sync_all()?;
        self.clock.reset();
        self.broken = false;
        self.warm_preamble()
    }

    fn silence(&self) -> u32 {
        self.device
            .imsa_adapter()
            .map_or(INKLING_SILENCE, |a| a.spec.raw.silence_id)
    }

    /// `INK_TRACE_LOGITS=1`: FNV-1a hash of every projected output head's logits row after the
    /// forward of `tick` (the `Engine::trace_logits` unit, read where the head ran).
    fn trace_logits(&self, tick: u32, logits: &[Vec<f32>]) {
        if std::env::var_os("INK_TRACE_LOGITS").is_none() {
            return;
        }
        for (head, row) in logits.iter().enumerate() {
            eprintln!("[trace-logits] tick={tick} head={head} hash={:016x}", crate::logits_hash(row));
        }
    }

    fn warm_preamble(&mut self) -> Result<()> {
        let preamble = self.device.imsa_adapter().and_then(|ad| {
            if ad.spec.raw.native_framing && !ad.spec.raw.preamble.is_empty() {
                Some(ad.spec.raw.preamble.clone())
            } else {
                None
            }
        });
        if let Some(pre) = preamble {
            let ids = self.tokenizer.encode(&pre, true);
            let mut input = vec![None; self.layout().inputs().len()];
            let silence = vec![self.silence(); self.layout().outputs().len()];
            for id in ids {
                input[0] = Some(id);
                self.step_inner(&input, Some(&silence), false)?;
            }
        }
        Ok(())
    }

    #[cfg(any(feature = "rocm", test))]
    pub(super) fn step(&mut self, inputs: &[Option<u32>]) -> Result<TickReceipt> {
        Ok(self.step_inner(inputs, None, true)?.0)
    }

    /// Teacher-forced tick that returns pre-head `f32[E]` hidden vectors for every output slot,
    /// skipping the 200k-vocab matvec so GPU 1 can produce training features at full native speed.
    #[cfg(feature = "rocm")]
    pub(super) fn step_teacher_hidden(
        &mut self,
        inputs: &[Option<u32>],
        teacher: &[u32],
    ) -> Result<(TickReceipt, Vec<Vec<f32>>)> {
        if inputs.len() != self.layout().inputs().len()
            || teacher.len() != self.layout().outputs().len()
        {
            return Err(MultistreamGpuError::TickAxisMismatch.into());
        }
        if self.broken {
            return Err(MultistreamGpuError::ResetRequiredAfterFailure.into());
        }
        if inputs
            .iter()
            .flatten()
            .chain(teacher.iter())
            .any(|&token| token as usize >= self.model.n_vocab)
        {
            return Err(MultistreamGpuError::InputTokenOutOfVocab.into());
        }
        let plan = self
            .clock
            .plan(inputs)
            .map_err(inkspren_core::CoreError::from)?;
        let tick_i32 =
            i32::try_from(plan.tick).map_err(|_| MultistreamGpuError::TickCounterExhausted)?;
        self.reserve_kv(plan.key_count)?;
        if plan.key_count != plan.past_keys {
            self.upload_ticks(plan.past_keys..plan.key_count, tick_i32)?;
        }
        self.broken = true;
        let mut step = Step::new(
            &self.model,
            &mut self.device,
            self.split.as_mut(),
            &self.cache,
            self.arena,
            self.prefill,
        );
        let strict =
            (self.scheduling == Scheduling::Strict).then_some(self.clock.layout().channels().len());
        let hiddens = step.multistream_tick_hidden(&plan, strict)?;
        self.broken = false;
        let emitted = teacher.to_vec();
        self.clock.commit(&plan, &emitted);
        let receipt = TickReceipt {
            tick: plan.tick,
            n_kv: plan.key_count,
            rows: plan.rows,
            emitted,
        };
        Ok((receipt, hiddens))
    }

    /// Teacher-forced tick that taps Layer-23 pre-`wo` cut tensors for every active row,
    /// enabling Stage 2 joint Layer-23 backbone LoRA + readout training on GPU 0.
    #[cfg(feature = "rocm")]
    pub(super) fn step_teacher_l23_cut(
        &mut self,
        inputs: &[Option<u32>],
        teacher: &[u32],
    ) -> Result<(TickReceipt, Vec<crate::schedule::Layer23CutRow>)> {
        if inputs.len() != self.layout().inputs().len()
            || teacher.len() != self.layout().outputs().len()
        {
            return Err(MultistreamGpuError::TickAxisMismatch.into());
        }
        if self.broken {
            return Err(MultistreamGpuError::ResetRequiredAfterFailure.into());
        }
        if inputs
            .iter()
            .flatten()
            .chain(teacher.iter())
            .any(|&token| token as usize >= self.model.n_vocab)
        {
            return Err(MultistreamGpuError::InputTokenOutOfVocab.into());
        }
        let plan = self
            .clock
            .plan(inputs)
            .map_err(inkspren_core::CoreError::from)?;
        let tick_i32 =
            i32::try_from(plan.tick).map_err(|_| MultistreamGpuError::TickCounterExhausted)?;
        self.reserve_kv(plan.key_count)?;
        if plan.key_count != plan.past_keys {
            self.upload_ticks(plan.past_keys..plan.key_count, tick_i32)?;
        }
        self.broken = true;
        let mut step = Step::new(
            &self.model,
            &mut self.device,
            self.split.as_mut(),
            &self.cache,
            self.arena,
            self.prefill,
        );
        let strict =
            (self.scheduling == Scheduling::Strict).then_some(self.clock.layout().channels().len());
        let cuts = step.multistream_tick_l23_cut(&plan, strict)?;
        self.broken = false;
        let emitted = teacher.to_vec();
        self.clock.commit(&plan, &emitted);
        let receipt = TickReceipt {
            tick: plan.tick,
            n_kv: plan.key_count,
            rows: plan.rows,
            emitted,
        };
        Ok((receipt, cuts))
    }

    /// Teacher-forced single tick tapping intermediate backbone state (`CodaCut` or `Loop2Cut`).
    #[cfg(feature = "rocm")]
    pub(super) fn step_teacher_state_cut(
        &mut self,
        inputs: &[Option<u32>],
        teacher: &[u32],
        mode: crate::schedule::MsTickMode,
    ) -> Result<(TickReceipt, Vec<crate::schedule::StateCutRow>)> {
        if inputs.len() != self.layout().inputs().len()
            || teacher.len() != self.layout().outputs().len()
        {
            return Err(MultistreamGpuError::TickAxisMismatch.into());
        }
        if self.broken {
            return Err(MultistreamGpuError::ResetRequiredAfterFailure.into());
        }
        if inputs
            .iter()
            .flatten()
            .chain(teacher.iter())
            .any(|&token| token as usize >= self.model.n_vocab)
        {
            return Err(MultistreamGpuError::InputTokenOutOfVocab.into());
        }
        let plan = self
            .clock
            .plan(inputs)
            .map_err(inkspren_core::CoreError::from)?;
        let tick_i32 =
            i32::try_from(plan.tick).map_err(|_| MultistreamGpuError::TickCounterExhausted)?;
        self.reserve_kv(plan.key_count)?;
        if plan.key_count != plan.past_keys {
            self.upload_ticks(plan.past_keys..plan.key_count, tick_i32)?;
        }
        self.broken = true;
        let mut step = Step::new(
            &self.model,
            &mut self.device,
            self.split.as_mut(),
            &self.cache,
            self.arena,
            self.prefill,
        );
        let strict =
            (self.scheduling == Scheduling::Strict).then_some(self.clock.layout().channels().len());
        let cuts = step.multistream_tick_state_cut(&plan, mode, strict)?;
        self.broken = false;
        let emitted = teacher.to_vec();
        self.clock.commit(&plan, &emitted);
        let receipt = TickReceipt {
            tick: plan.tick,
            n_kv: plan.key_count,
            rows: plan.rows,
            emitted,
        };
        Ok((receipt, cuts))
    }

    /// Multi-tick teacher-forced chunk step for Stage 1 (`--dump-features`).
    /// Plans and commits all ticks in the chunk, runs one B256 WMMA chunk forward,
    /// and returns per-tick `(TickReceipt, Vec<Vec<f32>>)` outputs.
    #[cfg(feature = "rocm")]
    pub(super) fn step_chunk_hidden(
        &mut self,
        chunk: &[(Vec<Option<u32>>, Vec<u32>)],
    ) -> Result<Vec<(TickReceipt, Vec<Vec<f32>>)>> {
        self.step_chunk_inner(chunk, false).map(|(h, _)| h)
    }

    /// Multi-tick teacher-forced chunk step for Stage 2 (`--dump-lora-cut`).
    #[cfg(feature = "rocm")]
    pub(super) fn step_chunk_l23_cut(
        &mut self,
        chunk: &[(Vec<Option<u32>>, Vec<u32>)],
    ) -> Result<Vec<(TickReceipt, Vec<crate::schedule::Layer23CutRow>)>> {
        self.step_chunk_inner(chunk, true).map(|(_, c)| c)
    }

    /// Multi-tick teacher-forced chunk step tapping intermediate backbone state
    /// (`CodaCut` before L18 or `Loop2Cut` before Pass 2 L6).
    #[cfg(feature = "rocm")]
    pub(super) fn step_chunk_state_cut(
        &mut self,
        chunk: &[(Vec<Option<u32>>, Vec<u32>)],
        mode: crate::schedule::MsTickMode,
    ) -> Result<Vec<(TickReceipt, Vec<crate::schedule::StateCutRow>)>> {
        if chunk.is_empty() {
            return Ok(Vec::new());
        }
        if self.broken {
            return Err(MultistreamGpuError::ResetRequiredAfterFailure.into());
        }
        let n_in = self.layout().inputs().len();
        let n_out = self.layout().outputs().len();
        let mut plans = Vec::with_capacity(chunk.len());
        let mut tick_stamps: Vec<(usize, usize, i32)> = Vec::new();
        for (inputs, teacher) in chunk {
            if inputs.len() != n_in || teacher.len() != n_out {
                return Err(MultistreamGpuError::TickAxisMismatch.into());
            }
            if inputs
                .iter()
                .flatten()
                .chain(teacher.iter())
                .any(|&token| token as usize >= self.model.n_vocab)
            {
                return Err(MultistreamGpuError::InputTokenOutOfVocab.into());
            }
            let plan = self
                .clock
                .plan(inputs)
                .map_err(inkspren_core::CoreError::from)?;
            let tick_i32 =
                i32::try_from(plan.tick).map_err(|_| MultistreamGpuError::TickCounterExhausted)?;
            if plan.key_count != plan.past_keys {
                tick_stamps.push((plan.past_keys, plan.key_count, tick_i32));
            }
            self.clock.commit(&plan, teacher);
            plans.push(plan);
        }
        let max_key_count = plans.last().unwrap().key_count;
        self.reserve_kv(max_key_count)?;
        if let Some(&(first_k, _, _)) = tick_stamps.first() {
            let last_k = tick_stamps.last().unwrap().1;
            let mut host_ticks = vec![0i32; last_k - first_k];
            for &(s, e, tv) in &tick_stamps {
                for slot in s..e {
                    host_ticks[slot - first_k] = tv;
                }
            }
            self.upload_tape(first_k..last_k, &host_ticks)?;
        }
        let flat_rows: Vec<Row> = plans.iter().flat_map(|p| p.rows.iter().copied()).collect();
        self.broken = true;
        let strict =
            (self.scheduling == Scheduling::Strict).then_some(self.clock.layout().channels().len());
        let mut step = Step::new(
            &self.model,
            &mut self.device,
            self.split.as_mut(),
            &self.cache,
            self.arena,
            self.prefill,
        );
        let cuts_per_tick = step.multistream_chunk_state_cut(&plans, &flat_rows, mode, strict)?;
        self.broken = false;
        let mut out = Vec::with_capacity(plans.len());
        for ((plan, (_, teacher)), cuts) in
            plans.into_iter().zip(chunk.iter()).zip(cuts_per_tick)
        {
            out.push((
                TickReceipt {
                    tick: plan.tick,
                    n_kv: plan.key_count,
                    rows: plan.rows,
                    emitted: teacher.clone(),
                },
                cuts,
            ));
        }
        Ok(out)
    }

    #[cfg(feature = "rocm")]
    #[allow(clippy::type_complexity)]
    fn step_chunk_inner(
        &mut self,
        chunk: &[(Vec<Option<u32>>, Vec<u32>)],
        l23_cut: bool,
    ) -> Result<(
        Vec<(TickReceipt, Vec<Vec<f32>>)>,
        Vec<(TickReceipt, Vec<crate::schedule::Layer23CutRow>)>,
    )> {
        if chunk.is_empty() {
            return Ok((Vec::new(), Vec::new()));
        }
        if self.broken {
            return Err(MultistreamGpuError::ResetRequiredAfterFailure.into());
        }
        let n_in = self.layout().inputs().len();
        let n_out = self.layout().outputs().len();
        let mut plans = Vec::with_capacity(chunk.len());
        let mut tick_stamps: Vec<(usize, usize, i32)> = Vec::new();
        for (inputs, teacher) in chunk {
            if inputs.len() != n_in || teacher.len() != n_out {
                return Err(MultistreamGpuError::TickAxisMismatch.into());
            }
            if inputs
                .iter()
                .flatten()
                .chain(teacher.iter())
                .any(|&token| token as usize >= self.model.n_vocab)
            {
                return Err(MultistreamGpuError::InputTokenOutOfVocab.into());
            }
            let plan = self
                .clock
                .plan(inputs)
                .map_err(inkspren_core::CoreError::from)?;
            let tick_i32 =
                i32::try_from(plan.tick).map_err(|_| MultistreamGpuError::TickCounterExhausted)?;
            if plan.key_count != plan.past_keys {
                tick_stamps.push((plan.past_keys, plan.key_count, tick_i32));
            }
            self.clock.commit(&plan, teacher);
            plans.push(plan);
        }
        let max_key_count = plans.last().unwrap().key_count;
        self.reserve_kv(max_key_count)?;
        if let Some(&(first_k, _, _)) = tick_stamps.first() {
            let last_k = tick_stamps.last().unwrap().1;
            let mut host_ticks = vec![0i32; last_k - first_k];
            for &(s, e, tv) in &tick_stamps {
                for slot in s..e {
                    host_ticks[slot - first_k] = tv;
                }
            }
            self.upload_tape(first_k..last_k, &host_ticks)?;
        }
        let flat_rows: Vec<Row> = plans.iter().flat_map(|p| p.rows.iter().copied()).collect();
        self.broken = true;
        let strict =
            (self.scheduling == Scheduling::Strict).then_some(self.clock.layout().channels().len());
        let mut step = Step::new(
            &self.model,
            &mut self.device,
            self.split.as_mut(),
            &self.cache,
            self.arena,
            self.prefill,
        );
        if l23_cut {
            let cuts_per_tick = step.multistream_chunk_l23_cut(&plans, &flat_rows, strict)?;
            self.broken = false;
            let mut out = Vec::with_capacity(plans.len());
            for ((plan, (_, teacher)), cuts) in
                plans.into_iter().zip(chunk.iter()).zip(cuts_per_tick)
            {
                out.push((
                    TickReceipt {
                        tick: plan.tick,
                        n_kv: plan.key_count,
                        rows: plan.rows,
                        emitted: teacher.clone(),
                    },
                    cuts,
                ));
            }
            Ok((Vec::new(), out))
        } else {
            let hiddens_per_tick = step.multistream_chunk_hidden(&plans, &flat_rows, strict)?;
            self.broken = false;
            let mut out = Vec::with_capacity(plans.len());
            for ((plan, (_, teacher)), hiddens) in
                plans.into_iter().zip(chunk.iter()).zip(hiddens_per_tick)
            {
                out.push((
                    TickReceipt {
                        tick: plan.tick,
                        n_kv: plan.key_count,
                        rows: plan.rows,
                        emitted: teacher.clone(),
                    },
                    hiddens,
                ));
            }
            Ok((out, Vec::new()))
        }
    }

    fn step_inner(
        &mut self,
        inputs: &[Option<u32>],
        forced: Option<&[u32]>,
        project: bool,
    ) -> Result<(TickReceipt, Vec<Vec<f32>>)> {
        let (receipt, logits, _sil_probs) = self.step_with_sampler(inputs, forced, None, project)?;
        Ok((receipt, logits))
    }

    fn step_with_sampler(
        &mut self,
        inputs: &[Option<u32>],
        forced: Option<&[u32]>,
        sampler: Option<&mut MsSamplerCfg>,
        project: bool,
    ) -> Result<(TickReceipt, Vec<Vec<f32>>, Vec<f32>)> {
        if inputs.len() != self.layout().inputs().len()
            || forced.is_some_and(|ids| ids.len() != self.layout().outputs().len())
        {
            return Err(MultistreamGpuError::TickAxisMismatch.into());
        }
        if self.broken {
            return Err(MultistreamGpuError::ResetRequiredAfterFailure.into());
        }
        if inputs
            .iter()
            .flatten()
            .any(|&token| token as usize >= self.model.n_vocab)
        {
            return Err(MultistreamGpuError::InputTokenOutOfVocab.into());
        }
        let plan = self
            .clock
            .plan(inputs)
            .map_err(inkspren_core::CoreError::from)?;
        let tick_i32 =
            i32::try_from(plan.tick).map_err(|_| MultistreamGpuError::TickCounterExhausted)?;
        self.reserve_kv(plan.key_count)?;
        if plan.key_count != plan.past_keys {
            self.upload_ticks(plan.past_keys..plan.key_count, tick_i32)?;
        }
        // Don't commit the host clock if a launch/readback fails. Convolution
        // may already have advanced on the device, so refuse another tick until reset.
        self.broken = true;
        let mut step = Step::new(
            &self.model,
            &mut self.device,
            self.split.as_mut(),
            &self.cache,
            self.arena,
            self.prefill,
        );
        let strict =
            (self.scheduling == Scheduling::Strict).then_some(self.clock.layout().channels().len());
        let mut logits = step.multistream_tick(&plan, project, strict)?;
        self.trace_logits(plan.tick, &logits);
        let mut sil_probs = vec![0.0f32; self.layout().outputs().len()];
        let sil = self.silence();
        let emitted = match (forced, sampler) {
            (Some(ids), _) => ids.to_vec(),
            (None, Some(s)) => {
                let mut next = vec![sil; logits.len()];
                for (i, row) in logits.iter_mut().enumerate() {
                    let (tok, sp) = s
                        .sample_one(row, self.model.softcap, sil)
                        .ok_or(MultistreamGpuError::NonFiniteLogits)?;
                    next[i] = tok;
                    sil_probs[i] = sp;
                }
                next
            }
            (None, None) => sample_heads(&logits, self.model.softcap)?,
        };
        self.broken = false;
        self.clock.commit(&plan, &emitted);
        let receipt = TickReceipt {
            tick: plan.tick,
            n_kv: plan.key_count,
            rows: plan.rows,
            emitted,
        };
        Ok((receipt, logits, sil_probs))
    }
}

impl MultistreamBackend for Multistream {
    fn adapter_meta(&self) -> AdapterMeta {
        if let Some(ad) = self.device.imsa_adapter() {
            let name = std::path::Path::new(&ad.path)
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("adapter")
                .to_string();
            AdapterMeta {
                name,
                silence_id: ad.spec.raw.silence_id,
                eom_id: ad.spec.raw.eom_id,
                tool_id: ad.spec.raw.tool_id,
                peer_id: ad.spec.raw.peer_id,
                native_framing: ad.spec.raw.native_framing,
                preamble: ad.spec.raw.preamble.clone(),
            }
        } else {
            AdapterMeta {
                name: "base".to_string(),
                silence_id: INKLING_SILENCE,
                eom_id: INKLING_EOM,
                tool_id: INKLING_TOOL,
                peer_id: INKLING_PEER,
                native_framing: false,
                preamble: String::new(),
            }
        }
    }

    fn cur_tick(&self) -> u32 {
        self.clock.tick()
    }

    fn kv_len(&self) -> usize {
        self.clock.key_ticks().len()
    }

    fn kv_near_full(&self) -> bool {
        self.clock.key_ticks().len() + self.layout().channels().len() >= self.cap
    }

    fn mem_bytes(&self) -> usize {
        let kv_bytes = self.clock.key_ticks().len() * N_SLOT * 2 * NKV * model::HD * size_of::<u16>();
        let ad_bytes = self
            .device
            .imsa_adapter()
            .map_or(0, |a| a.spec.raw.payload.len());
        kv_bytes + ad_bytes + self.arena.allocation_words() * size_of::<f32>()
    }

    fn reset(&mut self) -> std::result::Result<(), String> {
        Multistream::reset(self).map_err(|e| e.to_string())
    }

    fn warm_preamble(&mut self, preamble_toks: &[u32]) -> std::result::Result<(), String> {
        let mut input = vec![None; self.layout().inputs().len()];
        let silence = vec![self.silence(); self.layout().outputs().len()];
        for &id in preamble_toks {
            input[0] = Some(id);
            self.step_inner(&input, Some(&silence), false)
                .map_err(|e| e.to_string())?;
        }
        Ok(())
    }

    fn swap_adapter(&mut self, path: &str) -> std::result::Result<(), String> {
        let raw = inkspren_core::multistream::imsa::Adapter::parse(
            fs::read(path).map_err(|e| e.to_string())?,
        )
        .map_err(|e| e.to_string())?;
        if raw.layout != *self.layout() {
            return Err(format!(
                "adapter {path} has a different channel layout than the active session"
            ));
        }
        let silence = raw.silence_id;
        let layout = raw.layout.clone();
        let extra = self.extra_patches.clone();
        let no_patch = self.no_patch;
        self.install_plan_with_raw(Some((path.to_string(), raw)), &extra, no_patch)
            .map_err(|e| e.to_string())?;
        self.clock = TickState::with_layout(silence, self.cap, EXT, layout)
            .with_sparse_ids(env_sparse_ids());
        Multistream::reset(self).map_err(|e| e.to_string())
    }

    fn step_tick(
        &mut self,
        inputs: [Option<u32>; 3],
        sampler: &mut MsSamplerCfg,
    ) -> std::result::Result<TickOut, String> {
        if self.layout().inputs().len() != 3 || self.layout().outputs().len() != OUTPUTS {
            return Err("WebUI requires the 7-channel multistream layout (3 inputs, 4 outputs)".into());
        }
        let t0 = Instant::now();
        let (receipt, _, sil_probs_vec) = self
            .step_with_sampler(&inputs, None, Some(sampler), true)
            .map_err(|e| e.to_string())?;
        let emitted: [u32; OUTPUTS] = receipt
            .emitted
            .try_into()
            .map_err(|_| "unexpected multistream output count")?;
        let sil_probs: [f32; OUTPUTS] = sil_probs_vec
            .try_into()
            .map_err(|_| "unexpected multistream silence-prob count")?;
        Ok(TickOut {
            tick: receipt.tick,
            inputs,
            emitted,
            sil_probs,
            n_kv: receipt.n_kv,
            active_m: receipt.rows.len(),
            elapsed_ms: t0.elapsed().as_secs_f64() * 1e3,
        })
    }

    fn read_implant_trace(&self) -> Option<FireTrace> {
        self.device.read_implant_trace().ok()
    }
}

fn sample_heads(logits: &[Vec<f32>], softcap_value: f32) -> Result<Vec<u32>> {
    let mut next = vec![0; logits.len()];
    for (row, out) in logits.iter().zip(&mut next) {
        // The cap is monotonic: only a raw record can win, and it is capped once.
        let mut best_raw = f32::NEG_INFINITY;
        let mut best = f32::NEG_INFINITY;
        for (i, &v) in row.iter().enumerate() {
            if !v.is_finite() {
                return Err(MultistreamGpuError::NonFiniteLogits.into());
            }
            if v > best_raw {
                best_raw = v;
                let value = softcap(v, softcap_value);
                if value > best {
                    best = value;
                    *out = i as u32;
                }
            }
        }
    }
    Ok(next)
}

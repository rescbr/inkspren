//! GPU runtime execution layer for the unified [`inkspren_core::implant::PatchPlan`].
//!
//! Owned directly by [`crate::device::Device`] so every implant (including
//! `loop-escape`, `loopcd`, sparse writers, and custom JSON manifests) executes
//! identically on both `Q4_K_M` and `IQ3_XXS`, across both ROCm and CUDA.

pub(crate) mod persona;
pub mod policy_head;
pub(crate) mod signal_bus;
#[cfg(all(feature = "rocm", feature = "iq3"))]
mod speculation;
mod writer_trial;

use self::persona::GpuPersona;
use self::signal_bus::SignalBus;
use super::driver::{Buffer, Function, LaunchConfig, PushKernelArg, Stream};
use super::model::{RuntimeModel, E, HD, NH, N_PHYS as NL};
use inkspren_core::implant::tables::{
    AXIS_U, CHANNELS, COEFFS, EXPERTS, ORTH_V, TAU_ALL, TAU_P3, WSP_K, WSP_WIDTH,
};
use super::Result;
use inkspren_core::implant::{FireTrace, HookMask, HookSite, PatchPlan, PatchSpec, VisitFilter};
use std::sync::Arc;

const MAX_AMP_TOKENS: usize = 4096;

/// Verify-trial staging width for the writer sidecar; must equal
/// `verify_graph::WIDTH` (checked where the trial is compiled).
const STAGE_WIDTH: usize = 8;
#[cfg(all(feature = "rocm", feature = "iq3"))]
const _: () = assert!(STAGE_WIDTH == crate::schedule::verify_graph::WIDTH);

fn build_head_scales(heads: &[(u8, u8)], scale: f32) -> ([f32; NL * NH], [u8; NL]) {
    let mut scales = [1.0f32; NL * NH];
    for &(l, h) in heads {
        let li = l as usize;
        let hi = h as usize;
        if li < NL && hi < NH {
            scales[li * NH + hi] = scale;
        }
    }
    let scaled_heads = std::array::from_fn(|layer| scales[layer * NH..(layer + 1) * NH].iter().filter(|&&v| v != 1.0).count() as u8);
    (scales, scaled_heads)
}

#[cfg_attr(not(feature = "iq3"), allow(dead_code))]
struct GpuSparseSensor {
    name: String,
    layer_idx: usize,
    layer: usize,
    slot: usize,
    tau: f32,
    decay: f32,
    signal_slot: u32,
    trigger_slot: u32,
}

#[cfg_attr(not(feature = "iq3"), allow(dead_code))]
struct GpuSparseWriter {
    name: String,
    visits: VisitFilter,
    alpha: f32,
    rectified: bool,
    orth: bool,
    tau_override: Option<[f32; 2]>,
}

/// Request-owned writer diagnostic accumulators: `[eval, triggered]` per layer
/// table plus the per-layer sum of |amp| over triggered writes. Swapped with the
/// per-sequence `SignalState` like the bus planes.
#[cfg_attr(not(feature = "iq3"), allow(dead_code))]
pub(crate) struct WriterDiag {
    counts: Buffer<u32>,
    amps: Buffer<f32>,
}

struct GpuAttnActuator {
    name: String,
    visits: VisitFilter,
    gate: Option<(u32, f32)>,
    fire_slot: u32,
    heads: Vec<(u8, u8)>,
    head_scales: Buffer<f32>,
    scaled_heads: [u8; NL],
}

#[cfg_attr(not(feature = "iq3"), allow(dead_code))]
struct SparseKernels {
    sensor_fn: Function,
    #[cfg(all(feature = "rocm", feature = "iq3"))]
    excitation_fn: Function,
    #[cfg(all(feature = "rocm", feature = "iq3"))]
    fold_trial_fn: Function,
    #[cfg(all(feature = "rocm", feature = "iq3"))]
    publish_trial_fn: Function,
    #[cfg(all(feature = "rocm", feature = "iq3"))]
    scale_trial_fn: Function,
    attn_fn: Function,
    amp_fn: Function,
    sub_fn: Function,
    amp_trial_fn: Function,
    writer_fold_fn: Function,
    writer_publish_fn: Function,
    experts: [Buffer<u32>; 2],
    channels: [Buffer<u32>; 2],
    coeffs: [Buffer<f32>; 2],
    axis_u: [Buffer<f32>; 2],
    orth_v: [Buffer<f32>; 2],
    amp_buf: Buffer<f32>,
}

impl SparseKernels {
    fn load(stream: &Arc<Stream>) -> Result<Self> {
        const _: () = assert!(WSP_WIDTH == E);
        const _: () = assert!(NH == 24 && HD == 128);
        let ctx = stream.context();
        let module = crate::driver::load_module(
            ctx,
            include_bytes!(concat!(env!("OUT_DIR"), "/wsp_sparse.module")),
        )?;
        Ok(Self {
            sensor_fn: module.load_function("k_implant_sparse_sensor")?,
            #[cfg(all(feature = "rocm", feature = "iq3"))]
            excitation_fn: module.load_function("k_implant_sparse_excitation")?,
            #[cfg(all(feature = "rocm", feature = "iq3"))]
            fold_trial_fn: module.load_function("k_implant_fold_trial")?,
            #[cfg(all(feature = "rocm", feature = "iq3"))]
            publish_trial_fn: module.load_function("k_implant_publish_trial")?,
            #[cfg(all(feature = "rocm", feature = "iq3"))]
            scale_trial_fn: module.load_function("k_implant_attn_scale_trial")?,
            attn_fn: module.load_function("k_implant_attn_scale")?,
            amp_fn: module.load_function("k_wsp_sparse_amp")?,
            sub_fn: module.load_function("k_wsp_sparse_sub")?,
            amp_trial_fn: module.load_function("k_wsp_sparse_amp_trial")?,
            writer_fold_fn: module.load_function("k_implant_writer_fold_trial")?,
            writer_publish_fn: module.load_function("k_implant_writer_publish_trial")?,
            experts: [
                stream.clone_htod(&EXPERTS[0])?,
                stream.clone_htod(&EXPERTS[1])?,
            ],
            channels: [
                stream.clone_htod(&CHANNELS[0])?,
                stream.clone_htod(&CHANNELS[1])?,
            ],
            coeffs: [
                stream.clone_htod(&COEFFS[0])?,
                stream.clone_htod(&COEFFS[1])?,
            ],
            axis_u: [
                stream.clone_htod(&AXIS_U[0])?,
                stream.clone_htod(&AXIS_U[1])?,
            ],
            orth_v: [
                stream.clone_htod(&ORTH_V[0])?,
                stream.clone_htod(&ORTH_V[1])?,
            ],
            amp_buf: stream.alloc_zeros(MAX_AMP_TOKENS)?,
        })
    }
}

/// Live GPU patch stack attached to [`crate::device::Device`].
pub(crate) struct GpuPatchStack {
    plan: PatchPlan,
    hook_mask: HookMask,
    cache_key: u64,
    loopcd_alpha: Option<f32>,
    think_compress_coda: Option<inkspren_core::implant::ThinkCompressConfig>,
    bus: SignalBus,
    kernels: Option<SparseKernels>,
    sensors: Vec<GpuSparseSensor>,
    writers: Vec<GpuSparseWriter>,
    attn_actuators: Vec<GpuAttnActuator>,
    persona: Option<(String, GpuPersona)>,
    #[cfg(any(feature = "rocm", feature = "cuda"))]
    imsa: Option<super::multistream::NativeAdapter>,
    pb_dirty: bool,
    policy_signal_slot: Option<u32>,
    cycle_target_slot: Option<u32>,
    cycle_strength: u8,
    cycle: signal_bus::CycleEscape,
    writer_diag: Option<WriterDiag>,
    writer_tx: Option<writer_trial::WriterTrial>,
    #[cfg(all(feature = "rocm", feature = "iq3"))]
    transaction: Option<speculation::Transaction>,
}

impl GpuPatchStack {
    pub fn new(stream: &Arc<Stream>, plan: PatchPlan) -> Result<Self> {
        let bus = SignalBus::new(stream)?;
        let mut stack = Self {
            plan: PatchPlan::default(),
            hook_mask: HookMask::EMPTY,
            cache_key: 0,
            loopcd_alpha: None,
            think_compress_coda: None,
            bus,
            kernels: None,
            sensors: Vec::new(),
            writers: Vec::new(),
            attn_actuators: Vec::new(),
            persona: None,
            #[cfg(any(feature = "rocm", feature = "cuda"))]
            imsa: None,
            pb_dirty: false,
            policy_signal_slot: None,
            cycle_target_slot: None,
            cycle_strength: 2,
            cycle: signal_bus::CycleEscape::default(),
            writer_diag: None,
            writer_tx: None,
            #[cfg(all(feature = "rocm", feature = "iq3"))]
            transaction: None,
        };
        stack.set_plan(stream, None, plan)?;
        Ok(stack)
    }

    pub fn plan(&self) -> &PatchPlan {
        &self.plan
    }

    #[cfg(all(feature = "serve", all(feature = "rocm", feature = "iq3")))]
    pub(crate) fn new_signal_state(&self, stream: &Arc<Stream>) -> Result<Option<signal_bus::SignalState>> {
        if !self.has_signal_state() {
            return Ok(None);
        }
        signal_bus::SignalState::new(stream, !self.writers.is_empty()).map(Some)
    }

    #[cfg(all(feature = "serve", all(feature = "rocm", feature = "iq3")))]
    pub(crate) fn swap_signal_state(&mut self, state: &mut signal_bus::SignalState) {
        self.bus.swap_state(state);
        std::mem::swap(&mut self.writer_diag, &mut state.writer_diag);
        std::mem::swap(&mut self.cycle, &mut state.cycle);
    }

    /// Address of the signal values on `stream`'s shard, when the plan installed any signal.
    #[cfg(all(feature = "rocm", feature = "iq3"))]
    pub(crate) fn signal_values_address(&self, stream: &Arc<Stream>) -> Option<u64> {
        self.bus.values_address(stream)
    }

    #[cfg(all(feature = "serve", all(feature = "rocm", feature = "iq3")))]
    pub(crate) fn has_signal_state(&self) -> bool {
        self.bus.has_state() || !self.writers.is_empty()
    }

    #[cfg(all(feature = "rocm", feature = "iq3"))]
    fn bind_transaction(&mut self, stream: &Arc<Stream>) -> Result<()> {
        self.writer_tx = writer_trial::WriterTrial::bind(stream, &self.writers)?;
        self.transaction = speculation::Transaction::bind(
            stream,
            &self.sensors,
            &self.attn_actuators,
            |layer| self.persona_verify_fires(layer),
        )?;
        Ok(())
    }


    #[cfg(feature = "serve")]
    pub(crate) fn prefill_mutates_signal_state(&self) -> bool {
        self.attn_actuators.iter().any(|act| act.visits.matches(0, false))
    }

    pub fn cache_key(&self) -> u64 {
        self.cache_key
    }

    pub fn loopcd_alpha(&self) -> Option<f32> {
        self.loopcd_alpha
    }

    pub fn think_compress_coda(&self) -> Option<&inkspren_core::implant::ThinkCompressConfig> {
        self.think_compress_coda.as_ref()
    }

    pub fn has_persona(&self) -> bool {
        self.persona.is_some()
    }

    /// Whether a wide prefill chunk runs implant hooks that touch device state beyond the
    /// chunk (sparse writers, persona projections). Attention-head actuators and decode
    /// sensors do not: the former are skipped by their bounds guard on wide row offsets, the
    /// latter need a generation step.
    pub(crate) fn has_wide_prefill_hooks(&self) -> bool {
        self.persona.is_some() || !self.writers.is_empty()
    }

    #[cfg(any(feature = "rocm", feature = "cuda"))]
    pub(crate) fn imsa(&self) -> Option<&super::multistream::NativeAdapter> {
        self.imsa.as_ref()
    }

    #[cfg(any(feature = "rocm", feature = "cuda"))]
    pub fn has_imsa(&self) -> bool {
        self.imsa.is_some()
    }

    #[cfg(any(feature = "rocm", feature = "cuda"))]
    pub fn attach_imsa_raw(
        &mut self,
        stream: &Arc<Stream>,
        model: &RuntimeModel,
        pb_live: &mut Buffer<u8>,
        path: String,
        raw: inkspren_core::multistream::imsa::Adapter,
    ) -> Result<()> {
        let spec = super::multistream::adapter::BoundAdapter::validate(raw, model)?;
        let kernels = super::device::multistream::AdapterKernels::load(stream, &spec.raw.payload)?;
        self.imsa = Some(super::multistream::NativeAdapter {
            path: path.clone(),
            spec,
            kernels,
        });
        let patch = PatchSpec::MultistreamImsa {
            name: "multistream-imsa".to_string(),
            path,
        };
        self.plan
            .active
            .retain(|b| !b.patches.iter().any(|p| matches!(p, PatchSpec::MultistreamImsa { .. })));
        self.plan.active.push(inkspren_core::implant::PatchBundle {
            name: "multistream-imsa".to_string(),
            on_incompatible: inkspren_core::implant::OnIncompatible::Error,
            compat: inkspren_core::implant::CompatRequirement::default(),
            patches: vec![patch],
        });
        self.hook_mask = self.plan.hook_mask();
        self.cache_key = self.plan.cache_key();
        self.sync_pb(stream, model, pb_live)
    }

    pub fn has_persona_attn_proj(&self, layer: usize) -> bool {
        self.persona
            .as_ref()
            .is_some_and(|(_, p)| p.has_attn_proj(layer))
    }

    pub fn has_persona_wo(&self, layer: usize) -> bool {
        self.persona.as_ref().is_some_and(|(_, p)| p.has_wo(layer))
    }

    pub fn has_persona_moe(&self, layer: usize) -> bool {
        self.persona.as_ref().is_some_and(|(_, p)| p.has_moe(layer))
    }

    /// Telemetry exposure for the trial transaction: `(fire_slot, per-scalar-row
    /// counted launches)` at `layer` when the persona hooks launch there, so the
    /// fold can replay accepted rows without the trial kernels touching the bus.
    pub fn persona_verify_fires(&self, layer: usize) -> Option<(u32, u32)> {
        self.persona
            .as_ref()
            .and_then(|(_, p)| p.verify_fires(layer))
    }

    #[inline]
    pub fn has_pre_attn_hooks(&self) -> bool {
        !self.attn_actuators.is_empty() && self.hook_mask.contains(HookSite::PreAttnOutProj)
    }

    #[inline]
    pub fn has_moe_sensors(&self) -> bool {
        !self.sensors.is_empty() && self.hook_mask.contains(HookSite::PostMoeExperts)
    }

    /// Rebuilds `Device::pb` once from immutable `model.pb`: host `.imsa` and persona
    /// structural deltas, one upload, then the persona BF16 merge on top of that upload.
    /// Restores base `model.pb` if nothing is active.
    pub fn sync_pb(
        &mut self,
        stream: &Arc<Stream>,
        model: &RuntimeModel,
        pb_live: &mut Buffer<u8>,
    ) -> Result<()> {
        #[cfg(any(feature = "rocm", feature = "cuda"))]
        let has_imsa = self.imsa.is_some();
        #[cfg(not(any(feature = "rocm", feature = "cuda")))]
        let has_imsa = false;
        let has_persona = self.persona.is_some();
        if !has_imsa && !has_persona {
            if self.pb_dirty {
                stream.memcpy_htod(&model.pb, pb_live)?;
                self.pb_dirty = false;
            }
            return Ok(());
        }
        let mut live_host = model.pb.clone();
        #[cfg(any(feature = "rocm", feature = "cuda"))]
        if let Some(imsa) = &self.imsa {
            imsa.spec.apply_pb(model, &mut live_host);
        }
        if let Some((_, p)) = &self.persona {
            p.apply_pb_host(model, &mut live_host);
        }
        stream.memcpy_htod(&live_host, pb_live)?;
        if let Some((_, p)) = &self.persona {
            p.merge_pb_bf16(stream, model, pb_live)?;
        }
        self.pb_dirty = true;
        Ok(())
    }

    #[allow(dead_code)]
    pub fn record_policy_verdict(&mut self, stream: &Arc<Stream>, verdict: f32) -> Result<()> {
        if let Some(slot) = self.policy_signal_slot {
            self.bus.write_signal(stream, slot, verdict)?;
        }
        Ok(())
    }

    /// Hot-update a live numeric parameter (`mix`, `strength`, `parts`, `scale`, `thresh`,
    /// `alpha`, `tau`, `decay`) without reloading the GGUF. Updates device state and `cache_key()`.
    #[allow(dead_code)]
    pub fn set_param(
        &mut self,
        stream: &Arc<Stream>,
        model: Option<&RuntimeModel>,
        mut pb_live: Option<&mut Buffer<u8>>,
        patch_name: &str,
        key: &str,
        value: f32,
    ) -> Result<bool> {
        let changed = self
            .plan
            .set_param(patch_name, key, value)
            .map_err(|detail| crate::ImplantGpuError::PatchPlan {
                detail: detail.into(),
            })?;
        if !changed {
            return Ok(false);
        }
        self.cache_key = self.plan.cache_key();
        // Propagate updated parameters to live GPU structs.
        let mut need_sync_pb = false;
        for p in self.plan.patches() {
            match p {
                PatchSpec::LoopCd { alpha } => {
                    self.loopcd_alpha = Some(*alpha);
                }
                PatchSpec::ThinkCompressCoda(cfg) => {
                    self.think_compress_coda = Some(cfg.clone());
                }
                PatchSpec::SparseMoeSensor {
                    name, tau, decay, ..
                } => {
                    for s in &mut self.sensors {
                        if s.name == *name {
                            s.tau = *tau;
                            s.decay = *decay;
                        }
                    }
                }
                PatchSpec::SparseMoeWriter { name, alpha, .. } => {
                    for w in &mut self.writers {
                        if w.name == *name {
                            w.alpha = *alpha;
                        }
                    }
                }
                PatchSpec::AttnHeadScale {
                    name,
                    scale,
                    gate,
                    ..
                } if name == patch_name || self.plan.active.iter().any(|b| b.name == patch_name) => {
                    for act in &mut self.attn_actuators {
                        if act.name == *name {
                            if key == "scale" {
                                let (scales, scaled_heads) =
                                    build_head_scales(&act.heads, *scale);
                                stream.memcpy_htod(&scales, &mut act.head_scales)?;
                                act.scaled_heads = scaled_heads;
                            }
                            if matches!(key, "thresh" | "gt") {
                                if let (Some((_, gt)), Some(g)) = (&mut act.gate, gate) {
                                    *gt = g.gt;
                                }
                            }
                        }
                    }
                }
                PatchSpec::PersonaBlend {
                    name,
                    mix,
                    strength,
                    parts,
                    ..
                } => {
                    if let Some((pname, gp)) = self.persona.as_mut() {
                        if pname == name {
                            gp.mix = *mix;
                            gp.strength = *strength;
                            gp.parts = *parts;
                            need_sync_pb = true;
                        }
                    }
                }
                _ => {}
            }
        }
        if need_sync_pb {
            if let (Some(m), Some(pb)) = (model, pb_live.as_mut()) {
                self.sync_pb(stream, m, pb)?;
            }
        }
        #[cfg(all(feature = "rocm", feature = "iq3"))]
        self.bind_transaction(stream)?;
        Ok(true)
    }

    pub fn set_plan(
        &mut self,
        stream: &Arc<Stream>,
        model: Option<&RuntimeModel>,
        plan: PatchPlan,
    ) -> Result<()> {
        self.bus.clear_registry(stream)?;
        self.sensors.clear();
        self.writers.clear();
        self.attn_actuators.clear();
        self.persona = None;
        #[cfg(any(feature = "rocm", feature = "cuda"))]
        {
            self.imsa = None;
        }
        self.policy_signal_slot = None;
        self.loopcd_alpha = None;
        self.think_compress_coda = None;

        let needs_kernels = plan.patches().any(|p| {
            matches!(
                p,
                PatchSpec::SparseMoeSensor { .. }
                    | PatchSpec::SparseMoeWriter { .. }
                    | PatchSpec::AttnHeadScale { .. }
                    | PatchSpec::PersonaBlend { .. }
            )
        });
        if needs_kernels && self.kernels.is_none() {
            self.kernels = Some(SparseKernels::load(stream)?);
        }
        for patch in plan.patches() {
            match patch {
                PatchSpec::LoopCd { alpha } => {
                    self.loopcd_alpha = Some(*alpha);
                }
                PatchSpec::ThinkCompressCoda(cfg) => {
                    self.think_compress_coda = Some(cfg.clone());
                }
                PatchSpec::SparseMoeSensor {
                    name,
                    layer,
                    slot,
                    tau,
                    decay,
                    out_signal,
                } => {
                    let layer_idx = match *layer {
                        16 => 0,
                        17 => 1,
                        other => {
                            return Err(crate::ImplantGpuError::UnsupportedSensorLayer {
                                name: name.as_str().into(),
                                layer: other as u8,
                            }
                            .into())
                        }
                    };
                    let signal_slot = self.bus.intern_signal(out_signal)?;
                    let trigger_slot = self.bus.intern_sensor(name)?;
                    self.sensors.push(GpuSparseSensor {
                        name: name.clone(),
                        layer_idx,
                        layer: *layer,
                        slot: *slot,
                        tau: *tau,
                        decay: *decay,
                        signal_slot,
                        trigger_slot,
                    });
                }
                PatchSpec::SparseMoeWriter {
                    name,
                    visits,
                    alpha,
                    rectified,
                    orth,
                    tau_override,
                } => {
                    self.writers.push(GpuSparseWriter {
                        name: name.clone(),
                        visits: *visits,
                        alpha: *alpha,
                        rectified: *rectified,
                        orth: *orth,
                        tau_override: *tau_override,
                    });
                }
                PatchSpec::AttnHeadScale {
                    name,
                    visits,
                    scale,
                    gate,
                    heads,
                } => {
                    let (scales, scaled_heads) = build_head_scales(heads, *scale);
                    let gate_slot = match gate {
                        Some(g) => Some((self.bus.intern_signal(&g.signal)?, g.gt)),
                        None => None,
                    };
                    let fire_slot = self.bus.intern_actuator(name)?;
                    let head_scales = stream.clone_htod(&scales)?;
                    self.attn_actuators.push(GpuAttnActuator {
                        name: name.clone(),
                        visits: *visits,
                        gate: gate_slot,
                        fire_slot,
                        heads: heads.clone(),
                        head_scales,
                        scaled_heads,
                    });
                }
                PatchSpec::PolicyCircuit { .. } => {
                    self.policy_signal_slot = Some(self.bus.intern_signal("policy.verdict")?);
                }
                PatchSpec::MultistreamImsa { path, .. } => {
                    #[cfg(any(feature = "rocm", feature = "cuda"))]
                    {
                        let m = model.ok_or(crate::ImplantGpuError::MissingModel)?;
                        let raw = inkspren_core::multistream::imsa::Adapter::parse(std::fs::read(path)?)
                            .map_err(|detail| crate::MultistreamGpuError::InvalidAdapterArchive {
                                detail: detail.into(),
                            })?;
                        let spec = super::multistream::adapter::BoundAdapter::validate(raw, m)?;
                        let kernels =
                            super::device::multistream::AdapterKernels::load(stream, &spec.raw.payload)?;
                        self.imsa = Some(super::multistream::NativeAdapter {
                            path: path.clone(),
                            spec,
                            kernels,
                        });
                    }
                    #[cfg(not(any(feature = "rocm", feature = "cuda")))]
                    {
                        let _ = (path, model);
                    }
                }
                PatchSpec::PersonaBlend {
                    name,
                    eris_path,
                    ziz_path,
                    mix,
                    strength,
                    parts,
                } => {
                    let fire_slot = self.bus.intern_actuator(name)?;
                    let gp = GpuPersona::load(
                        stream,
                        eris_path,
                        ziz_path,
                        *mix,
                        *strength,
                        *parts,
                        fire_slot,
                    )?;
                    self.persona = Some((name.clone(), gp));
                }
            }
        }

        if !self.writers.is_empty() && self.writer_diag.is_none() {
            self.writer_diag = Some(WriterDiag {
                counts: stream.alloc_zeros(4)?,
                amps: stream.alloc_zeros(2)?,
            });
        }
        if let Some(d) = self.writer_diag.as_mut() {
            stream.memset_zeros(&mut d.counts)?;
            stream.memset_zeros(&mut d.amps)?;
        }

        self.hook_mask = plan.hook_mask();
        self.cache_key = plan.cache_key();
        self.plan = plan;
        self.refresh_cycle_target();
        self.cycle.reset();
        #[cfg(all(feature = "rocm", feature = "iq3"))]
        self.bind_transaction(stream)?;
        Ok(())
    }

    pub fn set_loop_break_strength(&mut self, strength: u8) {
        self.cycle_strength = strength.min(3);
        self.refresh_cycle_target();
    }

    fn refresh_cycle_target(&mut self) {
        self.cycle_target_slot = if self.cycle_strength >= 2 {
            self.attn_actuators
                .iter()
                .find_map(|a| a.gate.map(|(slot, _)| slot))
        } else {
            None
        };
    }

    pub fn observe_committed_token(&mut self, token: u32) {
        if self.cycle_target_slot.is_some() {
            self.cycle.observe_with_strength(token, self.cycle_strength);
        }
    }

    pub fn flush_cycle_escape(&mut self, stream: &Arc<Stream>) -> Result<bool> {
        let Some(slot) = self.cycle_target_slot else {
            return Ok(false);
        };
        if !self.cycle.take_armed() {
            return Ok(false);
        }
        // Pulse the gated loop signal above threshold (5.0 decays to <1.0 in ~16 steps at 0.90).
        self.bus.write_signal(stream, slot, 5.0)?;
        Ok(true)
    }

    pub fn take_cycle_ban_token(&mut self) -> Option<u32> {
        if self.cycle_target_slot.is_none() || self.cycle_strength < 3 {
            return None;
        }
        self.cycle.take_banned_token()
    }

    pub fn reset_session(&mut self, stream: &Arc<Stream>) -> Result<()> {
        self.bus.reset(stream)?;
        self.cycle.reset();
        if let Some(d) = self.writer_diag.as_mut() {
            stream.memset_zeros(&mut d.counts)?;
            stream.memset_zeros(&mut d.amps)?;
        }
        Ok(())
    }

    pub fn read_fire_trace(&self, stream: &Arc<Stream>) -> Result<FireTrace> {
        let (signals, mut sensor_triggers, actuator_fires) = self.bus.snapshot(stream)?;
        if self.cycle.triggers > 0 {
            sensor_triggers.insert("cycle-escape".into(), self.cycle.triggers);
        }
        if self.cycle.escalated_bans > 0 {
            sensor_triggers.insert("cycle-escape-ban".into(), self.cycle.escalated_bans);
        }
        let mut writer_triggers = [0u32; 2];
        if let Some(d) = &self.writer_diag {
            let mut counts = [0u32; 4];
            stream.memcpy_dtoh(&d.counts, &mut counts)?;
            writer_triggers = [counts[1], counts[3]];
        }
        Ok(FireTrace {
            signals,
            sensor_triggers,
            actuator_fires,
            writer_triggers,
        })
    }

    #[cfg(all(feature = "serve", all(feature = "rocm", feature = "iq3")))]
    pub(crate) fn has_writers(&self) -> bool {
        !self.writers.is_empty()
    }

    /// True when a trial writer fires on this `(layer, slot)` as a decode visit.
    /// Only this condition may unbundle the fused post for a trial; stock
    /// sensor-only visits keep the established grouped post arithmetic.
    pub fn trial_writers_active(&self, layer: usize, slot: usize) -> bool {
        matches!(layer, 16 | 17) && self.writers.iter().any(|w| w.visits.matches(slot, true))
    }

    /// True if any sensor or writer needs the unbundled post-MoE hook on this visit.
    pub fn moe_hook_active(&self, layer: usize, slot: usize, generation: bool) -> bool {
        if !self.hook_mask.contains(HookSite::PostMoeExperts) {
            return false;
        }
        if self
            .sensors
            .iter()
            .any(|s| generation && s.layer == layer && s.slot == slot)
        {
            return true;
        }
        if matches!(layer, 16 | 17)
            && self
                .writers
                .iter()
                .any(|w| w.visits.matches(slot, generation))
        {
            return true;
        }
        if generation && self.has_persona_moe(layer) {
            return true;
        }
        false
    }

    /// Runs `PostAttnProj` (Dual-Persona Q/K/V/Gate/Rel/Sink LoRA) right after
    /// `attention_projections`. `trial` swaps in the uncounted kernels so a
    /// speculative trial leaves the live bus untouched.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn run_post_attn_proj(
        &mut self,
        stream: &Arc<Stream>,
        arena: &mut Buffer<f32>,
        layer: usize,
        row_base: u32,
        row_stride: u32,
        tokens: u32,
        xin: [u32; 3],
        q_off: u32,
        gate_off: u32,
        rel_off: u32,
        sink_off: u32,
        k_off: u32,
        v_off: u32,
        trial: bool,
    ) -> Result<()> {
        if tokens == 0 || !self.hook_mask.contains(HookSite::PostAttnProj) {
            return Ok(());
        }
        let Some((_, persona)) = self.persona.as_mut() else {
            return Ok(());
        };
        unsafe {
            persona.apply_attn_projs(
                stream,
                arena,
                (!trial).then(|| &mut self.bus.actuator_fires),
                layer,
                row_base,
                row_stride,
                tokens,
                xin,
                q_off,
                gate_off,
                rel_off,
                sink_off,
                k_off,
                v_off,
            )
        }
    }

    /// Runs `PostAttnOutProj` (Dual-Persona `wo` LoRA) right after unbundled `wo`
    /// projection and before `k_attn_post_chunk`. `trial` swaps in the uncounted
    /// kernels for a speculative trial.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn run_post_attn_out_proj(
        &mut self,
        stream: &Arc<Stream>,
        arena: &mut Buffer<f32>,
        layer: usize,
        x_base_off: u32,
        y_base_off: u32,
        row_stride: u32,
        tokens: u32,
        trial: bool,
    ) -> Result<()> {
        if tokens == 0 || !self.hook_mask.contains(HookSite::PostAttnOutProj) {
            return Ok(());
        }
        let Some((_, persona)) = self.persona.as_mut() else {
            return Ok(());
        };
        unsafe {
            persona.apply_wo(
                stream,
                arena,
                (!trial).then(|| &mut self.bus.actuator_fires),
                layer,
                x_base_off,
                y_base_off,
                row_stride,
                tokens,
            )
        }
    }

    /// Runs `PostMoeExperts` Dual-Persona MoE down LoRA (`a2 -> b2`) on decode.
    #[cfg_attr(not(feature = "iq3"), allow(dead_code))]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn run_moe_persona_decode(
        &mut self,
        stream: &Arc<Stream>,
        arena: &mut Buffer<f32>,
        act_buf: &Buffer<f32>,
        layer: usize,
        routes_off: u32,
        act_off: u32,
        y_off: u32,
    ) -> Result<()> {
        if !self.hook_mask.contains(HookSite::PostMoeExperts) {
            return Ok(());
        }
        let Some((_, persona)) = self.persona.as_mut() else {
            return Ok(());
        };
        unsafe {
            persona.apply_moe_down_decode(
                stream,
                arena,
                act_buf,
                &mut self.bus.actuator_fires,
                layer,
                routes_off,
                act_off,
                y_off,
            )
        }
    }

    /// Runs the grouped speculative-trial persona MoE down (`a2 -> b2`) for every
    /// trial row between the native reduce and the post convolution. The trial
    /// kernels count nothing; the transaction folds [`Self::persona_verify_fires`]
    /// per accepted row instead.
    #[cfg_attr(not(feature = "iq3"), allow(dead_code))]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn run_moe_persona_trial(
        &mut self,
        stream: &Arc<Stream>,
        arena: &mut Buffer<f32>,
        act_buf: &Buffer<f32>,
        layer: usize,
        routes_off: u32,
        routes_stride: i32,
        y_off: u32,
        tokens: u32,
    ) -> Result<()> {
        if !self.hook_mask.contains(HookSite::PostMoeExperts) {
            return Ok(());
        }
        let Some((_, persona)) = self.persona.as_mut() else {
            return Ok(());
        };
        unsafe {
            persona.apply_moe_down_trial(
                stream,
                arena,
                act_buf,
                layer,
                routes_off,
                routes_stride,
                y_off,
                tokens,
            )
        }
    }

    /// Runs `PreAttnOutProj` (`ar.attn_g` head-scaling) before `wo` projection.
    /// Zero overhead when no attention-head actuator targets this `(layer, slot, generation)`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn run_pre_attn_out_proj(
        &mut self,
        stream: &Arc<Stream>,
        arena: &mut Buffer<f32>,
        layer: usize,
        slot: usize,
        generation: bool,
        base_off: u32,
        row_stride: u32,
        tokens: u32,
    ) -> Result<()> {
        if tokens == 0 || !self.hook_mask.contains(HookSite::PreAttnOutProj) {
            return Ok(());
        }
        let Some(k) = &self.kernels else {
            return Ok(());
        };
        // Guard against out-of-bounds prefill chunks.
        let last_end = (base_off as usize)
            + (tokens.saturating_sub(1) as usize) * (row_stride as usize)
            + NH * HD;
        if last_end > arena.len() {
            return Ok(());
        }
        let layer_u32 = layer as u32;
        for act in &self.attn_actuators {
            if act.scaled_heads[layer] == 0 || !act.visits.matches(slot, generation) {
                continue;
            }
            let (use_gate, sig_slot, gate_gt) = match act.gate {
                Some((slot_id, gt)) => (1u32, slot_id, gt),
                None => (0u32, 0u32, 0.0f32),
            };
            unsafe {
                stream
                    .launch_builder(&k.attn_fn)
                    .arg(&mut *arena)
                    .arg(&act.head_scales)
                    .arg(&self.bus.values)
                    .arg(&mut self.bus.actuator_fires)
                    .arg(&layer_u32)
                    .arg(&base_off)
                    .arg(&row_stride)
                    .arg(&use_gate)
                    .arg(&sig_slot)
                    .arg(&act.fire_slot)
                    .arg(&gate_gt)
                    .launch(LaunchConfig {
                        grid_dim: (NH as u32, tokens, 1),
                        block_dim: (HD as u32, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
            }
        }
        Ok(())
    }

    /// Runs `PostMoeExperts` sensors on a single decode token — works identically
    /// for IQ3 (separate `act_buf` at `act_off = 0`) AND Q4 (in-arena `arena` at `act_off = row_base + ar.act`).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn run_moe_sensors_decode(
        &mut self,
        stream: &Arc<Stream>,
        arena: &Buffer<f32>,
        act_buf: &Buffer<f32>,
        layer: usize,
        slot: usize,
        routes_off: u32,
        act_off: u32,
    ) -> Result<()> {
        if self.sensors.is_empty() {
            return Ok(());
        }
        let Some(k) = &self.kernels else {
            return Ok(());
        };
        for s in &self.sensors {
            if s.layer != layer || s.slot != slot {
                continue;
            }
            let li = s.layer_idx;
            unsafe {
                stream
                    .launch_builder(&k.sensor_fn)
                    .arg(arena)
                    .arg(act_buf)
                    .arg(&k.experts[li])
                    .arg(&k.channels[li])
                    .arg(&k.coeffs[li])
                    .arg(&mut self.bus.values)
                    .arg(&mut self.bus.sensor_triggers)
                    .arg(&routes_off)
                    .arg(&act_off)
                    .arg(&s.signal_slot)
                    .arg(&s.trigger_slot)
                    .arg(&s.tau)
                    .arg(&s.decay)
                    .launch(LaunchConfig {
                        grid_dim: (1, 1, 1),
                        block_dim: (WSP_K as u32, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
            }
        }
        Ok(())
    }

    /// Runs `PostMoeExperts` sparse rank-1 FFN writers (IQ3 path). With `trial`
    /// set, the rows are a verify trial: stats-free amplitudes stage into the
    /// sidecar for the fold, the sub write touches only trial scratch, and the
    /// live diagnostics wait for `writer_trial_publish`.
    #[cfg_attr(not(feature = "iq3"), allow(dead_code))]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn run_moe_writers(
        &mut self,
        stream: &Arc<Stream>,
        arena: &mut Buffer<f32>,
        act: &Buffer<f32>,
        layer: usize,
        slot: usize,
        generation: bool,
        trial: bool,
        first: u32,
        post_rows: u32,
        routes_off: u32,
        y_off: u32,
        stride: i32,
    ) -> Result<()> {
        if post_rows == 0 || !self.writers.iter().any(|w| w.visits.matches(slot, generation || trial)) {
            return Ok(());
        }
        let layer_idx = match layer {
            16 => 0usize,
            17 => 1usize,
            _ => return Ok(()),
        };
        if (post_rows as usize) > MAX_AMP_TOKENS {
            return Err(crate::ImplantGpuError::RowsExceedLimit {
                kind: "implant post",
                rows: post_rows as usize,
                limit: MAX_AMP_TOKENS,
            }
            .into());
        }
        let Some(k) = self.kernels.as_mut() else {
            return Ok(());
        };
        let mut sidecar = if trial {
            Some(
                self.writer_tx
                    .as_mut()
                    .ok_or(crate::ImplantGpuError::MissingTrialSidecar)?,
            )
        } else {
            None
        };
        let mut diag = if trial {
            None
        } else {
            Some(
                self.writer_diag
                    .as_mut()
                    .ok_or(crate::ImplantGpuError::MissingDiagnostics)?,
            )
        };
        let li_u32 = layer_idx as u32;
        let nwriters = self.writers.len();
        for (writer_idx, w) in self.writers.iter().enumerate() {
            if !w.visits.matches(slot, generation || trial) {
                continue;
            }
            let rectified_u32 = u32::from(w.rectified);
            let default_taus = match w.visits {
                VisitFilter::DecodePass3 => TAU_P3,
                _ => TAU_ALL,
            };
            let tau = if w.rectified {
                w.tau_override.unwrap_or(default_taus)[layer_idx]
            } else {
                0.0
            };
            let dir = if w.orth {
                &k.orth_v[layer_idx]
            } else {
                &k.axis_u[layer_idx]
            };
            unsafe {
                // Repeated loop visits use distinct staging rows.
                let mut staged = if let Some(tx) = sidecar.as_mut() {
                    let base = (slot * nwriters + writer_idx) * STAGE_WIDTH;
                    Some(tx.staged.slice_mut(base..base + STAGE_WIDTH))
                } else {
                    None
                };
                let mut amp =
                    stream.launch_builder(if trial { &k.amp_trial_fn } else { &k.amp_fn });
                amp.arg(&*arena)
                    .arg(act)
                    .arg(&k.experts[layer_idx])
                    .arg(&k.channels[layer_idx])
                    .arg(&k.coeffs[layer_idx]);
                if let Some(view) = staged.as_mut() {
                    amp.arg(view);
                } else {
                    let diag = diag.as_mut().expect("live writer diagnostics without a trial sidecar");
                    amp.arg(&mut k.amp_buf)
                        .arg(&mut diag.counts)
                        .arg(&mut diag.amps);
                }
                amp.arg(&first).arg(&routes_off).arg(&stride);
                if !trial {
                    amp.arg(&li_u32);
                }
                amp.arg(&rectified_u32).arg(&w.alpha).arg(&tau);
                amp.launch(LaunchConfig {
                    grid_dim: (post_rows, 1, 1),
                    block_dim: (WSP_K as u32, 1, 1),
                    shared_mem_bytes: 0,
                })?;
                let mut sub = stream.launch_builder(&k.sub_fn);
                sub.arg(&mut *arena);
                if let Some(view) = staged.as_mut() {
                    sub.arg(view);
                } else {
                    sub.arg(&k.amp_buf);
                }
                sub.arg(dir)
                    .arg(&first)
                    .arg(&y_off)
                    .arg(&stride)
                    .launch(LaunchConfig {
                        grid_dim: ((E / 128) as u32, post_rows, 1),
                        block_dim: (128, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
            }
        }
        Ok(())
    }
}

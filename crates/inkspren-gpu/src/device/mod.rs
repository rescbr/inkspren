use super::arena::Arena;
use super::KernelId;
use super::cache::{
    fence_for_drop, DedicatedBuffer, DenseKv, Encoding, Geometry, PrefixLayout, PrefixPlane,
};
use super::decode_graph::{DecodeGraph, GraphBuilder};
use super::embedding::EmbeddingStage;
#[cfg(all(feature = "rocm", feature = "iq3"))]
use super::iq3_bridge::{Bridge, BridgeApi};
use super::model::{
    RuntimeModel, E, EMBED_SET, LOOP_END, LOOP_START, NEXP, N_PHYS, N_SLOT,
    OUTPUT_SET, TOPK,
};
#[cfg(feature = "iq3")]
use super::model::FF;
use super::prefill::PrefillPolicy;
use super::kernel::Kernels;
use super::{abi::ArgPack, reload, Result};
use inkspren_core::traversal::shard_of;
#[cfg(feature = "iq3")]
use super::{
    iq3_dispatch::{ExpertRows, PostOffsets, stack_span},
    model::{Iq3Experts, RuntimeExperts},
    native_experts::NativeExperts,
    prefill::iq3_switch,
};
use crate::driver::{
    self, Buffer, Context, DevicePtr, Function, HostPrefix, LaunchConfig, PushKernelArg, ReadBack,
    Stream, read_back,
};
use std::{path::PathBuf, sync::Arc};

#[cfg(any(feature = "rocm", feature = "cuda"))]
pub(super) mod multistream;
#[cfg(feature = "q4")]
mod q4_integer;
#[cfg(all(feature = "rocm", feature = "iq3"))]
pub(super) mod whole_decode;
#[cfg(all(feature = "rocm", feature = "iq3"))]
pub(super) mod draft_taps;
#[cfg(feature = "q4")]
use q4_integer::{q4_integer_enabled, q4_integer_words, Q4Integer};
#[cfg(all(feature = "cuda", feature = "q4"))]
pub(crate) use q4_integer::Q4_DOWN_WORDS;

const GIB: usize = 1 << 30;
const RESERVE: usize = 2 * GIB;
const DRIVER_HEADROOM: usize = GIB / 2;
const MODULES: &[(&[u8], &[KernelId])] = &[
    (
        include_bytes!(concat!(env!("OUT_DIR"), "/state.module")),
        &[
            KernelId::Embed,
            KernelId::EmbedIq4Xs,
            KernelId::EmbedBatch,
            KernelId::EmbedIq4XsBatch,
            KernelId::Mix,
            KernelId::CtrlApply,
            KernelId::Norm,
            KernelId::Topk,
            KernelId::TopkBatch,
            KernelId::GatherRoutes,
            KernelId::Argmax1,
            KernelId::Argmax2,
            KernelId::SampleCands1,
            KernelId::SampleCands2,
            #[cfg(all(feature = "rocm", feature = "iq3"))]
            KernelId::WholeArgmax2,
            #[cfg(all(feature = "rocm", feature = "iq3"))]
            KernelId::DraftTap,
            KernelId::RingXfer,
        ],
    ),
    (
        include_bytes!(concat!(env!("OUT_DIR"), "/matvec.module")),
        &[
            KernelId::Mv,
            KernelId::FfnNormRouter,
            KernelId::MvFfnCtrl,
            KernelId::MvQ8Proj,
            KernelId::MvQ8Proj1r,
            KernelId::MvQkProj,
            #[cfg(all(feature = "rocm", feature = "iq3"))]
            KernelId::VerifyQ5Head,
            #[cfg(all(feature = "rocm", feature = "iq3"))]
            KernelId::VerifyQ5HeadWide,
            KernelId::MoePostChunk,
            KernelId::MoePostPar,
            KernelId::MoePostCs,
            KernelId::MoeGu,
            #[cfg(feature = "cuda")]
            KernelId::QuantizeQ8Groups,
            #[cfg(feature = "cuda")]
            KernelId::MoeGuQ8,
            KernelId::MoeDown,
            #[cfg(feature = "cuda")]
            KernelId::MoeDownQ8,
            KernelId::MoeGuBatch,
            KernelId::Q4RouteSparse,
            KernelId::MoeDownBatch,
            KernelId::MoePostBatch,
            KernelId::MsMoePostChunk,
        ],
    ),
    (
        include_bytes!(concat!(env!("OUT_DIR"), "/attention.module")),
        &[
            KernelId::Attn,
            KernelId::AttnCombine,
            #[cfg(all(feature = "rocm", feature = "iq3"))]
            KernelId::WholeAttn,
            #[cfg(all(feature = "rocm", feature = "iq3"))]
            KernelId::WholeAttnCombine,
            #[cfg(all(feature = "serve", all(feature = "rocm", feature = "iq3")))]
            KernelId::AttnShared,
        ],
    ),
];
const FAST_MODULES: &[(&[u8], &[KernelId])] = &[
    (
        include_bytes!(concat!(env!("OUT_DIR"), "/ctrl_b1.module")),
        &[KernelId::CtrlNormB1],
    ),
    (
        include_bytes!(concat!(env!("OUT_DIR"), "/ctrl_row.module")),
        &[KernelId::CtrlNormRow, KernelId::CtrlPostNorm],
    ),
    (
        include_bytes!(concat!(env!("OUT_DIR"), "/attn_output.module")),
        &[KernelId::AttnPostChunk, KernelId::MsAttnPostChunk, KernelId::AttnPostPar, KernelId::AttnPostCs],
    ),
    (
        include_bytes!(concat!(env!("OUT_DIR"), "/attn_combine.module")),
        &[KernelId::AttnCombineChunk],
    ),
    (
        include_bytes!(concat!(env!("OUT_DIR"), "/full_attention.module")),
        &[
            KernelId::FullKvPrepare,
            KernelId::FullKvPreparePar,
            KernelId::FullKvCsUpdate,
            KernelId::FullAttnChunk,
        ],
    ),
    (
        include_bytes!(concat!(env!("OUT_DIR"), "/sliding_attention.module")),
        &[
            KernelId::SwaKvPrepare,
            KernelId::SwaKvPreparePar,
            KernelId::SwaKvCsUpdate,
            KernelId::SwaAttnChunk,
            KernelId::SwaKvCommit,
        ],
    ),
    (
        include_bytes!(concat!(env!("OUT_DIR"), "/tensor_attention.module")),
        &[KernelId::FullAttnTensor],
    ),
    (
        include_bytes!(concat!(env!("OUT_DIR"), "/swa_tensor_attention.module")),
        &[KernelId::SwaAttnTensor],
    ),
    (
        include_bytes!(concat!(env!("OUT_DIR"), "/q8_wmma.module")),
        &[KernelId::MvQ8Wmma, KernelId::QuantX8],
    ),
];

pub(super) fn expert_runs(mut selected: u128) -> impl Iterator<Item = std::ops::Range<usize>> {
    std::iter::from_fn(move || {
        if selected == 0 {
            return None;
        }
        let start = selected.trailing_zeros();
        let tail = selected >> start;
        let len = tail.trailing_ones();
        let end = start + len;
        selected &= u128::MAX.checked_shl(end).unwrap_or(0);
        Some(start as usize..end as usize)
    })
}

#[cfg(test)]
#[test]
fn expert_staging_coalesces_only_selected_consecutive_runs() {
    assert_eq!(expert_runs(0).next(), None);
    let all = expert_runs(u128::MAX).collect::<Vec<_>>();
    assert_eq!(all.len(), 1);
    assert_eq!(all[0], 0..128);
    let ids = [0, 1, 4, 6, 7, 8, 125, 126, 127];
    let selected = ids.iter().fold(0, |mask, &i| mask | 1u128 << i);
    assert_eq!(
        expert_runs(selected).collect::<Vec<_>>(),
        [0..2, 4..5, 6..9, 125..128]
    );
}

mod hot_pairs;

struct WeightCache {
    hot: Option<hot_pairs::Cache>,
    resident: Vec<Option<Buffer<u8>>>,
    staging: Buffer<u8>,
    host: Vec<u8>,
    active_cold: Option<usize>,
    staged_experts: u128,
}

impl WeightCache {
    fn load(model: &RuntimeModel, stream: &Arc<Stream>, budget: usize) -> Result<Self> {
        let cacheable = model
            .weights
            .iter()
            .enumerate()
            .filter(|(index, _)| *index != EMBED_SET);
        let largest = cacheable
            .clone()
            .map(|(_, weights)| weights.size())
            .max()
            .unwrap();
        let fit_all = cacheable
            .clone()
            .map(|(_, weights)| weights.size())
            .sum::<usize>()
            <= budget;
        let mut left = if fit_all {
            budget
        } else {
            budget.saturating_sub(largest)
        };
        let mut resident: Vec<_> = (0..model.weights.len()).map(|_| None).collect();
        let mut host = vec![0; largest];
        for index in Self::priority() {
            let weights = &model.weights[index];
            let length = weights.size();
            if length <= left {
                let bytes = &mut host[..length];
                weights.pack(&model.g, bytes);
                resident[index] = Some(stream.clone_htod(bytes)?);
                left -= length;
            }
        }
        let staged = cacheable.filter(|(index, _)| resident[*index].is_none());
        let staging_size = staged.map(|(_, weights)| weights.size()).max().unwrap_or(1);
        Ok(Self {
            hot: None,
            resident,
            staging: stream.alloc_zeros(staging_size)?,
            host,
            active_cold: None,
            staged_experts: 0,
        })
    }

    fn priority() -> impl Iterator<Item = usize> {
        [OUTPUT_SET]
            .into_iter()
            .chain(LOOP_START..LOOP_END)
            .chain(0..LOOP_START)
            .chain(LOOP_END..EMBED_SET)
    }

    fn recover(
        &mut self,
        model: &RuntimeModel,
        stream: &Arc<Stream>,
        previous: &[bool],
    ) -> Result<()> {
        for index in Self::priority().filter(|&index| previous[index]) {
            let weights = &model.weights[index];
            let Some(mut destination) = reload::optional_weight(stream, weights.size())? else {
                break;
            };
            let bytes = &mut self.host[..weights.size()];
            weights.pack(&model.g, bytes);
            stream.memcpy_htod(bytes, &mut destination)?;
            self.resident[index] = Some(destination);
        }
        Ok(())
    }

    fn report(&self) {
        let resident_ids: Vec<_> = self
            .resident
            .iter()
            .enumerate()
            .filter_map(|(index, set)| set.as_ref().map(|_| index))
            .collect();
        let load_bytes = self
            .resident
            .iter()
            .flatten()
            .map(Buffer::num_bytes)
            .sum::<usize>();
        eprintln!(
            "[inkspren] {:.2} GiB packed weights resident, {} of {} sets staged ({} MiB buffer), resident sets {resident_ids:?}",
            load_bytes as f64 / GIB as f64,
            self.resident.len() - 1 - resident_ids.len(),
            self.resident.len() - 1,
            self.staging.len().div_ceil(1 << 20)
        );
    }

    fn bind(&mut self, index: usize, model: &RuntimeModel, stream: &Arc<Stream>) -> Result<()> {
        if self.resident[index].is_none() && self.active_cold != Some(index) {
            let weights = &model.weights[index];
            let dense = model.layers.get(index).map_or(weights.size(), |layer| {
                layer.experts.q4().unwrap().gu.off as usize
            });
            self.upload(model, index, 0, dense, stream)?;
            self.active_cold = Some(index);
            self.staged_experts = 0;
        }
        Ok(())
    }

    fn upload(
        &mut self,
        model: &RuntimeModel,
        index: usize,
        offset: usize,
        length: usize,
        stream: &Arc<Stream>,
    ) -> Result<()> {
        let data = &mut self.host[..length];
        model.weights[index].pack_range(&model.g, offset, data);
        stream.memcpy_htod(data, &mut self.staging.slice_mut(offset..offset + length))?;
        Ok(())
    }

    fn get(&self, index: usize) -> &Buffer<u8> {
        self.resident[index].as_ref().unwrap_or_else(|| {
            assert_eq!(self.active_cold, Some(index));
            &self.staging
        })
    }
}

/// Which weight sets a `Device` holds: the whole model, or only the layers whose
/// `shard_of(layer)` is this shard's index.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Owner {
    Whole,
    Shard(usize),
}

impl Owner {
    pub fn owns(self, set: usize) -> bool {
        match self {
            Self::Whole => true,
            Self::Shard(shard) => shard_of(set) == shard,
        }
    }
}

enum WeightStorage {
    Q4(Box<WeightCache>),
    #[cfg(feature = "iq3")]
    Iq3 {
        backend: Box<Iq3Backend>,
        sets: Vec<Option<Buffer<u8>>>,
        spill: Option<Box<super::expert_spill::Spill>>,
    },
}

#[cfg(feature = "iq3")]
enum Iq3Backend {
    Native(NativeExperts),
    #[cfg(all(feature = "rocm", feature = "iq3"))]
    Reference(Bridge),
    #[cfg(all(feature = "rocm", feature = "iq3"))]
    Hybrid {
        reference: Bridge,
        native: NativeExperts,
    },
}

#[cfg(feature = "iq3")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Iq3Mode {
    #[cfg(all(feature = "rocm", feature = "iq3"))]
    Ggml,
    Native,
    #[cfg(all(feature = "rocm", feature = "iq3"))]
    Hybrid,
}

#[cfg(feature = "iq3")]
impl Iq3Mode {
    fn fast_defaults(self, prefill: PrefillPolicy) -> bool {
        self == Self::Native && prefill.is_fast()
    }

    fn packed_dense(self, prefill: PrefillPolicy, value: Option<&std::ffi::OsStr>) -> bool {
        self.fast_defaults(prefill) && iq3_switch(value, true)
    }

    fn uses_native(self, _generation: bool, _rows: usize) -> bool {
        match self {
            Self::Native => true,
            #[cfg(all(feature = "rocm", feature = "iq3"))]
            Self::Hybrid => _generation && _rows == 1,
            #[cfg(all(feature = "rocm", feature = "iq3"))]
            Self::Ggml => false,
        }
    }

    fn parse(value: Option<&std::ffi::OsStr>) -> Result<Self> {
        match value.and_then(std::ffi::OsStr::to_str) {
            None if value.is_none() => Ok(Self::Native),
            Some("native") => Ok(Self::Native),
            #[cfg(all(feature = "rocm", feature = "iq3"))]
            Some("hybrid") => Ok(Self::Hybrid),
            #[cfg(all(feature = "rocm", feature = "iq3"))]
            Some("ggml") => Ok(Self::Ggml),
            #[cfg(feature = "cuda")]
            Some("hybrid" | "ggml") => Err(crate::ModelError::ExpertBridgeRequiresRocm.into()),
            _ => Err(crate::ModelError::InvalidExpertBackendEnv.into()),
        }
    }
}

#[cfg(all(test, all(feature = "rocm", feature = "iq3")))]
#[test]
fn iq3_fast_defaults_only_apply_to_native_fast() {
    use std::ffi::OsStr;
    for mode in [Iq3Mode::Native, Iq3Mode::Hybrid, Iq3Mode::Ggml] {
        for prefill in [
            PrefillPolicy::Fast,
            PrefillPolicy::Reference,
            PrefillPolicy::ReferenceWide,
        ] {
            let expected = mode == Iq3Mode::Native && prefill == PrefillPolicy::Fast;
            assert_eq!(mode.fast_defaults(prefill), expected);
            assert_eq!(mode.packed_dense(prefill, None), expected);
            assert_eq!(mode.packed_dense(prefill, Some(OsStr::new("1"))), expected);
            assert!(!mode.packed_dense(prefill, Some(OsStr::new("0"))));
        }
    }
}

#[cfg(feature = "iq3")]
impl Iq3Backend {
    fn mode(&self) -> Iq3Mode {
        match self {
            Self::Native(_) => Iq3Mode::Native,
            #[cfg(all(feature = "rocm", feature = "iq3"))]
            Self::Reference(_) => Iq3Mode::Ggml,
            #[cfg(all(feature = "rocm", feature = "iq3"))]
            Self::Hybrid { .. } => Iq3Mode::Hybrid,
        }
    }

    fn native(&mut self) -> Option<&mut NativeExperts> {
        match self {
            Self::Native(native) => Some(native),
            #[cfg(all(feature = "rocm", feature = "iq3"))]
            Self::Hybrid { native, .. } => Some(native),
            #[cfg(all(feature = "rocm", feature = "iq3"))]
            Self::Reference(_) => None,
        }
    }
}

impl WeightStorage {
    fn get(&self, index: usize) -> &Buffer<u8> {
        match self {
            Self::Q4(cache) => cache.get(index),
            #[cfg(feature = "iq3")]
            Self::Iq3 { sets, .. } => sets[index]
                .as_ref()
                .expect("input embedding uses its own tile"),
        }
    }
}

#[cfg(feature = "iq3")]
fn load_iq3(
    model: &RuntimeModel,
    stream: &Arc<Stream>,
    prefill: PrefillPolicy,
    mode: Iq3Mode,
    #[cfg(all(feature = "rocm", feature = "iq3"))] api: Option<BridgeApi>,
    sparse: &inkspren_core::runtime::SparseOptions,
    headroom: impl FnOnce() -> Result<usize>,
    owner: Owner,
) -> Result<WeightStorage> {
    let width = prefill.width();
    let backend = Box::new(match mode {
        Iq3Mode::Native => Iq3Backend::Native(NativeExperts::new(
            stream,
            width,
            mode.fast_defaults(prefill),
        )?),
        #[cfg(all(feature = "rocm", feature = "iq3"))]
        Iq3Mode::Ggml => Iq3Backend::Reference(Bridge::new(stream, width, api.unwrap())?),
        #[cfg(all(feature = "rocm", feature = "iq3"))]
        Iq3Mode::Hybrid => Iq3Backend::Hybrid {
            reference: Bridge::new(stream, width, api.unwrap())?,
            native: NativeExperts::new(stream, 1, false)?,
        },
    });
    let mut placement = match backend.as_ref() {
        Iq3Backend::Native(native) => {
            let mut budget = headroom()?.saturating_sub(native.future_workspace_bytes());
            if let Some(mib) = sparse.weight_budget_mib.filter(|&m| m > 0) {
                let cap = mib.saturating_mul(1024 * 1024);
                if cap < budget {
                    eprintln!("[inkspren] weight_budget_mib={mib} capping resident weights to {cap} B (headroom was {budget} B)");
                    budget = cap;
                }
            }
            super::expert_spill::Placement::plan(model, budget)?
        }
        #[cfg(all(feature = "rocm", feature = "iq3"))]
        _ => None,
    };
    let mut host = Vec::new();
    let mut total = 0;
    let mut sets = Vec::with_capacity(model.weights.len());
    for (index, set) in model.weights.iter().enumerate() {
        if index == EMBED_SET || !owner.owns(index) {
            sets.push(None);
            continue;
        }
        let bytes = placement
            .as_ref()
            .and_then(|p| p.banks.get(index))
            .and_then(Option::as_ref)
            .map_or(set.size(), |bank| bank.dense_bytes());
        host.resize(bytes, 0);
        set.pack(&model.g, &mut host);
        sets.push(Some(stream.clone_htod(&host).map_err(|source| {
            crate::ModelError::ResidentSetUploadFailed {
                set: index,
                bytes,
                source,
            }
        })?));
        total += bytes;
    }
    let spill = placement
        .take()
        .map(|layout| {
            super::expert_spill::Spill::new(
                stream,
                layout,
                sparse.expert_hot_slots,
                sparse.expert_prefetch,
            )
        })
        .transpose()?
        .map(Box::new);
    let quant = if model.uses_mixed_iq() { "IQ2" } else { "IQ3" };
    let scope = match owner {
        Owner::Whole => String::new(),
        Owner::Shard(shard) => format!(" on shard {shard} (GPU {})", stream.context().ordinal()),
    };
    if let Some(spill) = &spill {
        let cold: Vec<_> = (0..super::model::N_PHYS)
            .filter(|&id| spill.cold(id))
            .collect();
        eprintln!("[inkspren] {total} packed {quant} weight bytes resident{scope}, cold expert banks {cold:?}, {} shared stage bytes; input embedding in RAM", spill.bytes());
    } else {
        eprintln!("[inkspren] {total} packed {quant} weight bytes resident{scope}, no staging; input embedding in RAM");
    }
    // Placement::plan already bound the guarded spans for cold banks. Their
    // resident buffers contain only the dense prefix, not either expert stack.
    for (index, (layer, set)) in model.layers.iter().zip(&sets).enumerate() {
        if spill.as_ref().is_some_and(|spill| spill.cold(index)) {
            continue;
        }
        if let (Some(weights), RuntimeExperts::Iq3(experts)) = (set, &layer.experts) {
            let (gu, down) = experts.matrices();
            stack_span(gu, E, weights.len())?;
            stack_span(down, FF, weights.len())?;
        }
    }
    Ok(WeightStorage::Iq3 {
        backend,
        sets,
        spill,
    })
}

pub(super) struct DecodeBindings {
    weight: usize,
    sliding: bool,
    ptrs: [usize; 6],
}

struct WideScratch {
    #[cfg(all(feature = "rocm", feature = "iq3"))]
    graph: Option<super::prefill_graph::Cache>,
    #[cfg(all(feature = "rocm", feature = "iq3"))]
    draft_taps: Option<DedicatedBuffer<u16>>,
    arena: Arena,
    width: usize,
    act: DedicatedBuffer<f32>,
    embedding: EmbeddingStage,
    routes: Box<[f32]>,
    #[cfg(feature = "q4")]
    q4_scratch: Option<DedicatedBuffer<u32>>,
    #[cfg(feature = "iq3")]
    experts: Option<super::native_experts::WideExpertScratch>,
}

pub(super) struct L17CodaState {
    /// Device buffer `[dir[0..E], live_scale]` (`E + 1` f32s). `live_scale` is updated
    /// on-stream whenever thinking state toggles so captured HIP graphs stay valid.
    pub(super) dir_and_scale: Buffer<f32>,
    pub(super) scale: f32,
    pub(super) think_id: u32,
    pub(super) end_msg_id: u32,
    pub(super) text_id: u32,
    pub(super) in_thinking: bool,
    pub(super) dirty: bool,
}

pub(super) struct Device {
    // Drop graph handles before the functions, stream, or captured allocations.
    decode_graphs: Option<Box<[Option<DecodeGraph>; N_SLOT]>>,
    #[cfg(all(feature = "rocm", feature = "iq3"))]
    pub(super) whole_decode: whole_decode::WholeDecode,
    #[cfg(all(feature = "rocm", feature = "iq3"))]
    pub(super) draft_taps: Option<draft_taps::DraftTaps>,
    wide: Option<WideScratch>,
    pub(super) implants: super::implant::GpuPatchStack,
    pub(super) profile: inkspren_core::GpuProfile,
    pub(super) l17_coda: Option<L17CodaState>,
    pub stream: Arc<Stream>,
    ctx: Arc<Context>,
    sysfs: PathBuf,
    has_wmma: bool,
    functions: Kernels,
    weights: WeightStorage,
    reload_key: Option<reload::PlacementKey>,
    #[cfg(all(test, feature = "serve"))]
    pub paged_calls: std::collections::BTreeMap<smol_str::SmolStr, u64>,
    embedding: EmbeddingStage,
    pb: Buffer<u8>,
    pub act: Buffer<f32>,
    pub(super) policy_head: Option<Box<super::policy_head::Head>>,
    pub(crate) sparse: inkspren_core::runtime::SparseOptions,
    pub(crate) indexer: Option<crate::indexer::LightningIndexer>,
    pub(crate) loop_diag: Option<crate::loop_diag::LoopDiag>,
    #[cfg(feature = "q4")]
    q4_integer: Option<Q4Integer>,
    #[cfg(all(feature = "cuda", feature = "q4"))]
    q8_experts: bool,
    pub(super) swa: DenseKv,
    pub(super) full: DenseKv,
    cs: Buffer<f32>,
    pub toks: Buffer<i32>,
    selection: Option<Selection>,
    #[cfg(feature = "serve")]
    live_device_capacity: Option<(usize, usize)>,
    #[cfg(feature = "serve")]
    live_packed_capacity: Option<(usize, usize)>,
    #[cfg(feature = "serve")]
    serve_graphs_enabled: bool,
}

#[cfg(feature = "serve")]
pub(super) struct SequenceBuffers {
    decode_graphs: Option<Box<[Option<DecodeGraph>; N_SLOT]>>,
    #[cfg(all(feature = "rocm", feature = "iq3"))]
    pub(super) whole: whole_decode::WholeDecode,
    #[cfg(all(feature = "rocm", feature = "iq3"))]
    pub(super) taps: Option<draft_taps::DraftTaps>,
    #[cfg(all(feature = "rocm", feature = "iq3"))]
    detector: Option<super::implant::signal_bus::SignalState>,
    swa: DenseKv,
    full: DenseKv,
    cs: Buffer<f32>,
    toks: Buffer<i32>,
    /// Shard 1 twin of this state in a pipeline split: swapped with shard 1's device
    /// alongside the primary, so a request owns its KV, `cs`, `toks` and tap lease on both
    /// shards. `None` without a split.
    pub(super) replica: Option<Box<SequenceBuffers>>,
}

#[cfg(feature = "serve")]
impl SequenceBuffers {
    /// Device bytes of this state on every shard that holds a copy (the primary and, in a
    /// pipeline split, the replica).
    pub(super) fn all_bytes(&self) -> usize {
        self.bytes() + self.replica.as_ref().map_or(0, |replica| replica.bytes())
    }

    pub(super) fn graph_count(&self) -> usize {
        self.decode_graphs
            .as_ref()
            .map_or(0, |graphs| graphs.iter().flatten().count())
    }

    pub(super) fn bytes(&self) -> usize {
        let bytes = (self.swa.buffer().len() + self.full.buffer().len()) * size_of::<u16>()
            + self.cs.len() * size_of::<f32>()
            + self.toks.len() * size_of::<i32>();
        #[cfg(all(feature = "rocm", feature = "iq3"))]
        let bytes = bytes + self.detector.as_ref().map_or(0, |state| state.bytes());
        bytes
    }
}

/// Page-locked landing area for every id and logits readback, reused for the device's life.
struct Selection {
    token: ReadBack<i32>,
    #[cfg(feature = "iq3")]
    failed: ReadBack<u32>,
    logits: ReadBack<f32>,
    cands: ReadBack<u32>,
    cands_dev: Buffer<u32>,
    cands_blk: Buffer<f32>,
}

pub(super) enum SelectionInput {
    Token(usize),
    Logits { offset: u32, count: usize },
    SampleCands { offset: u32, count: usize, softcap: f32, temp: f32 },
}

pub(super) enum Selected<'a> {
    Token(u32),
    Logits(&'a [f32]),
    SampleCands(&'a [u32]),
}

impl Selection {
    fn new(stream: &Arc<Stream>, n_vocab: usize) -> Result<Self> {
        Ok(Self {
            token: read_back(stream, 1)?,
            #[cfg(feature = "iq3")]
            failed: read_back(stream, 1)?,
            logits: read_back(stream, n_vocab)?,
            cands: read_back(stream, 516)?,
            cands_dev: stream.alloc_zeros(516)?,
            cands_blk: stream.alloc_zeros(128)?,
        })
    }
}

#[cfg(feature = "serve")]
impl Device {
    pub(super) fn new_sequence(&self, kv: [usize; 2], tokens: usize) -> Result<SequenceBuffers> {
        Ok(SequenceBuffers {
            decode_graphs: self
                .decode_graphs
                .as_ref()
                .map(|_| Box::new(std::array::from_fn(|_| None))),
            #[cfg(all(feature = "rocm", feature = "iq3"))]
            whole: whole_decode::WholeDecode::default(),
            #[cfg(all(feature = "rocm", feature = "iq3"))]
            taps: None,
            #[cfg(all(feature = "rocm", feature = "iq3"))]
            detector: self.implants.new_signal_state(&self.stream)?,
            swa: DenseKv::allocate(&self.stream, kv[0])?
                .ok_or(crate::CacheError::AllocationFailed { buffer: "sequence SWA KV" })?,
            full: DenseKv::allocate(&self.stream, kv[1])?
                .ok_or(crate::CacheError::AllocationFailed { buffer: "sequence full KV" })?,
            cs: self.stream.alloc_zeros(self.cs.len())?,
            toks: self.stream.alloc_zeros(tokens)?,
            replica: None,
        })
    }


    pub(super) fn enter_sequence_mode(&mut self) -> Result<()> {
        self.stream.synchronize()?;
        self.release_hot_pairs()?;
        #[cfg(all(feature = "rocm", feature = "iq3"))]
        {
            self.clear_whole_decode()?;
            if self.draft_taps.is_some() {
                return Err(crate::DraftError::UnsupportedWithSwappedSequences.into());
            }
            self.whole_decode.enabled &= self.implants.has_verify_transaction();
        }
        Ok(())
    }

    pub(super) fn serve_graphs_enabled(&mut self, enabled: bool) {
        self.serve_graphs_enabled = enabled;
    }

    /// Copies the live growth limits of shard `other` onto this shard (a split replica).
    #[cfg(feature = "serve")]
    pub(super) fn live_capacity_from(&mut self, other: &Device) {
        self.live_device_capacity = other.live_device_capacity;
        self.live_packed_capacity = other.live_packed_capacity;
    }

    /// Turns `buffers`, allocated by this shard, into a per-sequence replica: the same
    /// `whole_decode` switches as the primary's, a private verifier table when the shard
    /// holds one, and its own empty per-slot graph list.
    #[cfg(feature = "serve")]
    pub(super) fn sequence_replica(&self, buffers: &mut SequenceBuffers) {
        buffers.decode_graphs = self
            .decode_graphs
            .as_ref()
            .map(|_| Box::new(std::array::from_fn(|_| None)));
        #[cfg(all(feature = "rocm", feature = "iq3"))]
        {
            buffers.whole.enabled = self.whole_decode.enabled;
            buffers.whole.verify = self
                .whole_decode
                .verify
                .as_ref()
                .map(|verify| verify.for_sequence(&self.stream).expect("sequence verifier table"));
        }
    }

    pub(super) fn has_wide_prefill(&self) -> bool {
        self.wide.is_some()
    }

    pub(super) fn set_live_device_capacity(&mut self, cap: Option<usize>, others: usize) {
        self.live_device_capacity = cap.map(|cap| (cap, others));
    }

    pub(super) fn set_live_packed_capacity(&mut self, cap: Option<usize>, fixed: usize) {
        self.live_packed_capacity = cap.map(|cap| (cap, fixed));
    }

    pub(super) fn sequence_fixed_bytes(&self, tokens: usize) -> usize {
        self.cs.num_bytes() + tokens * size_of::<i32>() + self.sequence_detector_bytes()
    }

    #[cfg(all(feature = "rocm", feature = "iq3"))]
    pub(super) fn sequence_cs_bytes(&self) -> usize {
        self.cs.num_bytes()
    }

    pub(super) fn sequence_detector_bytes(&self) -> usize {
        #[cfg(all(feature = "rocm", feature = "iq3"))]
        if self.implants.has_signal_state() {
            return super::implant::signal_bus::SignalState::BASE_BYTES
                + self.implants.has_writers() as usize
                    * super::implant::signal_bus::SignalState::WRITER_BYTES;
        }
        0
    }

    pub(super) fn swap_sequence(&mut self, buffers: &mut SequenceBuffers) {
        std::mem::swap(&mut self.decode_graphs, &mut buffers.decode_graphs);
        #[cfg(all(feature = "rocm", feature = "iq3"))]
        {
            std::mem::swap(&mut self.whole_decode, &mut buffers.whole);
            std::mem::swap(&mut self.draft_taps, &mut buffers.taps);
            if let Some(state) = buffers.detector.as_mut() {
                self.implants.swap_signal_state(state);
            }
        }
        std::mem::swap(&mut self.swa, &mut buffers.swa);
        std::mem::swap(&mut self.full, &mut buffers.full);
        std::mem::swap(&mut self.cs, &mut buffers.cs);
        std::mem::swap(&mut self.toks, &mut buffers.toks);
    }
}

impl Device {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        model: &RuntimeModel,
        ordinal: usize,
        arena: Arena,
        cs: usize,
        kv: [usize; 2],
        encoding: Encoding,
        kv_workspace_bytes: usize,
        prefill: PrefillPolicy,
        placement: reload::Placement<'_>,
    ) -> Result<Self> {
        Self::new_with_sparse(
            model,
            ordinal,
            arena,
            cs,
            kv,
            encoding,
            kv_workspace_bytes,
            prefill,
            placement,
            &inkspren_core::runtime::SparseOptions::default(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_with_sparse(
        model: &RuntimeModel,
        ordinal: usize,
        arena: Arena,
        cs: usize,
        kv: [usize; 2],
        encoding: Encoding,
        kv_workspace_bytes: usize,
        prefill: PrefillPolicy,
        placement: reload::Placement<'_>,
        sparse: &inkspren_core::runtime::SparseOptions,
    ) -> Result<Self> {
        Self::build(
            model,
            ordinal,
            arena,
            cs,
            kv,
            encoding,
            kv_workspace_bytes,
            prefill,
            placement,
            sparse,
            Owner::Whole,
            None,
        )
    }

    /// Opens one shard of the pipeline split: the construction of [`Self::new_with_sparse`] on
    /// `pair`'s context and stream of shard `shard`, holding only the weight sets that shard
    /// owns. Binds the thread to this shard's device; prints its resident bytes and free VRAM.
    #[cfg(all(feature = "rocm", feature = "iq3"))]
    #[allow(clippy::too_many_arguments)]
    pub fn load_shard(
        model: &RuntimeModel,
        arena: Arena,
        cs: usize,
        kv: [usize; 2],
        encoding: Encoding,
        kv_workspace_bytes: usize,
        prefill: PrefillPolicy,
        sparse: &inkspren_core::runtime::SparseOptions,
        shard: usize,
        pair: &crate::driver::ShardPair,
    ) -> Result<Self> {
        if !model.uses_packed_iq() {
            return Err(crate::ScheduleError::UnsupportedOption {
                option: "INK_ROCM_DEVICES",
                requirement: "the pipeline split loads IQ3 checkpoints only (Q4 arrives later)",
            }
            .into());
        }
        let device = Self::build(
            model,
            pair.ctx[shard].ordinal(),
            arena,
            cs,
            kv,
            encoding,
            kv_workspace_bytes,
            prefill,
            reload::Placement::Untracked,
            sparse,
            Owner::Shard(shard),
            Some(pair),
        )?;
        let (_, resident, stage, tile) = device.weight_report();
        eprintln!(
            "[inkspren] shard {shard} (GPU {}): {resident} B resident weights, {stage} B expert stage, {tile} B embedding tile, {} B pb, {} B KV+cs+toks, {} B free VRAM",
            device.ctx.ordinal(),
            device.pb.len(),
            device.swa.buffer().num_bytes() + device.full.buffer().num_bytes()
                + device.cs.num_bytes() + device.toks.num_bytes(),
            crate::driver::device_free_vram(&device.ctx).unwrap_or(0),
        );
        Ok(device)
    }

    #[allow(clippy::too_many_arguments)]
    fn build(
        model: &RuntimeModel,
        ordinal: usize,
        arena: Arena,
        cs: usize,
        kv: [usize; 2],
        encoding: Encoding,
        kv_workspace_bytes: usize,
        prefill: PrefillPolicy,
        placement: reload::Placement<'_>,
        sparse: &inkspren_core::runtime::SparseOptions,
        owner: Owner,
        pair: Option<&crate::driver::ShardPair>,
    ) -> Result<Self> {
        #[cfg(feature = "iq3")]
        let iq3_mode = if model.uses_packed_iq() {
            Iq3Mode::parse(std::env::var_os("INK_IQ3_EXPERTS").as_deref())?
        } else {
            Iq3Mode::Native
        };
        #[cfg(feature = "iq3")]
        if model.uses_mixed_iq() && iq3_mode != Iq3Mode::Native {
            return Err(crate::ModelError::MixedIqRequiresNativeExperts.into());
        }
        #[cfg(all(feature = "rocm", feature = "iq3"))]
        let iq3_api = (model.uses_packed_iq() && iq3_mode != Iq3Mode::Native)
            .then(|| {
                let path = std::env::var_os("INK_IQ3_BRIDGE")
                    .ok_or(crate::ModelError::MissingExpertBridgeEnv)?;
                BridgeApi::load(std::path::Path::new(&path))
            })
            .transpose()?;
        let prefill_width = prefill.width();
        let shard = match owner {
            Owner::Whole => None,
            Owner::Shard(shard) => Some(shard),
        };
        let ctx = match (pair, shard) {
            (Some(pair), Some(shard)) => Arc::clone(&pair.ctx[shard]),
            _ => crate::driver::new_context(ordinal)?,
        };
        let sysfs = crate::driver::validate_device(&ctx)?;
        let has_wmma = crate::driver::has_wmma(&ctx);
        let reload_key = placement.plan(model, &sysfs)?;
        let previous = placement.previous(reload_key.as_ref());
        let stream = match (pair, shard) {
            (Some(pair), Some(shard)) => Arc::clone(&pair.stream[shard]),
            _ => ctx.new_stream()?,
        };
        let mut functions = Kernels::new();
        let fast = if prefill_width == 256 {
            FAST_MODULES
        } else {
            &[]
        };
        #[cfg(feature = "iq3")]
        let mix_b1 = (prefill_width == 256 && model.uses_packed_iq()).then_some((
            include_bytes!(concat!(env!("OUT_DIR"), "/mix_b1.module")).as_slice(),
            [KernelId::MixB1Attn].as_slice(),
        ));
        #[cfg(not(feature = "iq3"))]
        let mix_b1 = None;
        #[cfg(any(feature = "iq3", feature = "q4"))]
        let packed_dense = {
            #[cfg(feature = "iq3")]
            let iq3_dense = model.uses_packed_iq()
                && iq3_mode.packed_dense(prefill, std::env::var_os("INK_IQ3_PACKED_DENSE").as_deref());
            #[cfg(not(feature = "iq3"))]
            let iq3_dense = false;
            // Q4/Q3_K models run Q4_K/Q6_K prefill projections through FP16 WMMA tiles on both CUDA and ROCm.
            #[cfg(feature = "q4")]
            let q4_dense = !model.uses_packed_iq() && prefill.is_fast();
            #[cfg(not(feature = "q4"))]
            let q4_dense = false;
            (has_wmma && (iq3_dense || q4_dense)).then_some((
                include_bytes!(concat!(env!("OUT_DIR"), "/qk_wmma.module")).as_slice(),
                [KernelId::MvQkWmma].as_slice(),
            ))
        };
        #[cfg(not(any(feature = "iq3", feature = "q4")))]
        let packed_dense = None;
        for &(bytes, names) in MODULES
            .iter()
            .chain(fast)
            .chain(&mix_b1)
            .chain(&packed_dense)
        {
            let bytes: &[u8] = if encoding.is_kv8() {
                match names[0] {
                    KernelId::Attn => include_bytes!(concat!(env!("OUT_DIR"), "/kv8_attention.module")),
                    KernelId::FullKvPrepare => {
                        include_bytes!(concat!(env!("OUT_DIR"), "/kv8_full_attention.module"))
                    }
                    KernelId::SwaKvPrepare => {
                        include_bytes!(concat!(env!("OUT_DIR"), "/kv8_sliding_attention.module"))
                    }
                    KernelId::FullAttnTensor => {
                        include_bytes!(concat!(env!("OUT_DIR"), "/kv8_tensor_attention.module"))
                    }
                    KernelId::SwaAttnTensor => {
                        include_bytes!(concat!(env!("OUT_DIR"), "/kv8_swa_tensor_attention.module"))
                    }
                    _ => bytes,
                }
            } else {
                bytes
            };
            let module = crate::driver::load_module(&ctx, bytes)?;
            for &id in names {
                functions.bind(id, module.load_function(id.name())?);
            }
            if prefill.is_fast() && !model.uses_packed_iq() && names.contains(&KernelId::MoeGu) {
                for id in [
                    KernelId::MoeGuHot,
                    KernelId::MoeDownHot,
                    KernelId::MoeGuBatchHot,
                    KernelId::MoeDownBatchHot,
                ] {
                    functions.bind(id, module.load_function(id.name())?);
                }
            }
        }
        {
            let module = crate::driver::load_module(
                &ctx,
                include_bytes!(concat!(env!("OUT_DIR"), "/loopcd.module")),
            )?;
            for id in [
                KernelId::LoopcdReference,
                KernelId::LoopcdHidden,
                KernelId::SteerL17Coda,
            ] {
                functions.bind(id, module.load_function(id.name())?);
            }
        }
        #[cfg(feature = "q4")]
        let q4_integer = q4_integer_enabled(
            model.uses_packed_iq() || !(model.uses_q4_k_experts() || model.uses_q3_k_experts()),
            prefill,
            std::env::var_os("INK_Q4_INTEGER_GU").as_deref(),
        )
        .then(|| Q4Integer::new(&ctx, functions.require(KernelId::Q4RouteSparse), prefill_width))
        .transpose()?;
        #[cfg(all(feature = "cuda", feature = "q4"))]
        let q8_experts = q4_integer_enabled(
            model.uses_packed_iq() || !model.uses_q4_k_experts(),
            prefill,
            std::env::var_os("INK_Q4_INTEGER_GU").as_deref(),
        );
        let act = arena.allocation_words();
        let row_bytes = model.tok_embd.row_bytes as usize;
        let tile_bytes = prefill_width * row_bytes;
        let token_capacity = 65;
        let embed = || EmbeddingStage::new(&stream, tile_bytes, row_bytes);
        let build = || -> Result<Self> {
            let load_q4 = || -> Result<_> {
                let workspace = model.pb.len()
                    + (act + cs + token_capacity) * 4
                    + kv_workspace_bytes
                    + tile_bytes;
                // The estimate governs optional residency, not admission of mandatory buffers.
                let budget = if previous.is_some() {
                    0
                } else {
                    free_vram(&ctx, &sysfs)?.saturating_sub(RESERVE + DRIVER_HEADROOM + workspace)
                };
                let embedding = embed()?;
                let weights = WeightStorage::Q4(Box::new(WeightCache::load(model, &stream, budget)?));
                Ok((Some(embedding), weights))
            };
            #[cfg(feature = "iq3")]
            let (embedding, weights) = if model.uses_packed_iq() {
                let headroom = || -> Result<usize> {
                    let workspace = model.pb.len()
                        + (act + cs + token_capacity) * 4
                        + kv_workspace_bytes
                        + tile_bytes;
                    let available =
                        free_vram(&ctx, &sysfs)?.saturating_sub(DRIVER_HEADROOM + workspace);
                    #[cfg(test)]
                    let available = match std::env::var("INK_TEST_IQ3_WEIGHT_BUDGET_BYTES") {
                        Ok(value) => available.min(value.parse()?),
                        Err(_) => available,
                    };
                    Ok(available)
                };
                (
                    None,
                    load_iq3(
                        model,
                        &stream,
                        prefill,
                        iq3_mode,
                        #[cfg(all(feature = "rocm", feature = "iq3"))]
                        iq3_api,
                        sparse,
                        headroom,
                        owner,
                    )?,
                )
            } else {
                load_q4()?
            };
            #[cfg(not(feature = "iq3"))]
            let (embedding, weights) = load_q4()?;
            let implants = super::implant::GpuPatchStack::new(
                &stream,
                inkspren_core::implant::PatchPlan::default(),
            )?;
            Ok(Self {
                decode_graphs: (prefill_width == 256)
                    .then(|| Box::new(std::array::from_fn(|_| None))),
                #[cfg(all(feature = "rocm", feature = "iq3"))]
                whole_decode: whole_decode::WholeDecode::default(),
                #[cfg(all(feature = "rocm", feature = "iq3"))]
                draft_taps: None,
                implants,
                profile: inkspren_core::GpuProfile::Fast,
                l17_coda: None,
                pb: stream.clone_htod(&model.pb)?,
                act: stream.alloc_zeros(act)?,
                policy_head: None,
                sparse: sparse.clone(),
                indexer: crate::indexer::LightningIndexer::from_options(&stream, sparse)?,
                loop_diag: crate::loop_diag::LoopDiag::from_options(sparse),
                wide: None,
                #[cfg(feature = "q4")]
                q4_integer,
                #[cfg(all(feature = "cuda", feature = "q4"))]
                q8_experts,
                swa: DenseKv::allocate(&stream, kv[0])?
                    .ok_or(crate::CacheError::AllocationFailed { buffer: "initial SWA KV" })?,
                full: DenseKv::allocate(&stream, kv[1])?
                    .ok_or(crate::CacheError::AllocationFailed { buffer: "initial full KV" })?,
                cs: stream.alloc_zeros(cs)?,
                toks: stream.alloc_zeros(token_capacity)?,
                selection: owner
                    .owns(OUTPUT_SET)
                    .then(|| Selection::new(&stream, model.n_vocab))
                    .transpose()?,
                #[cfg(feature = "serve")]
                live_device_capacity: None,
                #[cfg(feature = "serve")]
                live_packed_capacity: None,
                #[cfg(feature = "serve")]
                serve_graphs_enabled: true,
                stream: Arc::clone(&stream),
                ctx,
                sysfs,
                has_wmma,
                functions,
                weights,
                reload_key,
                #[cfg(all(test, feature = "serve"))]
                paged_calls: Default::default(),
                // Construct IQ3 staging after the backend and model buffers; early
                // construction regresses prefill even when staging is never used.
                embedding: match embedding {
                    Some(stage) => stage,
                    None => embed()?,
                },
            })
        };
        let mut device = match build() {
            Err(error) if previous.is_some() => return Err(reload::after_failure(error, &stream)),
            result => result?,
        };
        if device.indexer.is_some() {
            device.load_wht()?;
        }
        match &mut device.weights {
            WeightStorage::Q4(cache) => {
                if let Some(previous) = previous {
                    let recovered = reload::drain(&stream)
                        .and_then(|()| cache.recover(model, &stream, previous))
                        .and_then(|()| reload::drain(&stream));
                    if let Err(error) = recovered {
                        drop(device);
                        return Err(reload::after_failure(error, &stream));
                    }
                }
                if prefill.is_fast() && cache.resident[..N_PHYS].iter().any(Option::is_none) {
                    cache.hot = Some(hot_pairs::Cache::default());
                }
                cache.report();
            }
            #[cfg(feature = "iq3")]
            WeightStorage::Iq3 { .. } => {}
        }
        Ok(device)
    }

    pub(super) fn take_reload_hint(&mut self) -> Option<reload::Hint> {
        let key = self.reload_key.take()?;
        let cache = match &self.weights {
            WeightStorage::Q4(cache) => cache,
            #[cfg(feature = "iq3")]
            WeightStorage::Iq3 { .. } => unreachable!("only Q4 chat tracks placement"),
        };
        Some(reload::Hint::new(
            key,
            cache.resident.iter().map(Option::is_some).collect(),
        ))
    }

    pub(super) fn supports_wide_iq3(&self) -> bool {
        #[cfg(feature = "iq3")]
        if let WeightStorage::Iq3 { backend, .. } = &self.weights {
            return match backend.as_ref() {
                Iq3Backend::Native(native) => self.packed_dense() && native.supports_wide_prefill(),
                #[cfg(all(feature = "rocm", feature = "iq3"))]
                _ => false,
            };
        }
        false
    }

    /// Decode experts take Q8 activations (CUDA Q4 models; INK_Q4_INTEGER_GU=0 disables).
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub(super) fn q8_experts(&self) -> bool {
        #[cfg(all(feature = "cuda", feature = "q4"))]
        {
            self.q8_experts
        }
        #[cfg(not(all(feature = "cuda", feature = "q4")))]
        {
            false
        }
    }

    pub(super) fn q4_integer_prefill(&self) -> bool {
        #[cfg(feature = "q4")]
        {
            self.q4_integer.is_some()
        }
        #[cfg(not(feature = "q4"))]
        {
            false
        }
    }

    pub(super) fn wide_prefill_bytes(
        arena: Arena,
        width: usize,
        row_bytes: usize,
        _iq3: bool,
        _q4_integer: bool,
        _draft_taps: bool,
    ) -> usize {
        let mut bytes = arena.allocation_words() * size_of::<f32>() + width * row_bytes;
        #[cfg(all(feature = "rocm", feature = "iq3"))]
        if _draft_taps {
            bytes += width * draft_taps::TAP_ROW_WORDS * size_of::<u16>();
        }
        #[cfg(feature = "iq3")]
        if _iq3 {
            return bytes + super::native_experts::WideExpertScratch::bytes(width);
        }
        #[cfg(feature = "q4")]
        if _q4_integer {
            return bytes + q4_integer_words(width) * 4;
        }
        bytes
    }

    pub(super) fn try_wide_prefill(
        &mut self,
        arena: Arena,
        width: usize,
        row_bytes: usize,
    ) -> Result<bool> {
        debug_assert!(self.wide.is_none());
        let tile_bytes = width * row_bytes;
        let Some(mut tile) = DedicatedBuffer::allocate_words(
            &self.stream,
            tile_bytes,
                    )?
        else {
            return Ok(false);
        };
        let Some(mut act) = DedicatedBuffer::allocate_words(
            &self.stream,
            arena.allocation_words(),
                    )?
        else {
            return Ok(false);
        };
        #[cfg(feature = "iq3")]
        let experts = if matches!(self.weights, WeightStorage::Iq3 { .. }) {
            let Some(experts) =
                super::native_experts::WideExpertScratch::allocate(&self.stream, width)?
            else {
                return Ok(false);
            };
            Some(experts)
        } else {
            None
        };
        #[cfg(feature = "q4")]
        let q4_scratch = if self.q4_integer.is_some() {
            let Some(scratch) = DedicatedBuffer::allocate_words(
                &self.stream,
                q4_integer_words(width),
            )?
            else {
                return Ok(false);
            };
            Some(scratch)
        } else {
            None
        };
        #[cfg(all(feature = "rocm", feature = "iq3"))]
        let draft_taps = if self.draft_taps.as_ref().is_some_and(|t| width > t.capacity()) {
            let Some(buf) = DedicatedBuffer::allocate_words(
                &self.stream,
                width * draft_taps::TAP_ROW_WORDS,
            )?
            else {
                return Ok(false);
            };
            Some(buf)
        } else {
            None
        };
        let init = self
            .stream
            .memset_zeros(tile.buffer_mut())
            .and_then(|()| self.stream.memset_zeros(act.buffer_mut()))
            .and_then(|()| self.stream.synchronize());
        if let Err(error) = init {
            fence_for_drop(&self.stream);
            return Err(error.into());
        }
        let embedding = EmbeddingStage::dedicated(&self.stream, tile_bytes, row_bytes, tile)?;
        self.wide = Some(WideScratch {
            #[cfg(all(feature = "rocm", feature = "iq3"))]
            graph: None,
            #[cfg(all(feature = "rocm", feature = "iq3"))]
            draft_taps,
            arena,
            width,
            act,
            embedding,
            routes: vec![0.; width * TOPK].into_boxed_slice(),
            #[cfg(feature = "q4")]
            q4_scratch,
            #[cfg(feature = "iq3")]
            experts,
        });
        Ok(true)
    }

    pub(super) fn prefill_geometry(&self, arena: Arena, width: usize) -> (Arena, usize) {
        self.wide
            .as_ref()
            .map_or((arena, width), |wide| (wide.arena, wide.width))
    }

    pub(super) fn finish_wide_prefill(&mut self, base: Arena, keep_logits: bool) -> Result<()> {
        let wide = self.wide.take().expect("wide prefill was allocated");
        let copy = if keep_logits {
            let src = wide.arena.logits as usize;
            let dst = base.logits as usize..base.amax as usize;
            self.stream.memcpy_dtod(
                &wide.act.buffer().slice(src..src + dst.len()),
                &mut self.act.slice_mut(dst),
            )
        } else {
            Ok(())
        };
        let copy = driver::guard_cleanup(copy);
        let fence = driver::guard_cleanup(self.stream.synchronize());
        if fence.is_err() {
            fence_for_drop(&self.stream);
        }
        #[cfg(all(feature = "rocm", feature = "iq3"))]
        drop(wide.graph);
        let act = wide.act.retire();
        let embed = wide.embedding.retire();
        #[cfg(feature = "q4")]
        let q4 = wide.q4_scratch.map(DedicatedBuffer::retire).transpose();
        #[cfg(feature = "iq3")]
        let experts = wide
            .experts
            .map(super::native_experts::WideExpertScratch::retire)
            .transpose();
        copy?;
        fence?;
        act?;
        #[cfg(feature = "iq3")]
        experts?;
        #[cfg(feature = "q4")]
        q4?;
        embed
    }

    pub(super) fn project_policy(&mut self, offset: usize) -> Result<()> {
        if let Some(head) = &mut self.policy_head {
            let act = self
                .wide
                .as_mut()
                .map_or(&mut self.act, |wide| wide.act.buffer_mut());
            head.project(&self.stream, act, offset)?;
        }
        Ok(())
    }

    #[cfg(all(feature = "rocm", feature = "iq3"))]
    pub(super) fn policy_armed(&self) -> bool {
        self.policy_head.as_deref().is_some_and(super::policy_head::Head::armed)
    }

    pub(super) fn verify_policy(
        &mut self,
        arena: Arena,
        n_vocab: usize,
        winner: u32,
    ) -> Result<()> {
        let head = self.policy_head.as_mut().unwrap();
        debug_assert!(self.wide.is_none());
        head.verify(
            &self.stream,
            &self.act,
            arena.logits as usize,
            n_vocab,
            winner,
        )
    }

    /// A weight set this device holds, for kernels that take the weight base but never read it
    /// (the second shard of a split holds no layer 0).
    pub(super) fn housekeeping_weight(&self) -> usize {
        match &self.weights {
            WeightStorage::Iq3 { sets, .. } if sets[0].is_none() => OUTPUT_SET,
            _ => 0,
        }
    }

    /// Address of this shard's implant signal values (`MAX_SLOTS` f32), when a plan installed any.
    #[cfg(all(feature = "rocm", feature = "iq3"))]

    pub(super) fn signal_bus_address(&self) -> Option<u64> {
        self.implants.signal_values_address(&self.stream)
    }

    pub(super) fn active_act(&self) -> &Buffer<f32> {
        self.wide
            .as_ref()
            .map_or(&self.act, |wide| wide.act.buffer())
    }

    pub(super) fn active_act_mut(&mut self) -> &mut Buffer<f32> {
        self.wide
            .as_mut()
            .map_or(&mut self.act, |wide| wide.act.buffer_mut())
    }

    pub(super) fn read_logits(&self, arena: Arena, n_vocab: usize) -> Result<Vec<f32>> {
        let mut logits = vec![0.; n_vocab];
        self.copy_logits(arena, &mut logits)?;
        Ok(logits)
    }

    pub(super) fn copy_logits(&self, arena: Arena, logits: &mut [f32]) -> Result<()> {
        self.check_experts()?;
        let start = arena.logits as usize;
        self.stream.memcpy_dtoh(
            &self.active_act().slice(start..start + logits.len()),
            logits,
        )?;
        Ok(())
    }

    pub fn stage_experts(
        &mut self,
        model: &RuntimeModel,
        index: usize,
        route: usize,
        reuse: bool,
        generation: bool,
    ) -> Result<Option<[u32; 8]>> {
        let act = self
            .wide
            .as_ref()
            .map_or(&self.act, |wide| wide.act.buffer());
        let weights = match &mut self.weights {
            WeightStorage::Q4(cache) => cache,
            #[cfg(feature = "iq3")]
            WeightStorage::Iq3 { .. } => return Ok(None),
        };
        if weights.resident[index].is_some() {
            return Ok(None);
        }
        debug_assert_eq!(weights.active_cold, Some(index));
        let mut ids = [0f32; TOPK];
        self.stream
            .memcpy_dtoh(&act.slice(route..route + TOPK), &mut ids[..])?;
        let experts = model.layers[index]
            .experts
            .q4()
            .expect("Q4 staging uses Q4 weights");
        let hot_mask = weights.hot.as_ref().map_or(0, |hot| hot.mask(index));
        let mut hit = false;
        for id in ids {
            let expert = id as usize;
            assert!(expert < NEXP && id == expert as f32);
            if generation {
                if let Some(hot) = &mut weights.hot {
                    hot.observe(index, expert);
                }
            }
            let bit = 1u128 << expert;
            if hot_mask & bit != 0 {
                hit = true;
                continue;
            }
            if reuse && weights.staged_experts & bit != 0 {
                continue;
            }
            for stack in [experts.gu, experts.dn] {
                let bytes = stack.expert_bytes as usize;
                let offset = stack.off as usize + expert * bytes;
                let data = model.weights[index].packed_span(&model.g, offset, bytes);
                self.stream
                    .memcpy_htod(data, &mut weights.staging.slice_mut(offset..offset + bytes))?;
            }
            weights.staged_experts |= bit;
        }
        Ok(hit.then(|| weights.hot.as_ref().unwrap().args(index, &self.stream)))
    }

    pub(super) fn stage_expert_batch(
        &mut self,
        model: &RuntimeModel,
        index: usize,
        batch: super::abi::MoeBatchArgs,
        dest: u32,
    ) -> Result<Option<[u32; 8]>> {
        let cache = match &self.weights {
            WeightStorage::Q4(cache) => cache,
            #[cfg(feature = "iq3")]
            _ => unreachable!("Q4 batch staging"),
        };
        if cache.resident[index].is_some() {
            return Ok(None);
        }
        debug_assert_eq!(cache.active_cold, Some(index));
        let count = batch.token_count as usize * TOPK;
        let start = dest as usize;
        let end = start + count;
        debug_assert!(
            batch.moe.sel_off + TOPK as u32 <= batch.arena_stride
                && batch.arena_base as usize + batch.arena_stride as usize <= start
                && end <= self.active_act().len()
        );
        let args = super::abi::MoeBatchArgs {
            sum_off: dest,
            ..batch
        };
        self.dispatch(
            KernelId::GatherRoutes,
            &ArgPack::new(&[args]),
            LaunchConfig {
                grid_dim: (count.div_ceil(256) as u32, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            },
            index,
            true,
            0..end,
        )?;
        let mut narrow_routes = [0.; super::prefill::FAST_PREFILL_WIDTH * TOPK];
        let (act, ids) = match &mut self.wide {
            Some(wide) => (wide.act.buffer(), &mut wide.routes[..count]),
            None => (&self.act, &mut narrow_routes[..count]),
        };
        self.stream.memcpy_dtoh(&act.slice(start..end), ids)?;
        let wanted = ids.iter().fold(0u128, |mask, &id| {
            let expert = id as usize;
            assert!(expert < NEXP && id == expert as f32);
            mask | (1u128 << expert)
        });
        let cache = match &mut self.weights {
            WeightStorage::Q4(cache) => cache,
            #[cfg(feature = "iq3")]
            _ => unreachable!("Q4 batch staging"),
        };
        let hot_mask = cache.hot.as_ref().map_or(0, |hot| hot.mask(index));
        let missing = wanted & !hot_mask;
        let new = missing & !cache.staged_experts;
        let experts = model.layers[index].experts.q4().unwrap();
        for run in expert_runs(new) {
            for stack in [experts.gu, experts.dn] {
                let bytes = stack.expert_bytes as usize;
                let offset = stack.off as usize + run.start * bytes;
                let len = run.len() * bytes;
                let data = model.weights[index].packed_span(&model.g, offset, len);
                self.stream
                    .memcpy_htod(data, &mut cache.staging.slice_mut(offset..offset + len))?;
            }
        }
        cache.staged_experts |= missing;
        Ok((wanted & hot_mask != 0).then(|| cache.hot.as_ref().unwrap().args(index, &self.stream)))
    }

    #[cfg(feature = "q4")]
    pub(super) fn q4_integer_gu(
        &mut self,
        layer: usize,
        batch: super::abi::MoeBatchArgs,
        ff: usize,
        hot: Option<[u32; 8]>,
    ) -> Result<bool> {
        let Some(gu) = self.q4_integer.as_mut().filter(|_| batch.token_count >= 8) else {
            return Ok(false);
        };
        let (act, scratch) = match &mut self.wide {
            Some(wide) => (
                wide.act.buffer_mut(),
                wide.q4_scratch.as_mut().map(DedicatedBuffer::buffer_mut),
            ),
            None => (&mut self.act, None),
        };
        let args = super::abi::HotArgs {
            hot: hot.unwrap_or_default(),
            moe: batch,
        };
        gu.submit(&self.stream, self.weights.get(layer), act, args, ff, scratch)?;
        Ok(true)
    }

    #[cfg(feature = "q4")]
    pub(super) fn q4_integer_down_q3k(
        &mut self,
        layer: usize,
        batch: super::abi::MoeBatchArgs,
        hot: Option<[u32; 8]>,
    ) -> Result<()> {
        let gu = self.q4_integer.as_mut().expect("q4_integer_gu ran this batch");
        let (act, scratch) = match &mut self.wide {
            Some(wide) => (
                wide.act.buffer_mut(),
                wide.q4_scratch.as_mut().map(DedicatedBuffer::buffer_mut),
            ),
            None => (&mut self.act, None),
        };
        let args = super::abi::HotArgs {
            hot: hot.unwrap_or_default(),
            moe: batch,
        };
        gu.submit_down_q3k(&self.stream, self.weights.get(layer), act, args, scratch)
    }

    /// Runs the down projection over the plan the last `q4_integer_gu` left; only valid right
    /// after it returned true for the same batch.
    #[cfg(all(feature = "cuda", feature = "q4"))]
    pub(super) fn q4_integer_down(
        &mut self,
        layer: usize,
        batch: super::abi::MoeBatchArgs,
        hot: Option<[u32; 8]>,
    ) -> Result<()> {
        let gu = self.q4_integer.as_mut().expect("q4_integer_gu ran this batch");
        let (act, scratch) = match &mut self.wide {
            Some(wide) => (
                wide.act.buffer_mut(),
                wide.q4_scratch.as_mut().map(DedicatedBuffer::buffer_mut),
            ),
            None => (&mut self.act, None),
        };
        let args = super::abi::HotArgs {
            hot: hot.unwrap_or_default(),
            moe: batch,
        };
        gu.submit_down(&self.stream, self.weights.get(layer), act, args, scratch)
    }

    #[cfg(not(feature = "q4"))]
    pub(super) fn q4_integer_gu(
        &mut self,
        _layer: usize,
        _batch: super::abi::MoeBatchArgs,
        _ff: usize,
        _hot: Option<[u32; 8]>,
    ) -> Result<bool> {
        Ok(false)
    }

    #[cfg(not(feature = "q4"))]
    pub(super) fn q4_integer_down_q3k(
        &mut self,
        _layer: usize,
        _batch: super::abi::MoeBatchArgs,
        _hot: Option<[u32; 8]>,
    ) -> Result<()> {
        unreachable!("q4_integer_gu returned false")
    }

    pub(super) fn reserve_tokens(&mut self, required: usize, limit: usize) -> Result<()> {
        let cap = inkspren_core::context::grow_tape(self.toks.len(), required, limit)
            .ok_or(crate::CacheError::TokenBufferOverflow)?;
        if cap == self.toks.len() {
            return Ok(());
        }
        let bytes = cap
            .checked_mul(size_of::<i32>())
            .ok_or(crate::CacheError::TokenBufferOverflow)?;
        if self.hot_pair_bytes() != 0 {
            let live = self.cache_headroom(0)?;
            if live.hip_free.min(live.pci_free) < bytes {
                self.release_hot_pairs()?;
            }
        }
        let mut next = self.stream.alloc_zeros(cap)?;
        self.stream
            .memcpy_dtod(&self.toks, &mut next.slice_mut(..self.toks.len()))?;
        if self.has_decode_graphs() {
            self.stream.synchronize()?;
            self.invalidate_decode_graphs();
        }
        self.toks = next;
        Ok(())
    }

    pub(super) fn cache_headroom(&self, reserve: usize) -> Result<super::cache::Headroom> {
        self.pager_headroom(0, reserve)
    }

    pub(super) fn physical_headroom(&self, reserve: usize) -> Result<super::cache::Headroom> {
        let (hip_free, pci_free) = crate::driver::device_free(&self.ctx, &self.sysfs)?;
        Ok(super::cache::Headroom {
            hip_free,
            pci_free,
            reserve_bytes: DRIVER_HEADROOM + reserve,
        })
    }

    pub(super) fn pager_headroom(
        &self,
        _pager_bytes: usize,
        reserve: usize,
    ) -> Result<super::cache::Headroom> {
        let physical = self.physical_headroom(reserve)?;
        if let Some(remaining) = self.remaining_device_budget(_pager_bytes) {
            let available = physical.available().min(remaining.saturating_sub(reserve));
            return Ok(super::cache::Headroom {
                hip_free: available,
                pci_free: available,
                reserve_bytes: 0,
            });
        }
        Ok(physical)
    }

    #[cfg(feature = "rocm")]
    pub(super) fn check_live_packed_growth(&self, _device: usize, _backing: usize, _additional: usize) -> Result<()> {
        #[cfg(feature = "serve")]
        if let Some((cap, fixed)) = self.live_packed_capacity {
            let owned = fixed + self.sequence_fixed_bytes(self.toks.len())
                + self.swa.buffer().num_bytes() + self.full.buffer().num_bytes()
                + _device + _backing;
            if _additional > cap.saturating_sub(owned) {
                return Err(crate::CacheError::LiveKvBudgetExceeded {
                    needed: _additional,
                    owned,
                    cap,
                }
                .into());
            }
        }
        Ok(())
    }

    pub(super) fn remaining_device_budget(&self, _pager_bytes: usize) -> Option<usize> {
        #[cfg(feature = "serve")]
        if let Some((cap, others)) = self.live_device_capacity {
            let committed = others
                + self.swa.buffer().num_bytes()
                + self.full.buffer().num_bytes()
                + self.cs.num_bytes()
                + self.toks.num_bytes()
                + self.sequence_detector_bytes()
                + _pager_bytes;
            return Some(cap.saturating_sub(committed));
        }
        None
    }

    pub(super) fn check_required_kv(&self, pager_bytes: usize, additional: usize) -> Result<()> {
        if let Some(remaining) = self.remaining_device_budget(pager_bytes) {
            if additional > remaining {
                return Err(crate::CacheError::DeviceBudgetExceeded {
                    required: additional,
                    remaining,
                }
                .into());
            }
        }
        Ok(())
    }

    pub fn reset(&mut self) -> Result<()> {
        #[cfg(feature = "iq3")]
        if let WeightStorage::Iq3 { backend, .. } = &mut self.weights {
            if let Some(native) = backend.native() {
                native.reset()?;
            }
        }
        // Every cache reader is bounded by the new sequence position, so old K/V is unreachable.
        self.stream.memset_zeros(&mut self.cs)?;
        Ok(())
    }

    /// Places one already-normalized residual row in the arena row the embedding stage
    /// writes for the same position. The copy queues on the stage's stream, so layer 0
    /// reads it at the same point the lookup would have landed, without a host roundtrip.
    pub(super) fn stage_media_row(
        &mut self,
        arena: Arena,
        row: usize,
        image: &super::ImageRows,
        image_row: usize,
    ) -> Result<()> {
        if image.uploaded.get().is_none() {
            let started = std::time::Instant::now();
            let source = &image.values[image_row * E..];
            let values = self.stream.clone_htod(source)?;
            assert!(image.uploaded.set((image_row, values)).is_ok());
            if std::env::var_os("INK_CONCURRENCY_TRACE").is_some() {
                eprintln!("[inkspren] vision upload_bytes={} enqueue_us={}", size_of_val(source), started.elapsed().as_micros());
            }
        }
        let (first, values) = image.uploaded.get().unwrap();
        let start = arena.rows(row..row + 1).start + Arena::vec(0) as usize;
        let act = match &mut self.wide {
            Some(wide) => wide.act.buffer_mut(),
            None => &mut self.act,
        };
        let stream = self.stream.clone();
        let src = (image_row - first) * E;
        stream.memcpy_dtod(&values.slice(src..src + E), &mut act.slice_mut(start..start + E))?;
        Ok(())
    }

    /// Rows of the leased wide arena (`0` without one).
    pub(super) fn wide_width(&self) -> usize {
        self.wide.as_ref().map_or(0, |wide| wide.width)
    }

    /// Rounds the wide embedding stage's pinned upload buffer through `stages` buffers.
    pub(super) fn set_embedding_ring(&mut self, stages: usize) -> Result<()> {
        match self.wide.as_mut() {
            Some(wide) => wide.embedding.set_ring(&self.stream, stages),
            None => Ok(()),
        }
    }

    pub(super) fn stage_embedding(&mut self, model: &RuntimeModel, ids: &[u32]) -> Result<()> {
        let embedding = self
            .wide
            .as_mut()
            .map_or(&mut self.embedding, |wide| &mut wide.embedding);
        embedding.upload(&self.stream, model, ids)
    }

    pub fn bind(&mut self, model: &RuntimeModel, weight: usize) -> Result<()> {
        match &mut self.weights {
            WeightStorage::Q4(cache) => cache.bind(weight, model, &self.stream),
            #[cfg(feature = "iq3")]
            WeightStorage::Iq3 { .. } => Ok(()),
        }
    }

    /// Copy the requested prediction and any native-expert receipt, then wait once.
    pub(super) fn select(&mut self, input: SelectionInput) -> Result<Selected<'_>> {
        let selection = self.selection.as_mut().ok_or(crate::ScheduleError::UnsupportedOption {
            option: "INK_ROCM_DEVICES",
            requirement: "sampling runs on the shard that owns the output head",
        })?;
        match input {
            SelectionInput::Token(pos) => self.stream.memcpy_dtoh(
                &self.toks.slice(pos..pos + 1),
                &mut HostPrefix(selection.token.as_mut(), 1),
            )?,
            SelectionInput::Logits { offset, count } => {
                let start = offset as usize;
                let act = self.wide.as_ref().map_or(&self.act, |wide| wide.act.buffer());
                self.stream.memcpy_dtoh(
                    &act.slice(start..start + count),
                    &mut HostPrefix(selection.logits.as_mut(), count),
                )?;
            }
            SelectionInput::SampleCands { offset, count, softcap, temp } => {
                let start = offset as usize;
                let act = self.wide.as_ref().map_or(&self.act, |wide| wide.act.buffer());
                let logits = act.slice(start..start + count);
                let n = u32::try_from(count)?;
                let cfg = LaunchConfig {
                    grid_dim: (128, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                };
                unsafe {
                    self.stream
                        .launch_builder(self.functions.require(KernelId::SampleCands1))
                        .arg(&logits)
                        .arg(&mut selection.cands_blk)
                        .arg(&mut selection.cands_dev)
                        .arg(&n)
                        .arg(&softcap)
                        .launch(cfg)?;
                    self.stream
                        .launch_builder(self.functions.require(KernelId::SampleCands2))
                        .arg(&logits)
                        .arg(&selection.cands_blk)
                        .arg(&mut selection.cands_dev)
                        .arg(&n)
                        .arg(&softcap)
                        .arg(&temp)
                        .launch(cfg)?;
                }
                self.stream.memcpy_dtoh(
                    &selection.cands_dev,
                    &mut HostPrefix(selection.cands.as_mut(), 516),
                )?;
            }
        }
        #[cfg(feature = "iq3")]
        let mut receipt = false;
        #[cfg(feature = "iq3")]
        if let WeightStorage::Iq3 { backend, .. } = &self.weights {
            let native = match backend.as_ref() {
                Iq3Backend::Native(native) => Some(native),
                #[cfg(all(feature = "rocm", feature = "iq3"))]
                Iq3Backend::Hybrid { native, .. } => Some(native),
                #[cfg(all(feature = "rocm", feature = "iq3"))]
                Iq3Backend::Reference(_) => None,
            };
            if let Some(native) = native {
                self.stream.memcpy_dtoh(native.failed(), &mut HostPrefix(selection.failed.as_mut(), 1))?;
                receipt = true;
            }
        }
        self.stream.synchronize()?;
        // SAFETY: all writes above used this stream and have completed; the held borrow
        // excludes any further submission into the returned region.
        unsafe {
            #[cfg(feature = "iq3")]
            if receipt && selection.failed.completed_slice()[0] != 0 {
                return Err(crate::ModelError::ExpertKernelFailed.into());
            }
            Ok(match input {
                SelectionInput::Token(_) => Selected::Token(selection.token.completed_slice()[0] as u32),
                SelectionInput::Logits { count, .. } => Selected::Logits(&selection.logits.completed_slice()[..count]),
                SelectionInput::SampleCands { .. } => Selected::SampleCands(&selection.cands.completed_slice()[..516]),
            })
        }
    }


    pub(crate) fn check_experts(&self) -> Result<()> {
        #[cfg(feature = "iq3")]
        if let WeightStorage::Iq3 { backend, .. } = &self.weights {
            match backend.as_ref() {
                Iq3Backend::Native(native) => native.check()?,
                #[cfg(all(feature = "rocm", feature = "iq3"))]
                Iq3Backend::Hybrid { native, .. } => native.check()?,
                #[cfg(all(feature = "rocm", feature = "iq3"))]
                Iq3Backend::Reference(_) => {}
            }
        }
        Ok(())
    }

    pub(super) fn packed_dense(&self) -> bool {
        self.functions.get(KernelId::MvQkWmma).is_some()
    }

    pub(super) fn has_wmma(&self) -> bool {
        self.has_wmma
    }

    #[cfg(all(feature = "rocm", feature = "iq3"))]
    pub(super) fn prefill_graph_mut(&mut self) -> Option<&mut super::prefill_graph::Cache> {
        self.wide.as_mut()?.graph.as_mut()
    }

    #[cfg(all(feature = "rocm", feature = "iq3"))]
    pub(super) fn prefill_graph_active(&self) -> bool {
        self.wide.as_ref().and_then(|wide| wide.graph.as_ref()).is_some_and(|cache| cache.active())
    }

    #[cfg(all(feature = "rocm", feature = "iq3"))]
    pub(super) fn start_prefill_graphs(&mut self, rows: usize, pager_bytes: usize, encoding: Encoding) -> Result<()> {
        let width = self.wide.as_ref().unwrap().width;
        // Tiny requests and small fallback leases stay on the established eager path.
        if rows < 2048 || width < 1024 || self.remaining_device_budget(pager_bytes).is_some()
            || !self.implants.plan().is_empty() || self.implants.has_persona() || self.implants.has_imsa()
            || !matches!(&self.weights, WeightStorage::Iq3 { backend, spill: None, .. } if matches!(backend.mode(), Iq3Mode::Native))
        {
            return Ok(());
        }
        match super::prefill_graph::Cache::new(&self.stream, width, encoding) {
            Ok(cache) => self.wide.as_mut().unwrap().graph = Some(cache),
            Err(err) if err.is_oom() => {
                crate::driver::acknowledge_oom(&self.ctx)?;
            }
            Err(err) => return Err(err),
        }
        Ok(())
    }

    pub(super) fn uses_native_iq3_prefill(&self) -> bool {
        #[cfg(feature = "iq3")]
        if let WeightStorage::Iq3 { backend, .. } = &self.weights {
            return backend.mode().uses_native(false, 1);
        }
        false
    }

    #[cfg(all(feature = "rocm", feature = "iq3"))]
    pub(super) fn uses_resident_native_iq3(&self) -> bool {
        matches!(&self.weights, WeightStorage::Iq3 { backend, spill: None, .. }
            if matches!(backend.as_ref(), Iq3Backend::Native(_)))
    }

    pub(super) fn patch_plan(&self) -> &inkspren_core::implant::PatchPlan {
        self.implants.plan()
    }

    pub(super) fn set_patch_plan(
        &mut self,
        model: &RuntimeModel,
        plan: inkspren_core::implant::PatchPlan,
    ) -> Result<()> {
        #[cfg(all(feature = "rocm", feature = "iq3"))]
        self.clear_whole_decode()?;
        self.implants.set_plan(&self.stream, Some(model), plan)?;
        self.implants
            .sync_pb(&self.stream, model, &mut self.pb)?;
        Ok(())
    }

    #[cfg(any(feature = "rocm", feature = "cuda"))]
    pub(super) fn attach_imsa_raw(
        &mut self,
        model: &RuntimeModel,
        path: String,
        raw: inkspren_core::multistream::imsa::Adapter,
    ) -> Result<()> {
        #[cfg(all(feature = "rocm", feature = "iq3"))]
        self.clear_whole_decode()?;
        self.implants
            .attach_imsa_raw(&self.stream, model, &mut self.pb, path, raw)
    }

    #[cfg(any(feature = "rocm", feature = "cuda"))]
    pub(super) fn imsa_adapter(&self) -> Option<&super::multistream::NativeAdapter> {
        self.implants.imsa()
    }

    #[cfg(any(feature = "rocm", feature = "cuda"))]
    pub(super) fn has_imsa(&self) -> bool {
        self.implants.has_imsa()
    }

    #[cfg(any(feature = "rocm", feature = "cuda"))]
    pub(super) fn ms_embed_imsa(
        &mut self,
        rows: std::ops::Range<usize>,
        args: &multistream::Embed,
        iq4_xs: bool,
    ) -> Result<()> {
        let ad = self.implants.imsa().ok_or(crate::MultistreamGpuError::MissingAdapter)?;
        let mut dst = self.act.slice_mut(rows);
        let kernel = if iq4_xs {
            &ad.kernels.embed_iq4_xs
        } else {
            &ad.kernels.embed
        };
        let mut call = self.stream.launch_builder(kernel);
        call.arg(self.embedding.tile())
            .arg(&self.pb)
            .arg(&mut dst)
            .arg(&ad.kernels.payload)
            .arg(args);
        unsafe {
            call.launch(LaunchConfig {
                grid_dim: (1, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })?;
        }
        Ok(())
    }

    #[cfg(any(feature = "rocm", feature = "cuda"))]
    pub(super) fn ms_lora_imsa(
        &mut self,
        rows: std::ops::Range<usize>,
        args: &multistream::Lora,
        add_b: bool,
    ) -> Result<()> {
        let ad = self.implants.imsa().ok_or(crate::MultistreamGpuError::MissingAdapter)?;
        let mut dst = self.act.slice_mut(rows);
        let mut call = self.stream.launch_builder(&ad.kernels.lora_a);
        call.arg(&mut dst).arg(&ad.kernels.payload).arg(args);
        unsafe {
            call.launch(LaunchConfig {
                grid_dim: (args.rank, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })?;
        }
        if add_b {
            let mut call = self.stream.launch_builder(&ad.kernels.lora_b);
            call.arg(&mut dst).arg(&ad.kernels.payload).arg(args);
            unsafe {
                call.launch(LaunchConfig {
                    grid_dim: (args.out_dim.div_ceil(256), 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
            }
        }
        Ok(())
    }

    #[cfg(any(feature = "rocm", feature = "cuda"))]
    pub(super) fn ms_prepare_output_imsa(
        &mut self,
        rows: std::ops::Range<usize>,
        args: &multistream::Output,
    ) -> Result<()> {
        let ad = self.implants.imsa().ok_or(crate::MultistreamGpuError::MissingAdapter)?;
        let mut dst = self.act.slice_mut(rows);
        let mut call = self.stream.launch_builder(&ad.kernels.output);
        call.arg(&mut dst).arg(&ad.kernels.payload).arg(args);
        unsafe {
            call.launch(LaunchConfig {
                grid_dim: (1, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })?;
        }
        Ok(())
    }

    #[cfg(any(feature = "rocm", feature = "cuda"))]
    pub(super) fn ms_ctrl_gf_imsa(
        &mut self,
        rows: std::ops::Range<usize>,
        args: &multistream::CtrlGf,
    ) -> Result<()> {
        let ad = self.implants.imsa().ok_or(crate::MultistreamGpuError::MissingAdapter)?;
        let mut dst = self.act.slice_mut(rows);
        let mut call = self.stream.launch_builder(&ad.kernels.ctrl_gf);
        call.arg(&self.pb)
            .arg(&mut dst)
            .arg(&ad.kernels.payload)
            .arg(args);
        unsafe {
            call.launch(LaunchConfig {
                grid_dim: ((super::model::E / 256) as u32, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })?;
        }
        Ok(())
    }

    #[allow(dead_code)]
    pub(super) fn set_patch_param(
        &mut self,
        model: &RuntimeModel,
        patch_name: &str,
        key: &str,
        value: f32,
    ) -> Result<bool> {
        #[cfg(all(feature = "rocm", feature = "iq3"))]
        self.clear_whole_decode()?;
        self.implants.set_param(
            &self.stream,
            Some(model),
            Some(&mut self.pb),
            patch_name,
            key,
            value,
        )
    }

    pub(super) fn record_policy_verdict(&mut self, verdict: f32) -> Result<()> {
        self.implants.record_policy_verdict(&self.stream, verdict)
    }

    pub(super) fn has_persona_attn_proj(&self, layer: usize) -> bool {
        self.implants.has_persona_attn_proj(layer)
    }

    pub(super) fn has_persona_wo(&self, layer: usize) -> bool {
        self.implants.has_persona_wo(layer)
    }

    pub(super) fn has_persona_moe(&self, layer: usize) -> bool {
        self.implants.has_persona_moe(layer)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_post_attn_proj(
        &mut self,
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
        unsafe {
            self.implants.run_post_attn_proj(
                &self.stream,
                &mut self.act,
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
                trial,
            )
        }
    }

    pub(super) fn run_post_attn_out_proj(
        &mut self,
        layer: usize,
        x_base_off: u32,
        y_base_off: u32,
        row_stride: u32,
        tokens: u32,
        trial: bool,
    ) -> Result<()> {
        unsafe {
            self.implants.run_post_attn_out_proj(
                &self.stream,
                &mut self.act,
                layer,
                x_base_off,
                y_base_off,
                row_stride,
                tokens,
                trial,
            )
        }
    }

    pub(super) fn reset_implants(&mut self) -> Result<()> {
        if let Some(st) = &mut self.l17_coda {
            st.in_thinking = false;
            st.dirty = true;
        }
        self.sync_l17_coda()?;
        self.implants.reset_session(&self.stream)
    }

    pub(super) fn set_loop_break_strength(&mut self, strength: u8) {
        self.implants.set_loop_break_strength(strength);
    }

    pub(super) fn set_profile(&mut self, profile: inkspren_core::GpuProfile) {
        self.profile = profile;
    }

    pub(super) fn stage_moe_pack(&self, slot: usize) -> (u32, u32) {
        self.profile.stage_moe_pack(slot)
    }

    pub(super) fn enable_l17_coda(
        &mut self,
        scale: f32,
        dir: &[f32],
        think_id: u32,
        end_msg_id: u32,
        text_id: u32,
    ) -> Result<()> {
        if scale == 0.0 || !scale.is_finite() {
            self.l17_coda = None;
            return Ok(());
        }
        assert_eq!(dir.len(), E, "L17-Coda direction length must equal E ({E})");
        let mut host = Vec::with_capacity(E + 1);
        host.extend_from_slice(dir);
        host.push(0.0f32);
        let dir_and_scale = self.stream.clone_htod(&host)?;
        self.l17_coda = Some(L17CodaState {
            dir_and_scale,
            scale,
            think_id,
            end_msg_id,
            text_id,
            in_thinking: false,
            dirty: false,
        });
        Ok(())
    }

    pub(super) fn observe_prompt_tokens(&mut self, tokens: &[u32]) -> Result<()> {
        if let Some(st) = &mut self.l17_coda {
            let prev = st.in_thinking;
            for &tk in tokens {
                if st.think_id != 0 && tk == st.think_id {
                    st.in_thinking = true;
                } else if (st.end_msg_id != 0 && tk == st.end_msg_id)
                    || (st.text_id != 0 && tk == st.text_id)
                {
                    st.in_thinking = false;
                }
            }
            if st.in_thinking != prev {
                st.dirty = true;
            }
        }
        self.sync_l17_coda()
    }

    pub(super) fn sync_l17_coda(&mut self) -> Result<()> {
        if let Some(st) = &mut self.l17_coda {
            if st.dirty {
                let live = if st.in_thinking { st.scale } else { 0.0f32 };
                self.stream
                    .memcpy_htod(&[live], &mut st.dir_and_scale.slice_mut(E..E + 1))?;
                st.dirty = false;
            }
        }
        Ok(())
    }

    pub(super) fn l17_coda_dispatch_info(&self) -> Option<(u64, u32, u32)> {
        let st = self.l17_coda.as_ref()?;
        let ptr = st.dir_and_scale.device_ptr(&self.stream).0 as u64;
        Some((ptr, st.end_msg_id, st.text_id))
    }

    pub(super) fn observe_committed_token(&mut self, token: u32) {
        if let Some(st) = &mut self.l17_coda {
            let prev = st.in_thinking;
            if st.think_id != 0 && token == st.think_id {
                st.in_thinking = true;
            } else if (st.end_msg_id != 0 && token == st.end_msg_id)
                || (st.text_id != 0 && token == st.text_id)
            {
                st.in_thinking = false;
            }
            if st.in_thinking != prev {
                st.dirty = true;
            }
        }
        self.implants.observe_committed_token(token);
    }

    pub(super) fn flush_cycle_escape(&mut self) -> Result<bool> {
        self.sync_l17_coda()?;
        self.implants.flush_cycle_escape(&self.stream)
    }

    pub(super) fn take_cycle_ban_token(&mut self) -> Option<u32> {
        self.implants.take_cycle_ban_token()
    }

    pub(super) fn read_implant_trace(&self) -> Result<inkspren_core::implant::FireTrace> {
        self.implants.read_fire_trace(&self.stream)
    }

    pub(super) fn patch_cache_key(&self) -> u64 {
        self.implants.cache_key()
    }

    pub(super) fn loopcd_alpha(&self) -> f32 {
        self.implants.loopcd_alpha().unwrap_or(0.30)
    }

    pub(super) fn moe_hook_active(&self, layer: usize, slot: usize, generation: bool) -> bool {
        self.implants.moe_hook_active(layer, slot, generation)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_pre_attn_out_proj(
        &mut self,
        layer: usize,
        slot: usize,
        generation: bool,
        base_off: u32,
        row_stride: u32,
        tokens: u32,
    ) -> Result<()> {
        if !self.implants.has_pre_attn_hooks() {
            return Ok(());
        }
        unsafe {
            self.implants.run_pre_attn_out_proj(
                &self.stream,
                &mut self.act,
                layer,
                slot,
                generation,
                base_off,
                row_stride,
                tokens,
            )
        }
    }

    pub(super) fn run_q4_moe_sensors_decode(
        &mut self,
        layer: usize,
        slot: usize,
        routes_off: u32,
        act_off: u32,
    ) -> Result<()> {
        if !self.implants.has_moe_sensors() {
            return Ok(());
        }
        unsafe {
            self.implants.run_moe_sensors_decode(
                &self.stream, &self.act, &self.act, layer, slot, routes_off, act_off,
            )
        }
    }

    #[cfg(feature = "iq3")]
    pub(super) fn uses_native_experts(&self, generation: bool, tokens: usize) -> bool {
        matches!(
            &self.weights,
            WeightStorage::Iq3 { backend, .. } if backend.mode().uses_native(generation, tokens)
        )
    }

    #[cfg(feature = "iq3")]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn iq3_experts(
        &mut self,
        model: &RuntimeModel,
        layer: usize,
        slot: usize,
        experts: &Iq3Experts,
        rows: ExpertRows,
        post: Option<(PostOffsets, [u32; 3])>,
        generation: bool,
        trial: bool,
        post_rows: usize,
    ) -> Result<()> {
        #[cfg(all(feature = "rocm", feature = "iq3"))]
        if let Some(graph) = self.prefill_graph_mut().filter(|g| g.active()) {
            assert!(!generation && post.is_none());
            let command = super::prefill_graph::Command::Experts { layer, slot, rows, post_rows };
            if graph.command(command, None)?.0 {
                return Ok(());
            }
        }
        let WeightStorage::Iq3 {
            backend,
            sets,
            spill,
        } = &mut self.weights
        else {
            unreachable!("IQ3 operands require resident IQ3 weights")
        };
        let weights = sets[layer].as_ref().unwrap();
        if backend.mode().uses_native(generation, rows.tokens) {
            let native = backend.native().unwrap();
            let (act, scratch) = match self.wide.as_mut() {
                Some(wide) => {
                    debug_assert!(!generation && post.is_none());
                    (wide.act.buffer_mut(), Some(wide.experts.as_mut().unwrap()))
                }
                None => (&mut self.act, None),
            };
            let addresses = if let Some(spill) = spill.as_mut().filter(|s| s.cold(layer)) {
                let first = native.staging_rows(rows, act.len(), post_rows, scratch.as_deref())?;
                Some(spill.stage(
                    &self.stream,
                    &native.spill_mask,
                    model,
                    layer,
                    act,
                    rows,
                    first,
                )?)
            } else {
                None
            };
            // Staged addresses and kernels share this stream, outside decode graph capture.
            return unsafe {
                native.submit(
                    layer,
                    slot,
                    weights,
                    &self.pb,
                    experts,
                    act,
                    rows,
                    model.situ,
                    addresses,
                    post.map(|(offsets, prefix)| (&mut self.cs, offsets, prefix)),
                    post_rows,
                    generation,
                    trial,
                    scratch,
                    &mut self.implants,
                )
            };
        }
        #[cfg(all(feature = "rocm", feature = "iq3"))]
        {
            let bridge = match backend.as_mut() {
                Iq3Backend::Reference(bridge)
                | Iq3Backend::Hybrid {
                    reference: bridge, ..
                } => bridge,
                Iq3Backend::Native(_) => unreachable!(),
            };
            // The exclusive native router produces the bridge's ordered top-k operands.
            unsafe {
                bridge.submit(
                    weights,
                    &self.pb,
                    experts,
                    &mut self.act,
                    rows,
                    model.situ.beta,
                    model.situ.linear_beta,
                    post.map(|(offsets, _)| (&mut self.cs, offsets)),
                )
            }
        }
        #[cfg(feature = "cuda")]
        unreachable!("CUDA IQ3 mode is always native")
    }

    #[cfg(any(feature = "serve", all(feature = "rocm", feature = "iq3")))]
    pub(super) fn weight_report(&self) -> (Vec<usize>, usize, usize, usize) {
        let (sets, stage) = match &self.weights {
            WeightStorage::Q4(w) => (&w.resident, w.staging.len()),
            #[cfg(feature = "iq3")]
            WeightStorage::Iq3 { sets, spill, .. } => {
                (sets, spill.as_ref().map_or(0, |s| s.bytes()))
            }
        };
        let ids = sets
            .iter()
            .enumerate()
            .filter_map(|(i, w)| w.as_ref().map(|_| i))
            .collect();
        let resident = sets.iter().flatten().map(|s| s.len()).sum();
        (ids, resident, stage, self.embedding.tile().len())
    }

    #[cfg(all(feature = "rocm", feature = "iq3"))]
    pub(super) fn stage_verify_sensors(&mut self, layer: usize, slot: usize, routes: usize, stride: i32, width: usize) -> Result<()> {
        let WeightStorage::Iq3 { backend, .. } = &mut self.weights else { unreachable!() };
        let native = backend.native().unwrap();
        self.implants.stage_verify_sensors(&self.stream, &self.act, native.activations(), layer, slot, routes as u32, stride, width as u32)
    }

    #[cfg(all(feature = "rocm", feature = "iq3"))]
    pub(super) fn finish_verify_trial(&mut self, width: usize) -> Result<()> {
        let receipt = &mut self.whole_decode.verify.as_mut().unwrap().receipt;
        self.implants.finish_verify_trial(&self.stream, receipt, width as u32)
    }

    #[cfg(all(feature = "rocm", feature = "iq3"))]
    pub(super) fn publish_verify_trial(&mut self, keep: usize) -> Result<()> {
        self.implants.publish_verify_trial(&self.stream, keep as u32)
    }

    #[cfg(all(feature = "rocm", feature = "iq3"))]
    pub(super) fn scale_verify_heads(&mut self, layer: usize, slot: usize, base: u32, stride: u32, rows: u32) -> Result<()> {
        self.implants.scale_verify_heads(&self.stream, &mut self.act, layer, slot, base, stride, rows)
    }

    #[cfg(all(feature = "rocm", feature = "iq3"))]
    pub(super) fn speculation_cs(&mut self) -> &mut Buffer<f32> {
        &mut self.cs
    }

    // Journal (prefix) and partial-commit kernels for the dense W4 verifier.
    #[cfg(all(feature = "rocm", feature = "iq3"))]
    pub(super) fn load_speculation(&mut self, encoding: Encoding) -> Result<()> {
        let (swa, full) = if encoding.is_kv8() {
            (
                include_bytes!(concat!(env!("OUT_DIR"), "/kv8_sliding_attention.module")).as_slice(),
                include_bytes!(concat!(env!("OUT_DIR"), "/kv8_full_attention.module")).as_slice(),
            )
        } else {
            (
                include_bytes!(concat!(env!("OUT_DIR"), "/sliding_attention.module")).as_slice(),
                include_bytes!(concat!(env!("OUT_DIR"), "/full_attention.module")).as_slice(),
            )
        };
        for (bytes, names) in [
            (swa, &[KernelId::SwaKvPreparePrefix][..]),
            (full, &[KernelId::FullKvPreparePrefix][..]),
            (include_bytes!(concat!(env!("OUT_DIR"), "/attn_output.module")).as_slice(), &[KernelId::AttnPostChunkPrefix, KernelId::CommitConvPrefix, KernelId::Copy2dU16][..]),
            (include_bytes!(concat!(env!("OUT_DIR"), "/matvec.module")).as_slice(), &[KernelId::MoePostChunkPrefix, KernelId::VerifyQ5Head, KernelId::VerifyQ5HeadWide][..]),
        ] {
            let module = crate::driver::load_module(&self.ctx, bytes)?;
            for &name in names {
                self.functions.bind(name, module.load_function(name.name())?);
            }
        }
        Ok(())
    }

    #[cfg(all(feature = "rocm", feature = "iq3"))]
    /// `embed_table`: upload the token table `VerifyEmbed` reads (shard 0, or the single
    /// device); the head shard of a split never embeds and keeps a one-byte stub.
    pub(super) fn load_verify_graph(&mut self, model: &RuntimeModel, width: usize, encoding: Encoding, embed_table: bool) -> Result<()> {
        assert_eq!(model.tok_embd.ty, inkspren_core::gguf::T_Q4_K);
        assert_eq!(width, super::schedule::verify_graph::WIDTH);
        if self.whole_decode.verify.is_some() {
            return Ok(());
        }
        let (full, swa) = if encoding.is_kv8() {
            (
                include_bytes!(concat!(env!("OUT_DIR"), "/kv8_full_attention.module")).as_slice(),
                include_bytes!(concat!(env!("OUT_DIR"), "/kv8_sliding_attention.module")).as_slice(),
            )
        } else {
            (
                include_bytes!(concat!(env!("OUT_DIR"), "/full_attention.module")).as_slice(),
                include_bytes!(concat!(env!("OUT_DIR"), "/sliding_attention.module")).as_slice(),
            )
        };
        for (bytes, names) in [
            (include_bytes!(concat!(env!("OUT_DIR"), "/state.module")).as_slice(), &[KernelId::VerifyEmbed, KernelId::VerifyPack, KernelId::VerifyCollect][..]),
            (full, &[KernelId::VerifyFullKvPrepare, KernelId::VerifyFullAttn][..]),
            (swa, &[KernelId::VerifySwaKvPrepare, KernelId::VerifySwaAttn, KernelId::VerifySwaKvCommit][..]),
            (include_bytes!(concat!(env!("OUT_DIR"), "/attn_combine.module")).as_slice(), &[KernelId::VerifyAttnCombine][..]),
        ] {
            let module = crate::driver::load_module(&self.ctx, bytes)?;
            for &name in names {
                self.functions.bind(name, module.load_function(name.name())?);
            }
        }
        let embed = &model.tok_embd;
        let table = model.weights[crate::model::EMBED_SET].packed_span(&model.g, embed.off as usize,
            embed.rows as usize * embed.row_bytes as usize);
        self.whole_decode.verify = Some(whole_decode::VerifyBuffers {
            graphs: std::array::from_fn(|_| None),
            paged_graphs: std::array::from_fn(|_| None),
            split_graphs: std::array::from_fn(|_| None),
            table: if embed_table {
                Arc::new(self.stream.clone_htod(table)?)
            } else {
                Arc::new(self.stream.clone_htod(&[0u8][..])?)
            },
            proposals: self.stream.alloc_zeros(width)?, metadata: self.stream.alloc_zeros(8 * width)?,
            receipt: self.stream.alloc_zeros(super::schedule::verify_graph::RECEIPT_WORDS)?,
            builds: 0, replays: 0,
        });
        self.stream.synchronize()?;
        Ok(())
    }

    // Pointer into the resident IQ3 output head at `w`; the drafter owns the
    // lifetime by keeping the weights resident.
    #[cfg(all(feature = "rocm", feature = "iq3"))]
    pub(super) fn resident_draft_head(&self, w: super::model::QW) -> Result<*const u8> {
        let head = match &self.weights {
            WeightStorage::Iq3 { sets, .. } => sets[super::model::OUTPUT_SET].as_ref(),
            WeightStorage::Q4(cache) => cache.resident[super::model::OUTPUT_SET].as_ref(),
        }
        .ok_or(crate::DraftError::HeadNotResident)?;
        let start = w.off as usize;
        assert!(start + w.rows as usize * w.row_bytes as usize <= head.len());
        let (ptr, _guard) = head.device_ptr(&self.stream);
        Ok(unsafe { (ptr as *const u8).add(start) })
    }

    pub(super) fn load_wht(&mut self) -> Result<()> {
        if !self.functions.get(KernelId::WhtAppendChunk).is_some() {
            let bytes = include_bytes!(concat!(env!("OUT_DIR"), "/wht_attention.module"));
            let module = crate::driver::load_module(&self.ctx, bytes)?;
            for id in [
                KernelId::WhtQuery,
                KernelId::WhtComputeDcMean,
                KernelId::WhtComputeDcMeanArena,
                KernelId::WhtImportPage,
                KernelId::WhtImportSummary,
                KernelId::WhtRecentSave,
                KernelId::WhtRecentFinish,
                KernelId::WhtAppendChunk,
                KernelId::WhtPrepareAppendChunk,
                KernelId::PagedKvCsUpdate,
                KernelId::WhtFoldPages,
                KernelId::WhtFoldPagesKv4,
                KernelId::WhtFoldPagesKv4Wmma,
                KernelId::WhtFoldPagesKv4DecodeWmma,
                KernelId::WhtFoldPagesKv4IndependentWmma,
                KernelId::WhtMergeDecode,
                KernelId::WhtFoldPagesKv4Independent,
                KernelId::WhtFetchUnion,
                KernelId::WhtFetchUnionIndependent,
                KernelId::WhtMergePages,
                KernelId::WhtSealChunk,
                KernelId::WhtSelect,
                KernelId::WhtSelectIndependent,
                KernelId::WhtKExactScore,
                KernelId::WhtKExactScoreIndependent,
                KernelId::WhtKExactTopk,
                KernelId::IndexerProjK,
                KernelId::IndexerProjQ,
                KernelId::IndexerScore,
                KernelId::IndexerScoreIndependent,
                KernelId::IndexerTopk,
                KernelId::IndexerTopkUnion,
                KernelId::TapPackHk,
                KernelId::WhtCrossPass,
                KernelId::WhtOrMask,
            ] {
                self.functions.bind(id, module.load_function(id.name())?);
            }
        }
        Ok(())
    }

    pub(crate) fn compute_wht_dc_mean(
        &self,
        target: &mut Buffer<f32>,
        [k, stride]: [usize; 2],
        n_toks: usize,
        kv8: bool,
    ) -> Result<()> {
        use super::model::NKV;
        let n_toks = u32::try_from(n_toks)?;
        let kv8 = u32::from(kv8);
        let mut kern = self.stream.launch_builder(self.functions.require(KernelId::WhtComputeDcMean));
        kern.arg(self.full.buffer()).arg(&mut *target).arg(&k).arg(&stride).arg(&n_toks).arg(&kv8);
        let config = LaunchConfig {
            grid_dim: (NKV as u32, 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe { kern.launch(config)? };
        Ok(())
    }

    pub(crate) fn import_wht_page(
        &self,
        target: &mut Buffer<u16>,
        summary: &mut Buffer<u32>,
        slot: usize,
        [k, v, stride]: [usize; 3],
        page: usize,
        kv8: bool,
        dc_mean_addr: u64,
        style: u32,
    ) -> Result<()> {
        use super::model::NKV;
        let visit = slot as u32;
        let kv8 = u32::from(kv8);
        let mut pack = self.stream.launch_builder(self.functions.require(KernelId::WhtImportPage));
        pack.arg(self.full.buffer()).arg(&mut *target).arg(&visit)
            .arg(&k).arg(&v).arg(&stride).arg(&kv8).arg(&dc_mean_addr);
        let config = |grid_dim| LaunchConfig {
            grid_dim, block_dim: (128, 1, 1), shared_mem_bytes: 0,
        };
        unsafe { pack.launch(config((128, NKV as u32, 1)))? };
        let logical = u32::try_from(page)?;
        let mut seal = self.stream.launch_builder(self.functions.require(KernelId::WhtImportSummary));
        seal.arg(&*target).arg(summary).arg(&logical).arg(&style);
        unsafe { seal.launch(config((NKV as u32, 1, 1)))? };
        Ok(())
    }

    pub(super) fn load_paged(&mut self, encoding: Encoding, v8: bool) -> Result<()> {
        if self.functions.get(KernelId::PagedKvPrepare).is_some() {
            return Ok(());
        }
        assert!(!(encoding.is_kv8() && v8));
        let bytes: &[u8] = if encoding.is_kv8() {
            include_bytes!(concat!(env!("OUT_DIR"), "/kv8_paged_attention.module"))
        } else {
            include_bytes!(concat!(env!("OUT_DIR"), "/paged_attention.module"))
        };
        let module = crate::driver::load_module(&self.ctx, bytes)?;
        for id in [
            KernelId::PagedKvPrepare,
            KernelId::PagedAttnHistory,
            KernelId::PagedAttnCurrent,
            KernelId::PagedAttnFinish,
            KernelId::PagedKvPack,
            KernelId::PagedPublish,
            KernelId::PagedAttnPages,
            KernelId::PagedAttnMerge,
        ] {
            self.functions.bind(id, module.load_function(id.name())?);
        }
        #[cfg(all(feature = "rocm", feature = "iq3"))]
        self.functions.bind(KernelId::PagedKvPreparePrefix,
            module.load_function(KernelId::PagedKvPreparePrefix.name())?);
        let id = KernelId::PagedKvCommitRecent;
        self.functions.bind(id, module.load_function(id.name())?);
        let bytes: &[u8] = if encoding.is_kv8() {
            include_bytes!(concat!(env!("OUT_DIR"), "/kv8_paged_tensor.module"))
        } else {
            include_bytes!(concat!(env!("OUT_DIR"), "/paged_tensor.module"))
        };
        let tensor = crate::driver::load_module(&self.ctx, bytes)?;
        for id in [KernelId::PagedTensorHistory, KernelId::PagedTensorCurrent] {
            self.functions
                .bind(id, tensor.load_function(id.name())?);
        }
        if v8 {
            for id in [
                KernelId::PagedAttnHistoryV8,
                KernelId::PagedAttnPagesV8,
                KernelId::PagedSealV8,
                KernelId::PagedPublishV8,
                KernelId::PagedTensorHistoryV8,
            ] {
                let owner = if id == KernelId::PagedTensorHistoryV8 {
                    &tensor
                } else {
                    &module
                };
                self.functions.bind(id, owner.load_function(id.name())?);
            }
        }
        Ok(())
    }

    pub(super) fn pack_v8_page(
        &self,
        src: &Buffer<u16>,
        dst: &mut Buffer<u16>,
        table: &mut Buffer<u64>,
        index: usize,
    ) -> Result<()> {
        use super::cache::pager::TILE_ROWS;
        use super::model::{HD, NKV};
        let mut pack = self
            .stream
            .launch_builder(self.functions.require(KernelId::PagedSealV8));
        let index = u32::try_from(index)?;
        assert!((index as usize) < table.len());
        pack.arg(src).arg(&mut *dst);
        unsafe {
            pack.launch(LaunchConfig {
                grid_dim: (TILE_ROWS as u32, NKV as u32, 1),
                block_dim: (HD as u32, 1, 1),
                shared_mem_bytes: 0,
            })?;
        }
        self.publish_page_encoding(dst, table, index as usize, true)
    }

    #[cfg(feature = "iq3")]
    pub(super) fn publish_page(
        &self,
        page: &Buffer<u16>,
        table: &mut Buffer<u64>,
        index: usize,
    ) -> Result<()> {
        self.publish_page_encoding(page, table, index, false)
    }

    pub(super) fn publish_page_encoding(
        &self,
        page: &Buffer<u16>,
        table: &mut Buffer<u64>,
        index: usize,
        packed: bool,
    ) -> Result<()> {
        let index = u32::try_from(index)?;
        assert!((index as usize) < table.len());
        let name = if packed {
            KernelId::PagedPublishV8
        } else {
            KernelId::PagedPublish
        };
        let mut call = self.stream.launch_builder(self.functions.require(name));
        call.arg(page).arg(table).arg(&index);
        // The pager retains the page through every table reader.
        unsafe {
            call.launch(LaunchConfig {
                grid_dim: (1, 1, 1),
                block_dim: (1, 1, 1),
                shared_mem_bytes: 0,
            })?;
        }
        Ok(())
    }

    pub(super) fn paged_window(
        &mut self,
        args: &super::paged_attention::MultiArgs,
        count: usize,
        act_range: std::ops::Range<usize>,
        table: &Buffer<u64>,
        scratch: &mut Buffer<f32>,
        v8: bool,
    ) -> Result<()> {
        use super::model::NKV;
        use super::paged_attention::{FOLD_GROUPS, SPLITS, STATE_WORDS, WINDOW_PAGES};
        debug_assert!((1..=WINDOW_PAGES).contains(&count) && scratch.len() >= count * STATE_WORDS);
        let args = ArgPack::new(std::slice::from_ref(args));
        let mut act = self.act.slice_mut(act_range);
        let config = |grid_dim| LaunchConfig {
            grid_dim,
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        let reader = if v8 {
            KernelId::PagedAttnPagesV8
        } else {
            KernelId::PagedAttnPages
        };
        let mut read = self.stream.launch_builder(self.functions.require(reader));
        read.arg(&self.pb)
            .arg(&mut act)
            .arg(self.full.buffer())
            .arg(&self.cs)
            .arg(table)
            .arg(&mut *scratch)
            .arg(&args);
        // The pager publishes all selected pointers on this stream before the read.
        unsafe {
            read.launch(config((count as u32, SPLITS as u32, NKV as u32)))?;
        }
        let mut merge = self
            .stream
            .launch_builder(self.functions.require(KernelId::PagedAttnMerge));
        merge.arg(&mut act).arg(&*scratch).arg(&args);
        unsafe {
            merge.launch(config((FOLD_GROUPS as u32, 1, 1)))?;
        }
        #[cfg(all(test, feature = "serve"))]
        for id in [reader, KernelId::PagedAttnMerge] {
            *self.paged_calls.entry(id.name().into()).or_default() += 1;
        }
        Ok(())
    }

    pub(super) fn decode_graphs(&mut self) -> Option<&mut [Option<DecodeGraph>; N_SLOT]> {
        self.decode_graphs.as_deref_mut()
    }

    fn has_decode_graphs(&self) -> bool {
        #[cfg(all(feature = "rocm", feature = "iq3"))]
        if self.wide.as_ref().and_then(|wide| wide.graph.as_ref()).is_some_and(|graph| graph.has_variants()) {
            return true;
        }
        #[cfg(all(feature = "rocm", feature = "iq3"))]
        if self.whole_decode.has_graphs() {
            return true;
        }
        self.decode_graphs
            .as_ref()
            .is_some_and(|graphs| graphs.iter().any(Option::is_some))
    }

    // Called after the stream fence, before captured KV or token storage is replaced.
    /// Retires every captured graph of this device (whole-step, split segments, verify,
    /// per-slot, prefill): call whenever a buffer such graphs address moves.
    pub(super) fn invalidate_decode_graphs(&mut self) {
        #[cfg(all(feature = "rocm", feature = "iq3"))]
        if let Some(cache) = self.prefill_graph_mut() {
            cache.invalidate();
        }
        #[cfg(all(feature = "rocm", feature = "iq3"))]
        self.whole_decode.drop_graphs();
        if let Some(graphs) = &mut self.decode_graphs {
            for graph in graphs.iter_mut() {
                *graph = None;
            }
        }
    }

    fn stable_weight_set(&self, weight: usize) -> bool {
        match &self.weights {
            WeightStorage::Q4(cache) => cache.resident[weight].is_some(),
            #[cfg(feature = "iq3")]
            WeightStorage::Iq3 { spill, .. } => !spill.as_ref().is_some_and(|s| s.cold(weight)),
        }
    }

    pub(super) fn can_record_decode(&self, weight: usize) -> bool {
        #[cfg(feature = "serve")]
        if !self.serve_graphs_enabled {
            return false;
        }
        self.wide.is_none()
            && self.decode_graphs.is_some()
            && self.stable_weight_set(weight)
            && !self.implants.has_persona()
    }

    // The six operands are only used on this native stream or via the bridge's
    // explicit event trio. The graph stores their addresses, not slice guards.
    pub(super) fn decode_bindings(&self, weight: usize, sliding: bool) -> DecodeBindings {
        assert!(self.can_record_decode(weight));
        let stream = &self.stream;
        let kv = if sliding {
            self.swa.buffer()
        } else {
            self.full.buffer()
        };
        DecodeBindings {
            weight,
            sliding,
            ptrs: [
                self.weights.get(weight).device_ptr(stream).0 as usize,
                self.pb.device_ptr(stream).0 as usize,
                self.act.device_ptr(stream).0 as usize,
                kv.device_ptr(stream).0 as usize,
                self.cs.device_ptr(stream).0 as usize,
                self.toks.device_ptr(stream).0 as usize,
            ],
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn add_decode_node(
        &self,
        graph: &mut GraphBuilder,
        bindings: &DecodeBindings,
        name: KernelId,
        args: &ArgPack,
        config: LaunchConfig,
        weight: usize,
        sliding: bool,
        act_start: usize,
    ) -> Result<()> {
        assert_eq!(
            (weight, sliding, act_start),
            (bindings.weight, bindings.sliding, 0)
        );
        graph.add(self.functions.require(name), config, &bindings.ptrs, args)
    }

    #[cfg(any(feature = "rocm", feature = "cuda"))]
    pub(super) fn load_multistream_attention(&mut self) -> Result<()> {
        let module = crate::driver::load_module(
            &self.ctx,
            include_bytes!(concat!(env!("OUT_DIR"), "/attention.module")),
        )?;
        self.functions
            .bind(KernelId::MsAttn, module.load_function(KernelId::MsAttn.name())?);
        self.functions.bind(
            KernelId::MsAttnBatch,
            module.load_function(KernelId::MsAttnBatch.name())?,
        );
        self.functions.bind(
            KernelId::MsKvPrepareChunk,
            module.load_function(KernelId::MsKvPrepareChunk.name())?,
        );
        self.functions.bind(
            KernelId::MsAttnChunk,
            module.load_function(KernelId::MsAttnChunk.name())?,
        );
        Ok(())
    }

    pub fn dispatch(
        &mut self,
        name: KernelId,
        args: &ArgPack,
        config: LaunchConfig,
        weight: usize,
        sliding: bool,
        act_range: std::ops::Range<usize>,
    ) -> Result<()> {
        self.dispatch_kv(name, args, config, weight, sliding, act_range, None)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn dispatch_kv(
        &mut self,
        name: KernelId,
        args: &ArgPack,
        config: LaunchConfig,
        weight: usize,
        sliding: bool,
        act_range: std::ops::Range<usize>,
        override_kv: Option<&mut Buffer<u16>>,
    ) -> Result<()> {
        #[cfg(all(feature = "rocm", feature = "iq3"))]
        let indirect = if let Some(graph) = self.prefill_graph_mut().filter(|g| g.active()) {
            debug_assert!(override_kv.is_none());
            let params = super::prefill_graph::indirect(name).then_some(args);
            let command = super::prefill_graph::kernel(name, config, weight, sliding, act_range.clone(), args);
            let (replay, index) = graph.command(command, params)?;
            if replay { return Ok(()); }
            index
        } else {
            None
        };
        #[cfg(all(feature = "rocm", feature = "iq3"))]
        let graph;
        let (embedding, act) = match &mut self.wide {
            Some(wide) => {
                #[cfg(all(feature = "rocm", feature = "iq3"))]
                { graph = wide.graph.as_ref(); }
                (&wide.embedding, wide.act.buffer_mut())
            }
            None => {
                #[cfg(all(feature = "rocm", feature = "iq3"))]
                { graph = None; }
                (&self.embedding, &mut self.act)
            }
        };
        let weights = if weight == EMBED_SET {
            embedding.tile()
        } else {
            self.weights.get(weight)
        };
        let kv = if let Some(kv) = override_kv {
            kv
        } else if sliding {
            self.swa.buffer_mut()
        } else {
            self.full.buffer_mut()
        };
        let mut act = act.slice_mut(act_range);
        #[cfg(all(feature = "rocm", feature = "iq3"))]
        if let Some(index) = indirect {
            let graph = graph.unwrap();
            let params = graph.slab.slice(index..index + 1);
            let mut call = self.stream.launch_builder(graph.function(name));
            call.arg(weights).arg(&self.pb).arg(&mut act).arg(kv)
                .arg(&mut self.cs).arg(&mut self.toks).arg(&params);
            // Same typed ABI as dispatch below, with a stable device parameter pointer.
            unsafe { call.launch(config)? };
            return Ok(());
        }
        let mut call = self.stream.launch_builder(self.functions.require(name));
        call.arg(weights)
            .arg(&self.pb)
            .arg(&mut act)
            .arg(kv)
            .arg(&mut self.cs)
            .arg(&mut self.toks)
            .arg(args);
        // Only the model's schedule calls this, with validated dimensions and the matching POD ABI.
        unsafe { call.launch(config)? };
        #[cfg(all(test, feature = "serve"))]
        if name.paged() {
            let key = format!(
                "{}:{}x{}x{}",
                name.name(),
                config.grid_dim.0, config.grid_dim.1, config.grid_dim.2
            );
            *self.paged_calls.entry(key.into()).or_default() += 1;
        }
        Ok(())
    }
}

impl Drop for Device {
    fn drop(&mut self) {
        if self.wide.is_some() || self.hot_pair_bytes() != 0 {
            fence_for_drop(&self.stream);
        }
        if self.has_decode_graphs() {
            if let Err(err) = self.stream.synchronize() {
                eprintln!("native decode graph drain: {err}");
            }
        }
    }
}

// Allocation shape is checked here; session ownership and token identity belong to PrivateChat.
pub(super) const PREFIX_BUDGET: usize = 512 << 20;

pub(super) fn within_prefix_budget(prefix_tokens: usize, state_bytes: usize) -> bool {
    prefix_tokens
        .checked_mul(size_of::<u32>())
        .and_then(|key_bytes| key_bytes.checked_add(state_bytes))
        .is_some_and(|bytes| bytes <= PREFIX_BUDGET)
}

#[derive(Clone, Copy)]
pub(super) struct PrefixShape {
    layout: PrefixLayout,
    pub(super) pos: usize,
    pub(super) dense_rows: usize,
    cs: usize,
}

impl PrefixShape {
    #[cfg(feature = "serve")]
    pub(super) fn encoding(&self) -> Encoding {
        self.layout.encoding
    }
}

pub(super) struct PrefixState {
    shape: PrefixShape,
    swa: Vec<u16>,
    full: Vec<u16>,
    cs: Vec<f32>,
    toks: Vec<i32>,
}

impl PrefixState {
    #[cfg(all(test, all(feature = "rocm", feature = "iq3")))]
    pub(super) fn exact_words(&self, other: &Self) -> bool {
        self.shape.pos == other.shape.pos && self.shape.dense_rows == other.shape.dense_rows
            && self.shape.layout.encoding == other.shape.layout.encoding && self.shape.cs == other.shape.cs
            && self.swa == other.swa && self.full == other.full
            && self.toks == other.toks && self.cs.len() == other.cs.len()
            && self.cs.iter().zip(&other.cs).all(|(a, b)| a.to_bits() == b.to_bits())
    }

    pub(super) fn pos(&self) -> usize {
        self.shape.pos
    }

    pub(super) fn bytes(&self) -> usize {
        state_buffer_bytes(
            self.swa.len(),
            self.full.len(),
            self.cs.len(),
            self.toks.len(),
        )
    }
}

impl Device {
    #[cfg(feature = "cartridge")]
    pub(super) fn cartridge_conv(&self) -> Result<Vec<f32>> {
        Ok(self.stream.clone_dtoh(&self.cs)?)
    }

    #[cfg(feature = "cartridge")]
    pub(super) fn cartridge_set_conv(&mut self, words: &[f32]) -> Result<()> {
        if words.len() != self.cs.len() {
            return Err(crate::CartridgeGpuError::InvalidKvGeometry.into());
        }
        self.stream.memcpy_htod(words, &mut self.cs)?;
        Ok(())
    }

    pub(super) fn prefix_state_bytes(&self, cache: &Geometry, pos: usize) -> usize {
        self.prefix_state_bytes_at(cache, self.prefix_shape(cache, pos))
    }

    pub(super) fn prefix_state_bytes_at(&self, cache: &Geometry, shape: PrefixShape) -> usize {
        let [swa, full] = cache.prefix_planes(shape.pos, shape.dense_rows);
        state_buffer_bytes(swa.words(), full.words(), shape.cs, shape.pos)
    }

    pub(super) fn prefix_state_fits(&self, cache: &Geometry, state: &PrefixState) -> bool {
        self.prefix_shape_fits(cache, &state.shape)
    }

    pub(super) fn prefix_shape(&self, cache: &Geometry, pos: usize) -> PrefixShape {
        self.prefix_shape_at(cache, pos, pos)
    }

    pub(super) fn prefix_shape_at(
        &self,
        cache: &Geometry,
        pos: usize,
        dense_rows: usize,
    ) -> PrefixShape {
        PrefixShape {
            layout: cache.prefix_layout(),
            pos,
            dense_rows,
            cs: self.cs.len(),
        }
    }

    pub(super) fn prefix_shape_fits(&self, cache: &Geometry, shape: &PrefixShape) -> bool {
        let [swa, full] = cache.capacities_now();
        shape.layout == cache.prefix_layout()
            && shape.dense_rows <= shape.pos
            && shape.pos.min(super::model::EXT) <= swa
            && shape.dense_rows <= full
            && self.cs.len() == shape.cs
            && self.toks.len() >= shape.pos
    }

    #[cfg(test)]
    pub(super) fn capture_prefix_state(&self, cache: &Geometry, pos: usize) -> Result<PrefixState> {
        assert!(cache.has_prefix_room(pos));
        self.capture_prefix_at(cache, self.prefix_shape(cache, pos))
    }

    pub(super) fn capture_prefix_at(
        &self,
        cache: &Geometry,
        shape: PrefixShape,
    ) -> Result<PrefixState> {
        assert!(self.prefix_shape_fits(cache, &shape));
        let [swa, full] = cache.prefix_planes(shape.pos, shape.dense_rows);
        let state = PrefixState {
            shape,
            swa: capture_kv(&self.stream, self.swa.buffer(), swa)?,
            full: capture_kv(&self.stream, self.full.buffer(), full)?,
            cs: self.stream.clone_dtoh(&self.cs)?,
            toks: self.stream.clone_dtoh(&self.toks.slice(..shape.pos))?,
        };
        self.stream.synchronize()?;
        Ok(state)
    }

}

#[cfg(feature = "serve")]
impl PrefixState {
    /// Folds shard 1's half of a pipeline split into this shard 0 image: every KV plane
    /// stores `HEAD_ROWS` rows per visit in bank order and the conv state `NCH * 3` floats
    /// per visit, so the image equals a single device's.
    #[cfg(feature = "serve")]
    pub(super) fn merge_replica(&mut self, replica: &PrefixState, cache: &Geometry) {

        let vector = cache.encoding().vector_words();
        let rows = [self.shape.pos.min(super::model::EXT), self.shape.dense_rows];
        let head_rows = 2 * super::model::NKV;
        for (bank, index, slot) in cache.replica_rows() {
            let width = rows[bank] * vector;
            let start = index * head_rows * width;
            let range = start..start + head_rows * width;
            match bank {
                0 => self.swa[range.clone()].copy_from_slice(&replica.swa[range]),
                _ => self.full[range.clone()].copy_from_slice(&replica.full[range]),
            }
            let conv = slot * super::model::NCH * 3;
            let conv = conv..conv + super::model::NCH * 3;
            self.cs[conv.clone()].copy_from_slice(&replica.cs[conv]);
        }
    }
}

impl Device {

    pub(super) fn restore_prefix_state(
        &mut self,
        cache: &Geometry,
        state: &PrefixState,
    ) -> Result<()> {
        if !self.prefix_state_fits(cache, state) {
            return Err(crate::CacheError::SnapshotGeometryMismatch.into());
        }
        let [swa, full] = cache.prefix_planes(state.shape.pos, state.shape.dense_rows);
        let stream = &self.stream;
        restore_kv(stream, self.swa.buffer_mut(), swa, &state.swa)?;
        restore_kv(stream, self.full.buffer_mut(), full, &state.full)?;
        self.stream.memcpy_htod(&state.cs, &mut self.cs)?;
        self.stream
            .memcpy_htod(&state.toks, &mut self.toks.slice_mut(..state.shape.pos))?;
        self.stream.synchronize()?;
        Ok(())
    }
}

#[cfg(feature = "serve")]
mod parked_prefix;
#[cfg(all(feature = "serve", all(feature = "rocm", feature = "iq3")))]
mod shared_history;

// The K and V heads are strided by allocated capacity. Copy only live rows,
// in physical order, so a snapshot can survive an elastic allocation growth.
fn capture_kv(stream: &Arc<Stream>, src: &Buffer<u16>, plane: PrefixPlane) -> Result<Vec<u16>> {
    if plane.width == 0 {
        return Ok(Vec::new());
    }
    if plane.width == plane.pitch {
        return Ok(stream.clone_dtoh(src)?);
    }
    let mut host = vec![0; plane.words()];
    for (range, dst) in plane.ranges().zip(host.chunks_exact_mut(plane.width)) {
        stream.memcpy_dtoh(&src.slice(range), dst)?;
    }
    Ok(host)
}

fn restore_kv(
    stream: &Arc<Stream>,
    dst: &mut Buffer<u16>,
    plane: PrefixPlane,
    host: &[u16],
) -> Result<()> {
    if plane.width == 0 {
        return Ok(());
    }
    if plane.width == plane.pitch {
        stream.memcpy_htod(host, dst)?;
    } else {
        for (range, src) in plane.ranges().zip(host.chunks_exact(plane.width)) {
            stream.memcpy_htod(src, &mut dst.slice_mut(range))?;
        }
    }
    Ok(())
}

// The one size calculation shared by a snapshot and the live device.
fn state_buffer_bytes(swa: usize, full: usize, cs: usize, toks: usize) -> usize {
    swa * size_of::<u16>()
        + full * size_of::<u16>()
        + cs * size_of::<f32>()
        + toks * size_of::<i32>()
}

fn free_vram(ctx: &Context, sysfs: &std::path::Path) -> Result<usize> {
    let (hip, pci) = crate::driver::device_free(ctx, sysfs)?;
    Ok(hip.min(pci))
}

#[cfg(all(test, feature = "iq3"))]
mod expert_mode_tests {
    use super::Iq3Mode;

    #[test]
    #[ignore = "requires a real backend, INK_TEST_MODEL and INK_TEST_IMSA"]
    fn imsa_attach_and_clear_share_real_adapter_state() -> std::result::Result<(), Box<dyn std::error::Error>> {
        use crate::{Engine, Guidance, Profile, SessionKind, reload};
        let path = std::env::var("INK_TEST_MODEL")?;
        let adapter = std::env::var("INK_TEST_IMSA")?;
        let mut engine = Engine::load_encoded(&path, 256, 0, SessionKind::Command,
            Guidance::Hidden, Profile::Fast, reload::Placement::Untracked,
            crate::cache::Encoding::Fp16)?;
        let raw = inkspren_core::multistream::imsa::Adapter::parse(std::fs::read(adapter)?)?;
        engine.device.attach_imsa_raw(&engine.model, "fixture".into(), raw)?;
        assert!(engine.device.has_imsa());
        assert!(engine.device.imsa_adapter().is_some());
        engine.device.set_patch_plan(&engine.model, inkspren_core::implant::PatchPlan::default())?;
        assert!(!engine.device.has_imsa());
        assert!(engine.device.imsa_adapter().is_none());
        Ok(())
    }

    #[cfg(all(feature = "serve", all(feature = "rocm", feature = "iq3")))]
    #[test]
    #[ignore = "requires gfx1201, INK_TEST_IQ3_MODEL and INK_TEST_IQ3_WEIGHT_BUDGET_BYTES"]
    fn staged_iq3_records_only_resident_expert_banks() -> std::result::Result<(), Box<dyn std::error::Error>> {
        use super::{reload, Encoding, WeightStorage, N_PHYS};
        use crate::{Engine, Guidance, Profile, SessionKind};
        use inkspren_core::traversal::physical_layer;

        let path = std::env::var("INK_TEST_IQ3_MODEL")?;
        let mut engine = Engine::load_encoded(
            &path,
            4096,
            0,
            SessionKind::Command,
            Guidance::Hidden,
            Profile::Fast,
            reload::Placement::Untracked,
            Encoding::Fp16,
        )?;
        let WeightStorage::Iq3 {
            spill: Some(spill), ..
        } = &engine.device.weights
        else {
            panic!("test budget did not stage any IQ3 experts");
        };
        let cold = std::array::from_fn::<_, N_PHYS, _>(|layer| spill.cold(layer));
        assert!(cold.contains(&true) && cold.contains(&false));

        engine.set_tokens(0, &[13])?;
        engine.step(0, 13, true, false)?;
        let initial = engine.device.capture_prefix_state(&engine.cache, 1)?;
        let mut plain: Vec<(u32, Vec<u32>)> = Vec::new();
        let mut terminals = Vec::new();
        for capture in [false, true] {
            engine.reset()?;
            engine.device.serve_graphs_enabled(capture);
            engine
                .device
                .restore_prefix_state(&engine.cache, &initial)?;
            for (index, token) in [220, 33, 198].into_iter().enumerate() {
                let pos = index + 1;
                engine.set_tokens(pos, &[token])?;
                engine.step_inner(pos, token, true, true, true)?;
                let next = engine.next_token(pos + 1)?;
                let head = engine.logits()?;
                assert!(head.iter().all(|v| v.is_finite()));
                if capture {
                    let (want, words) = &plain[index];
                    assert_eq!(next, *want, "selection at position {pos}");
                    assert!(
                        head.iter().map(|v| v.to_bits()).eq(words.iter().copied()),
                        "head at position {pos}"
                    );
                } else {
                    plain.push((next, head.into_iter().map(f32::to_bits).collect::<Vec<_>>()));
                }
                for (slot, graph) in engine.device.decode_graphs().unwrap().iter().enumerate() {
                    assert_eq!(
                        graph.is_some(),
                        capture && !cold[physical_layer(slot)],
                        "graph slot {slot}"
                    );
                }
            }
            terminals.push(engine.device.capture_prefix_state(&engine.cache, 4)?);
        }
        let [a, b] = terminals.as_slice() else {
            unreachable!()
        };
        assert!(a.swa == b.swa, "SWA cache");
        assert!(a.full == b.full, "Full cache");
        assert!(
            a.cs.iter()
                .map(|v| v.to_bits())
                .eq(b.cs.iter().map(|v| v.to_bits())),
            "convolution state"
        );
        assert_eq!(a.toks, b.toks, "token tape");
        Ok(())
    }

    #[test]
    fn selects_the_available_expert_backends() {
        use std::ffi::OsStr;
        assert_eq!(Iq3Mode::parse(None).unwrap(), Iq3Mode::Native);
        assert!(Iq3Mode::parse(Some(OsStr::new("invalid"))).is_err());
        for mode in ["ggml", "hybrid"] {
            let selection = Iq3Mode::parse(Some(OsStr::new(mode)));
            #[cfg(feature = "cuda")]
            assert!(selection.unwrap_err().to_string().contains("ROCm-only"));
            #[cfg(all(feature = "rocm", feature = "iq3"))]
            assert!(selection.is_ok());
        }
    }

    #[cfg(all(feature = "rocm", feature = "iq3"))]
    #[test]
    fn hybrid_never_uses_native_for_prompt_rows() {
        for rows in [1, 2, 16, 256] {
            assert!(!Iq3Mode::Hybrid.uses_native(false, rows));
            assert_eq!(Iq3Mode::Hybrid.uses_native(true, rows), rows == 1);
            assert!(!Iq3Mode::Ggml.uses_native(true, rows));
            assert!(Iq3Mode::Native.uses_native(false, rows));
        }
    }
}

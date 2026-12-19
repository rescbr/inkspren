pub mod cache;
#[cfg(feature = "cartridge")]
pub mod cartridge;
pub mod chat;
mod device;
#[cfg(all(feature = "rocm", feature = "iq3"))]
mod draft;
mod driver;
pub mod error;
#[cfg(feature = "iq3")]
mod experts;
pub mod implant;
mod indexer;
mod indexer_tap;
mod l5_tap;
mod loop_diag;
mod model;
mod salsa_oracle;
#[cfg(any(feature = "rocm", feature = "cuda"))]
mod multistream;
mod schedule;
#[cfg(feature = "serve")]
mod serve;

pub use error::{
    CacheError, CartridgeGpuError, DraftError, Error, GpuError, GpuErrorKind, ImplantGpuError,
    ModelError, MultistreamGpuError, Result, ScheduleError, ServeGpuError,
};
pub use inkspren_core::{GpuProfile as Profile, Kv4Selection, Scheduling};

#[cfg(all(feature = "serve", feature = "rocm", feature = "iq3"))]
pub use chat::fork as local_fork;
pub use implant::policy_head;

fn wht_sparse_top(sparse: &inkspren_core::runtime::SparseOptions) -> usize {
    const MAX_TOP: usize = 128;
    let clamped = sparse.wht_top.clamp(1, MAX_TOP);
    if clamped != 24 {
        eprintln!("[inkspren] WHT sparse top={clamped} pages ({} tokens)", clamped * 128);
    }
    clamped
}

#[cfg(all(feature = "rocm", feature = "iq3"))]
pub mod bench_api {
    use super::*;
    use std::time::{Duration, Instant};

    /// Owns one loaded ROCm `Engine` + `Tokenizer` for multi-sample Criterion benchmarks
    /// without reloading weights between iterations. Always drop one `BenchSession` before
    /// opening another on a 16 GiB GPU.
    pub struct BenchSession {
        engine: Engine,
        tk: Tokenizer,
    }

    impl BenchSession {
        pub fn open(options: &Opts) -> Result<Self> {
            let (engine, tk) = load_command_engine("run", options)?;
            Ok(Self { engine, tk })
        }

        pub fn close(self) -> Result<()> {
            reload::retire(self.engine)
        }

        pub fn encode_turn(&self, opts: &Opts, prompt: &str) -> Vec<u32> {
            let framed = inkspren_core::first_turn(opts, prompt);
            self.tk.encode(&framed, true)
        }

        pub fn prefill_timed(&mut self, tokens: &[u32]) -> inkspren_core::Result<Duration> {
            let mut session = fresh_session(&mut self.engine, self.tk.eos);
            session.reset()?;
            session.prepare(tokens.len())?;
            session.engine.sync_all().map_err(GpuError::from)?;
            let started = Instant::now();
            let _ = session.prefill(tokens, true)?;
            session.engine.sync_all().map_err(GpuError::from)?;
            Ok(started.elapsed())
        }

        pub fn decode_timed(
            &mut self,
            prompt: &[u32],
            max_tokens: usize,
            temp: f32,
            seed: u64,
        ) -> inkspren_core::Result<(usize, Duration)> {
            let softcap = self.engine.model.softcap;
            let mut session = fresh_session(&mut self.engine, self.tk.eos);
            session.reset()?;
            session.prepare(prompt.len() + max_tokens + 16)?;
            let first = session.prefill(prompt, temp <= 0.0)?;
            session.engine.sync_all().map_err(GpuError::from)?;
            let mut sampler = Sampler::new(temp, 64, 0.95, softcap, seed);
            let started = Instant::now();
            let mut count = 0usize;
            session.generate(first, max_tokens, &mut sampler, |_| {
                count += 1;
                true
            })?;
            session.engine.sync_all().map_err(GpuError::from)?;
            Ok((count, started.elapsed()))
        }
    }
}

/// `INK_ROCM_DEVICES=a,b` on ROCm: the pipeline split over two devices, shard order first.
/// `None` everywhere else: one device runs the whole model.
pub fn split_devices() -> Result<Option<[usize; 2]>> {
    driver::split_devices()
}

pub fn available_vram_bytes() -> Option<u64> {
    driver::available_vram_bytes()
}

/// VRAM `--model auto` may plan with: the one device's free bytes, or for the pipeline split
/// twice the smaller shard's free bytes (each shard holds half the weights plus its replica).
pub fn auto_model_vram_bytes() -> Option<u64> {
    let split: Option<[usize; 2]> = driver::split_devices().ok()?;
    match split {
        None => driver::available_vram_bytes(),
        Some([a, b]) => match (driver::free_vram_of(a), driver::free_vram_of(b)) {
            (Some(x), Some(y)) => Some(x.min(y) * 2),
            _ => None,
        },
    }
}

#[cfg(feature = "rocm")]
pub fn run_multistream(args: inkspren_core::MultistreamRun, options: &Opts) -> Result<()> {
    multistream::runner::run(args, options)
}

// Private sibling aliases so internal submodules keep short paths.
use cache::paged_attention;
#[cfg(feature = "serve")]
use cache::paged_prefix;
use chat::{local as local_chat, private as private_chat, reload, slots as local_slots};
#[cfg(feature = "serve")]
use chat::prompt_prefix;
#[cfg(all(feature = "rocm", feature = "iq3"))]
use draft::{self as draft_runtime, native as native_draft};
#[cfg(all(feature = "rocm", feature = "iq3"))]
use experts::bridge as iq3_bridge;
#[cfg(feature = "iq3")]
use experts::{self as native_experts, dispatch as iq3_dispatch, routed_mmvq, spill as expert_spill};
use model::{abi, arena, embedding, kernel};
use model::kernel::KernelId;
#[cfg(all(feature = "rocm", feature = "iq3"))]
use schedule::prefill_graph;
use schedule::{decode_graph, prefill};
#[cfg(feature = "serve")]
use serve::concurrent_state;

use self::arena::Arena;
use self::cache::{Geometry, Layout};
use self::device::Device;
use self::model::{RuntimeModel, E, NCH, N_SLOT};
use self::prefill::PrefillPolicy;
use self::schedule::Step;
const MAX_SPLIT: usize = 256;

/// FNV-1a hash of a logits row (f32 bits), the unit `INK_TRACE_LOGITS` prints.
pub(crate) fn logits_hash(words: &[f32]) -> u64 {
    words.iter().fold(0xcbf29ce484222325u64, |hash, word| {
        (hash ^ word.to_bits() as u64).wrapping_mul(0x100000001b3)
    })
}

/// Decode attention splits on CUDA: enough for about three CTAs per SM over the KV heads.
#[cfg(feature = "cuda")]
fn decode_splits() -> usize {
    driver::multiprocessor_count().map_or(8, |sms| (3 * sms).div_ceil(model::NKV).max(8))
}
use inkspren_core::runtime::{self as cli_runtime, InferenceSession, Stats};
use inkspren_core::guidance::Guidance;
use inkspren_core::sampler::Sampler;
use inkspren_core::{softcap, Opts, Tokenizer};
use std::fs::{self, File};
use std::io::{BufReader, Read};
use std::time::Instant;

const BASE_PREFILL_WIDTH: usize = 16;

// Keep positional device arithmetic, including short lookahead, inside signed 32-bit range.
const MAX_POSITION_ROWS: usize = i32::MAX as usize - 4096;

fn validate_context_cap(cap: Option<usize>) -> Result<Option<usize>> {
    if cap.is_some_and(|n| !(64..=MAX_POSITION_ROWS).contains(&n)) {
        return Err(ScheduleError::ContextCapOutOfRange {
            backend: driver::BACKEND_NAME,
            min: 64,
            max: MAX_POSITION_ROWS,
        }
        .into());
    }
    Ok(cap)
}

fn position_limit(cap: Option<usize>) -> usize {
    cap.unwrap_or(MAX_POSITION_ROWS)
}

#[cfg(test)]
#[test]
fn context_policy_does_not_use_advertised_training_context() {
    let unconfigured = validate_context_cap(None).unwrap();
    let cap = validate_context_cap(Some(65)).unwrap();
    let long_span = validate_context_cap(Some(1_099_999)).unwrap();
    assert_eq!(cap, Some(65));
    assert_eq!(long_span, Some(1_099_999));
    for tokens in [1_048_575, 1_048_576, 1_048_577, 1_099_999] {
        assert!(tokens <= position_limit(unconfigured));
    }
    assert!(position_limit(long_span) < 1_100_000);
    assert!(validate_context_cap(Some(63)).is_err());
    assert!(validate_context_cap(Some(usize::MAX)).is_err());
}

#[derive(Clone, Copy)]
enum SessionKind {
    Command,
    PrivateChat,
    Messages,
}

impl SessionKind {
    fn plan(self, context_cap: Option<usize>, profile: Profile) -> (Layout, PrefillPolicy) {
        let layout = Layout::select(context_cap, matches!(self, Self::PrivateChat));
        let reference_wide = matches!((self, layout), (Self::Command, Layout::Exact64k));
        (layout, prefill::resolve_profile(profile, reference_wide))
    }
}

struct Engine {
    #[cfg(all(feature = "rocm", feature = "iq3"))]
    draft: Option<draft_runtime::DraftRuntime>,
    #[cfg(all(feature = "rocm", feature = "iq3"))]
    deferred_draft: Option<draft_runtime::DeferredDraft>,
    #[cfg(all(all(feature = "rocm", feature = "iq3"), feature = "serve"))]
    draft_source: Option<draft_runtime::DraftSource>,
    model: RuntimeModel,
    device: Device,
    #[cfg(all(feature = "rocm", feature = "iq3"))]
    split: Option<schedule::Split>,
    arena: Arena,
    cache: Geometry,
    pager: Option<cache::pager::Pager>,
    pager_policy: PagerPolicy,
    context_cap: Option<usize>,
    prefill_width: usize,
    prefill: PrefillPolicy,
}

#[derive(Clone, Copy, Default)]
struct PagerPolicy {
    contiguous_cap: Option<usize>,
    page_device_cap: Option<usize>,
    contiguous_only: bool,
    v8_on_spill: bool,
    kv4: Option<Kv4Selection>,
    #[cfg(feature = "rocm")]
    auto_sparse: bool,
    #[cfg(all(test, feature = "rocm"))]
    migration_ram_cap: Option<u64>,
    #[cfg(all(test, feature = "rocm"))]
    migration_file_cap: Option<u64>,
}

/// Prompt rows whose first-layer residual comes from a vision projector instead of the
/// token-embedding table. `values` holds `E` f32 per row, row-major, and `start` is the
/// absolute prompt index of the first row.
pub(crate) struct ImageRows {
    pub start: usize,
    values: std::sync::Arc<Vec<f32>>,
    uploaded: std::cell::OnceCell<(usize, driver::Buffer<f32>)>,
}

impl ImageRows {
    fn new(start: usize, values: std::sync::Arc<Vec<f32>>) -> Self {
        Self { start, values, uploaded: std::cell::OnceCell::new() }
    }

    fn bytes(&self) -> usize {
        size_of_val(self.values.as_slice())
    }

    fn rows(&self) -> usize {
        self.values.len() / E
    }

    /// Whether any row of this entry falls in `start..stop`.
    fn covers(&self, start: usize, stop: usize) -> bool {
        self.start < stop && start < self.start + self.rows()
    }

    fn row(&self, pos: usize) -> Option<usize> {
        let row = pos.checked_sub(self.start)?;
        (row < self.rows()).then_some(row)
    }

    #[cfg(test)]
    fn at(&self, pos: usize) -> Option<&[f32]> {
        let at = self.row(pos)? * E;
        Some(&self.values[at..at + E])
    }
}

#[cfg(test)]
mod media_rows {
    use super::{ImageRows, E};

    fn rows(start: usize, count: usize) -> ImageRows {
        let values = (0..count * E).map(|value| value as f32).collect();
        ImageRows::new(start, std::sync::Arc::new(values))
    }

    #[test]
    fn addresses_rows_by_absolute_prompt_index() {
        let image = rows(5, 3);
        assert_eq!(image.at(5).map(|row| row[0]), Some(0.0));
        assert_eq!(image.at(6).map(|row| row[E - 1]), Some((2 * E - 1) as f32));
        assert_eq!(image.at(7).map(|row| row[1]), Some((2 * E + 1) as f32));
        assert!(image.at(4).is_none());
        assert!(image.at(8).is_none());
    }

    #[test]
    fn spans_only_the_prompt_rows_it_holds() {
        let image = rows(5, 3);
        assert!(image.covers(0, 8));
        assert!(image.covers(7, 9));
        assert!(!image.covers(0, 5));
        assert!(!image.covers(8, 12));
    }
}

impl Engine {
    #[cfg(test)]
    fn load(
        path: &str,
        max_ctx: usize,
        ordinal: usize,
        kind: SessionKind,
        guidance: Guidance,
    ) -> Result<Self> {
        Self::load_with_prefill(
            path,
            max_ctx,
            ordinal,
            kind,
            guidance,
            Profile::Reference,
            reload::Placement::Untracked,
        )
    }

    #[cfg(test)]
    fn load_with_prefill(
        path: &str,
        context_cap: impl Into<Option<usize>>,
        ordinal: usize,
        kind: SessionKind,
        guidance: Guidance,
        profile: Profile,
        placement: reload::Placement<'_>,
    ) -> Result<Self> {
        Self::load_encoded(
            path,
            context_cap,
            ordinal,
            kind,
            guidance,
            profile,
            placement,
            cache::Encoding::Fp16,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn load_encoded(
        path: &str,
        context_cap: impl Into<Option<usize>>,
        ordinal: usize,
        kind: SessionKind,
        guidance: Guidance,
        profile: Profile,
        placement: reload::Placement<'_>,
        encoding: cache::Encoding,
    ) -> Result<Self> {
        Self::load_encoded_with_sparse(
            path,
            context_cap,
            ordinal,
            kind,
            guidance,
            profile,
            placement,
            encoding,
            &inkspren_core::runtime::SparseOptions::default(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn load_encoded_with_sparse(
        path: &str,
        context_cap: impl Into<Option<usize>>,
        ordinal: usize,
        kind: SessionKind,
        guidance: Guidance,
        profile: Profile,
        placement: reload::Placement<'_>,
        encoding: cache::Encoding,
        sparse: &inkspren_core::runtime::SparseOptions,
    ) -> Result<Self> {
        let started = Instant::now();
        let context_cap = validate_context_cap(context_cap.into())?;
        let model = RuntimeModel::load_runtime(path)?;
        let (_, prefill) = kind.plan(context_cap, profile);
        let prefill_width = prefill.width();
        let arena = Arena::new(
            if prefill.is_fast() { 8 } else { MAX_SPLIT },
            model.output.rows as usize,
            prefill_width,
            guidance,
        );
        #[cfg(feature = "cuda")]
        let arena = if prefill.is_fast() {
            arena.with_decode_partials(decode_splits()).with_decode_q8()
        } else {
            arena
        };
        let cache = Geometry::new(&model, encoding);
        let kv_workspace_bytes = cache.allocation().iter().sum::<usize>() * size_of::<u16>()
            + Self::pager_workspace(prefill_width, encoding);
        #[cfg(not(all(feature = "rocm", feature = "iq3")))]
        let (device, split) = (
            Device::new_with_sparse(
                &model,
                ordinal,
                arena,
                N_SLOT * NCH * 3,
                cache.allocation(),
                cache.encoding(),
                kv_workspace_bytes,
                prefill,
                placement,
                sparse,
            )?,
            Option::<schedule::Split>::None,
        );
        #[cfg(all(feature = "rocm", feature = "iq3"))]
        let (device, split) = match driver::split_devices()? {
            None => (
                Device::new_with_sparse(
                    &model,
                    ordinal,
                    arena,
                    N_SLOT * NCH * 3,
                    cache.allocation(),
                    cache.encoding(),
                    kv_workspace_bytes,
                    prefill,
                    placement,
                    sparse,
                )?,
                None,
            ),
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
                // One row per vector group, the decode crossing; wider prefill chunks grow it.
                pair.warm_crossing(16 * 2304 * 4)?;
                eprintln!("[inkspren] pipeline split over GPU {} (shard 0) and GPU {} (shard 1), crossing at layer {}", ordinals[0], ordinals[1], inkspren_core::traversal::SPLIT_LAYER);
                let shard = |index, pair: &driver::ShardPair| {
                    Device::load_shard(
                        &model,
                        arena,
                        N_SLOT * NCH * 3,
                        cache.allocation(),
                        cache.encoding(),
                        kv_workspace_bytes,
                        prefill,
                        sparse,
                        index,
                        pair,
                    )
                };
                let first = shard(0, &pair)?;
                let second = shard(1, &pair)?;
                (
                    first,
                    Some(schedule::Split { device: second, pair, trace: None, cutoff: std::cell::RefCell::new(None) }),
                )
            }
        };
        device.stream.synchronize()?;
        if let Some(split) = split.as_ref() {
            split.pair.sync()?;
        }
        eprintln!(
            "[inkspren] {} load: {:.3} s",
            driver::BACKEND_NAME,
            started.elapsed().as_secs_f64()
        );
        Ok(Self {
            model,
            #[cfg(all(feature = "rocm", feature = "iq3"))]
            split,
            #[cfg(all(feature = "rocm", feature = "iq3"))]
            draft: None,
            #[cfg(all(feature = "rocm", feature = "iq3"))]
            deferred_draft: None,
            #[cfg(all(all(feature = "rocm", feature = "iq3"), feature = "serve"))]
            draft_source: None,
            device,
            arena,
            cache,
            pager: None,
            pager_policy: PagerPolicy::default(),
            context_cap,
            prefill_width,
            prefill,
        })
    }

    fn guidance(&self) -> Guidance {
        if self.arena.loopcd_reference.is_some() {
            Guidance::Hidden
        } else {
            Guidance::Off
        }
    }

    /// Shard 1 in split mode, else the single device: the output head and sampling live there.
    fn tail_ref(&self) -> &Device {
        match self.split.as_ref() {
            #[cfg(all(feature = "rocm", feature = "iq3"))]
            Some(split) => &split.device,
            _ => &self.device,
        }
    }

    /// Mutable twin of `tail_ref`.
    fn tail(&mut self) -> &mut Device {
        match self.split.as_mut() {
            #[cfg(all(feature = "rocm", feature = "iq3"))]
            Some(split) => &mut split.device,
            _ => &mut self.device,
        }
    }

    /// Runs `f` on shard 0 and then on shard 1, for state both replicas hold (KV, `cs`, `toks`).
    fn each_shard(&mut self, mut f: impl FnMut(&mut Device) -> Result<()>) -> Result<()> {
        f(&mut self.device)?;
        if let Some(split) = self.split.as_mut() {
            f(&mut split.device)?;
        }
        Ok(())
    }

    /// Device of pipeline shard `index` (0 is the primary); `None` for a shard that does not exist.
    fn shard_ref(&self, index: usize) -> Option<&Device> {
        match (index, self.split.as_ref()) {
            (0, _) => Some(&self.device),
            #[cfg(all(feature = "rocm", feature = "iq3"))]
            (1, Some(split)) => Some(&split.device),
            _ => None,
        }
    }

    /// Mutable twin of `shard_ref`.
    fn shard_mut(&mut self, index: usize) -> Option<&mut Device> {
        match (index, self.split.as_mut()) {
            (0, _) => Some(&mut self.device),
            #[cfg(all(feature = "rocm", feature = "iq3"))]
            (1, Some(split)) => Some(&mut split.device),
            _ => None,
        }
    }

    /// Drains every shard's stream (the one device without a split).
    pub(crate) fn sync_all(&mut self) -> Result<()> {
        self.each_shard(|device| device.stream.synchronize().map_err(Into::into))
    }

    /// A request's sequence state: the primary's buffers and, in a pipeline split, their
    /// shard 1 twin (`SequenceBuffers::replica`) with the same layout. Binds shard 1's
    /// stream for the twin's allocations.
    #[cfg(feature = "serve")]
    pub(crate) fn new_sequence(&self, kv: [usize; 2], tokens: usize) -> Result<device::SequenceBuffers> {
        let mut buffers = self.device.new_sequence(kv, tokens)?;
        if let Some(split) = self.split.as_ref() {
            let mut replica = split.device.new_sequence(kv, tokens)?;
            split.device.sequence_replica(&mut replica);
            buffers.replica = Some(Box::new(replica));
        }
        Ok(buffers)
    }

    /// Moves a live request's sequence state onto both shards (shard 0, then the replica on
    /// shard 1); calling it again with the same buffers moves the previous owner back.
    #[cfg(feature = "serve")]
    pub(crate) fn swap_sequence(&mut self, buffers: &mut device::SequenceBuffers) {
        self.device.swap_sequence(buffers);
        if let Some((split, replica)) = self.split.as_mut().zip(buffers.replica.as_deref_mut()) {
            split.device.swap_sequence(replica);
        }
    }

    /// Shard 1's dense KV planes of a split, retired like shard 0's idle ones (shard 0 was
    /// released first, so the geometry already reads `[0, 0]`); `0` when they are already gone.
    #[cfg(feature = "serve")]
    fn release_replica_dense(&mut self) -> Result<usize> {
        let Some(split) = self.split.as_mut() else {
            return Ok(0);
        };
        let before = split.device.swa.buffer().num_bytes() + split.device.full.buffer().num_bytes();
        if before <= 4 * size_of::<u16>() {
            return Ok(0);
        }
        if !self.cache.resize(&mut split.device, [0, 0])? {
            return Err(ScheduleError::UnsupportedOption {
                option: "INK_ROCM_DEVICES",
                requirement: "shard 1 could not release its idle KV replica",
            }
            .into());
        }
        Ok(before - split.device.swa.buffer().num_bytes() - split.device.full.buffer().num_bytes())
    }

    /// `INKSPREN_STAGGERED_DECODE=N` (N in 2..=8): how many decode steps a split serve
    /// interleaves on the two shard streams. Off unless set; token-identical to sequential
    /// decoding for greedy, drafter-off requests (`stagger-parity` recipe).
    #[cfg(feature = "serve")]
    pub(crate) fn staggered_decode(&self) -> usize {
        static ON: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        if self.split.is_none() {
            return 0;
        }
        (*ON.get_or_init(|| {
            std::env::var_os("INKSPREN_STAGGERED_DECODE")
                .and_then(|value| value.to_str().and_then(|text| text.parse::<usize>().ok()))
                .unwrap_or(0)
        }))
        .min(crate::device::whole_decode::STAGGER_MEMBERS)
    }

    /// `INKSPREN_TRACE_STAGGER`: one stderr line per staggered round with each shard's
    /// busy time (see `schedule::stagger_trace`).
    #[cfg(all(feature = "serve", all(feature = "rocm", feature = "iq3")))]
    pub(crate) fn trace_stagger(&self) -> bool {
        schedule::stagger_trace::on()
    }
    #[cfg(all(feature = "serve", not(all(feature = "rocm", feature = "iq3"))))]
    pub(crate) fn trace_stagger(&self) -> bool {
        false
    }

    /// Arms both shards for `members` decode steps in flight: one embedding tile row and
    /// pinned upload buffer per step, and as many crossing staging slots.
    #[cfg(feature = "serve")]
    pub(crate) fn arm_staggered_decode(&mut self, members: usize) -> Result<()> {
        let row_bytes = self.model.tok_embd.row_bytes as usize;
        self.each_shard(|device| device.set_scalar_ring(members, row_bytes))?;
        if let Some(pair) = self.split.as_mut().map(|split| &mut split.pair) {
            pair.set_stage_slots(members)?;
        }
        Ok(())
    }

    /// Whether the live request's next scalar token can join a staggered round: a split
    /// without a drafter whose whole-step graphs both shards may capture.
    #[cfg(feature = "serve")]
    pub(crate) fn stagger_eligible(&self, greedy: bool) -> bool {
        self.split.is_some()
            && self.draft.is_none()
            && self.pager.is_none()
            && self.device.loop_diag.is_none()
            && (greedy || self.device.implants.has_verify_transaction())
            && self.device.can_capture_whole_decode()
            && self.tail_ref().can_capture_whole_decode()
    }

    /// Enqueues blocks `0..blocks` of every member's captured forward, block by block on the
    /// two shard streams (member 0's block `i`, member 1's, ... then `i + 1`), skipping the
    /// blocks a member already has in flight (`Engine::stagger_start`). Host enqueues only;
    /// each graph stays in its member. `INKSPREN_DBG_MM=1` replays member-major instead,
    /// `INKSPREN_DBG_STEPSYNC` drains both shards before every block.
    #[cfg(feature = "serve")]
    pub(crate) fn stagger_replay(&mut self, members: &mut [StaggerMember], blocks: usize, round: u64) -> Result<()> {
        use schedule::stagger_trace as stamp;
        static MEMBER_MAJOR: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let mm = *MEMBER_MAJOR.get_or_init(|| std::env::var_os("INKSPREN_DBG_MM").is_some());
        if stamp::on() && stamp::detail() && round + 1 == stamp::first_traced_round() {
            if let Some(split) = self.split.as_ref() {
                let (first, second) = (self.device.stream.clone(), split.device.stream.clone());
                stamp::probe(&first, &second, round)?;
            }
        }
        let last = members.iter().filter_map(|member| member.graph.as_ref()).map(schedule::Step::stagger_count).max().unwrap_or(0);
        let blocks = blocks.min(last);
        self.device.stream.context().bind_to_thread()?;
        let arena = self.arena_geometry();
        let mut step = Step::new(&self.model, &mut self.device, self.split.as_mut(), &self.cache, arena, self.prefill);
        if mm {
            for (m, member) in members.iter_mut().enumerate() {
                for index in member.enqueued..blocks {
                    Self::stagger_block(&mut step, member, m, index)?;
                }
            }
        } else {
            for index in 0..blocks {
                for (m, member) in members.iter_mut().enumerate() {
                    if member.enqueued <= index {
                        Self::stagger_block(&mut step, member, m, index)?;
                    }
                }
            }
        }
        if stamp::on() && stamp::detail() {
            if let Some(split) = self.split.as_ref() {
                let (first, second) = (self.device.stream.clone(), split.device.stream.clone());
                stamp::end(&first, &second)?;
            }
        }
        Ok(())
    }

    /// Arena of the replay's steps.
    #[cfg(feature = "serve")]
    fn arena_geometry(&self) -> crate::model::arena::Arena {
        self.device.prefill_geometry(self.arena, self.prefill_width).0
    }

    /// One block of a member's step: the scatter of its boundary, the block, the gather of
    /// the next boundary behind it on the same stream, and after the last block the mirror
    /// of the member's implant signal values to shard 0. Exact for any interleaving: every
    /// crossing carries the member's live vectors, its LoopCD reference and implant signals.
    #[cfg(feature = "serve")]
    fn stagger_block(step: &mut Step, member: &mut StaggerMember, m: usize, index: usize) -> Result<()> {
        use schedule::stagger_trace as stamp;
        static STEP_SYNC: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let Some(graph) = member.graph.as_ref() else { return Ok(()) };
        if index >= graph.segments.len() {
            return Ok(());
        }
        if *STEP_SYNC.get_or_init(|| std::env::var_os("INKSPREN_DBG_STEPSYNC").is_some()) && m == 0 && index > 0 {
            step.stagger_sync_all()?;
        }
        let shard = graph.segments[index].shard();
        step.stagger_signals = member.signals;
        stamp::at(index, m);
        if index > 0 {
            if let Some((base, slot)) = member.staged.take() {
                step.stagger_scatter(graph, index, (base, slot))?;
            }
        }
        if stamp::detail() {
            step.stagger_mark("pre", shard)?;
        }
        Step::stagger_segment(graph, index)?;
        if stamp::detail() {
            step.stagger_mark("seg", shard)?;
        }
        // The next boundary's gather rides the same stream, behind this segment.
        if index + 1 < graph.segments.len() {
            member.staged = step.stagger_gather(graph, index + 1)?;
        }
        // The forward ended on shard 1: its implant signal values go to shard 0 before
        // that request's next prelude reads them.
        if index + 1 == graph.segments.len() {
            step.stagger_mirror()?;
            if member.token_at != 0 {
                let stream = step.shard_stream(1).expect("the forward ends on shard 1");
                schedule::stagger_readback::enqueue(&stream, m, member.token_at)?;
                schedule::stagger_trace::mark("tk", 1, &stream)?;
            }
        }
        member.enqueued = index + 1;
        step.stagger_signals = None;
        Ok(())
    }

    /// Enqueues the first two blocks of a freshly launched step while the previous round's
    /// output heads are still queued: shard 0 works under them, and shard 1 takes the block
    /// after them. The rest follows in block-major order (`stagger_replay` skips what is
    /// already queued), so no shard waits on one member while another's work sits behind it.
    #[cfg(feature = "serve")]
    pub(crate) fn stagger_start(&mut self, member: &mut StaggerMember, m: usize) -> Result<usize> {
        self.device.stream.context().bind_to_thread()?;
        let arena = self.arena_geometry();
        let mut step = Step::new(&self.model, &mut self.device, self.split.as_mut(), &self.cache, arena, self.prefill);
        let blocks = member.graph.as_ref().map_or(0, schedule::Step::stagger_count).min(2);
        for index in 0..blocks {
            Self::stagger_block(&mut step, member, m, index)?;
        }
        Ok(blocks)
    }

    /// Per-slot decode graph recording policy of both shards (the one device without a split).
    #[cfg(feature = "serve")]
    pub(crate) fn set_serve_graphs(&mut self, enabled: bool) -> Result<()> {
        self.each_shard(|device| {
            device.serve_graphs_enabled(enabled);
            Ok(())
        })
    }

    /// Sequence mode on both shards, then the engine-level dense KV planes of each are
    /// released (a request brings its own, on every shard).
    #[cfg(feature = "serve")]
    pub(crate) fn enter_sequence_mode(&mut self) -> Result<usize> {
        // A split decodes fastest from its stitched segment graphs: per-slot graphs launch
        // every crossing eagerly. They travel with the request's `whole_decode` like any
        // per-slot graph, so the split keeps them in sequence mode.
        let keep_whole = self.split.is_some() && self.device.whole_decode.enabled;
        self.each_shard(Device::enter_sequence_mode)?;
        if keep_whole {
            self.each_shard(|device| {
                device.whole_decode.enabled = true;
                Ok(())
            })?;
        }
        let mut freed = 0;
        if self.cache.capacities_now() != [0, 0] {
            if let Some(split) = self.split.as_mut() {
                freed += self.cache.release_dense(&mut split.device)?;
            }
            freed += self.cache.release_dense(&mut self.device)?;
        }
        Ok(freed)
    }

    /// Live KV growth limits for both shards: shard 0 refuses first, so shard 1's replica
    /// growth only fails on a real shortage.
    #[cfg(feature = "serve")]
    pub(crate) fn set_live_capacity(
        &mut self,
        device: Option<(usize, usize)>,
        packed: Option<(usize, usize)>,
    ) {
        if let Some((cap, others)) = device {
            self.device.set_live_device_capacity(Some(cap), others);
        } else {
            self.device.set_live_device_capacity(None, 0);
        }
        if let Some((cap, fixed)) = packed {
            self.device.set_live_packed_capacity(Some(cap), fixed);
        } else {
            self.device.set_live_packed_capacity(None, 0);
        }
        if let Some(split) = self.split.as_mut() {
            split.device.live_capacity_from(&self.device);
        }
    }

    /// Ends a planned wide prefill on both shards (shard 1 first, as `prefill_range` does).
    #[cfg(feature = "serve")]
    pub(crate) fn finish_wide_prefill(&mut self, keep_logits: bool) -> Result<()> {
        if self.split.is_some() {
            self.sync_all()?;
            if let Some(split) = self.split.as_mut() {
                split.device.finish_wide_prefill(self.arena, keep_logits)?;
            }
        }
        self.device.finish_wide_prefill(self.arena, keep_logits)
    }

    /// Grows the dense KV on shard 0 and replays the same growth on shard 1, so both replicas
    /// keep one layout. Dense-only: a context that would spill refuses the split.
    fn reserve_dense(&mut self, end: usize) -> Result<bool> {
        let before = self.cache.capacities_now();
        let covered = self.cache.reserve_dense(
            end,
            self.position_limit(),
            &mut self.device,
            self.pager_policy.contiguous_cap,
            Self::pager_workspace(self.prefill_width, self.cache.encoding()),
            false,
        )?;
        if let Some(split) = self.split.as_mut() {
            let now = self.cache.capacities_now();
            // Segment graphs span both shards: a growth of either replica retires them on both.
            if covered && now != before {
                split.device.invalidate_decode_graphs();
                self.device.invalidate_decode_graphs();
            }
            if covered && now != before && !self.cache.resize_replica(&mut split.device, before, now)? {
                return Err(ScheduleError::UnsupportedOption {
                    option: "INK_ROCM_DEVICES",
                    requirement: "shard 1 could not grow its KV replica",
                }
                .into());
            }
            if !covered {
                return Err(ScheduleError::UnsupportedOption {
                    option: "INK_ROCM_DEVICES",
                    requirement: "KV paging is not supported with the split yet; use a shorter --ctx",
                }
                .into());
            }
        }
        Ok(covered)
    }

    /// `INK_TRACE_LOGITS=1`: FNV-1a hash of the logits row (f32 bits) after the forward at `pos`.
    fn trace_logits(&mut self, pos: usize) {
        if std::env::var_os("INK_TRACE_LOGITS").is_none() {
            return;
        }
        let (arena, n_vocab) = (self.arena, self.model.n_vocab);
        let Ok(logits) = self.tail_ref().read_logits(arena, n_vocab) else {
            return;
        };
        eprintln!("[trace-logits] pos={pos} hash={:016x}", logits_hash(&logits));
    }

    fn pager_workspace(width: usize, encoding: cache::Encoding) -> usize {
        // One pack buffer and a bounded pair of host-spill device stages.
        cache::pager::Pager::device_workspace_bytes(width, encoding)
    }

    fn position_limit(&self) -> usize {
        position_limit(self.context_cap)
    }

    fn check_position(&self, n: usize) -> Result<()> {
        if n > self.position_limit() {
            return Err(match self.context_cap {
                Some(cap) => ScheduleError::ContextFull { cap },
                None => ScheduleError::PositionLimitExceeded {
                    backend: driver::BACKEND_NAME,
                    max: MAX_POSITION_ROWS,
                },
            }
            .into());
        }
        Ok(())
    }

    fn reserve(&mut self, n: usize) -> Result<()> {
        self.check_position(n)?;
        if self.pager_policy.kv4.is_some() {
            return self.cache.reserve_swa(n, &mut self.device);
        }
        if self.pager.is_none() {
            self.reserve_dense(n)?;
        }
        Ok(())
    }

    fn dense_covers(&self, end: usize) -> bool {
        let [swa, full] = self.cache.capacities_now();
        self.pager.is_none() && end <= full && end.min(self::model::EXT) <= swa
    }

    fn prepare_range(&mut self, start: usize, end: usize) -> Result<()> {
        self.check_position(end)?;
        if self.pager.is_none() && self.pager_policy.kv4.is_some() {
            assert_eq!(start, 0);
            self.pager = Some(self.start_pager(0)?);
        }
        if self.pager.is_some() {
            return self.cache.reserve_swa(end, &mut self.device);
        }
        #[allow(unused_mut)]
        let mut attempt_dense = true;
        #[cfg(all(test, feature = "rocm"))]
        if self.pager_policy.auto_sparse && self.pager_policy.contiguous_cap == Some(0) {
            attempt_dense = false;
        }
        if attempt_dense && self.reserve_dense(end)? {
            return Ok(());
        }
        if self.pager_policy.contiguous_only || self.split.is_some() {
            return Err(ScheduleError::ContiguousArmCannotGrow.into());
        }
        assert!(start <= self.cache.capacities_now()[1]);
        self.cache.reserve_swa(end, &mut self.device)?;
        #[cfg(feature = "rocm")]
        if self.pager_policy.auto_sparse && start >= cache::pager::wht::RECENT_ROWS {
            return self.migrate_sparse(start);
        }
        let mut pager = self.start_pager(start)?;
        if self.pager_policy.v8_on_spill {
            pager.enable_v8();
        }
        self.pager = Some(pager);
        Ok(())
    }

    #[cfg(feature = "rocm")]
    fn migrate_sparse(&mut self, pos: usize) -> Result<()> {
        use cache::pager::wht::{far_pages, Mode, Pool, Selection, PAGE_ROWS, RECENT_ROWS};
        let started = Instant::now();
        self.device.stream.synchronize()?;
        self.device.release_hot_pairs()?;
        let encoding = self.cache.encoding();
        self.device.load_paged(encoding, false)?;
        self.device.load_wht()?;
        let full = |slot| self.cache.is_full(slot);
        let visits = (0..N_SLOT).filter(|&slot| full(slot));
        let overhead = cache::pager::Pager::base_workspace_bytes(self.prefill_width, encoding);
        self.device.check_required_kv(0, overhead)?;
        self.device.check_live_packed_growth(0, 0, overhead)?;
        let mut pager = cache::pager::Pager::new(&self.device, 0, self.position_limit(),
            self.prefill_width, encoding, full, self.pager_policy.page_device_cap)?;
        let mut pool = Pool::new(
            Mode::Kv4,
            self.position_limit(),
            visits.clone().count(),
            self.pager_policy.page_device_cap,
            &self.device.sparse,
        )?;
        #[cfg(test)]
        pool.restrict_backing(self.pager_policy.migration_ram_cap, self.pager_policy.migration_file_cap);
        let wht_top = wht_sparse_top(&self.device.sparse);
        pool.set_selection(
            Selection::new(&self.device, Some(wht_top), self.position_limit(), &[])?,
            &self.device.sparse,
        );
        let overhead = pager.allocated_workspace().0;
        pool.enable_recent(&self.device, overhead + pool.allocation())?;
        for slot in visits {
            let shape = self.cache.slot(slot);
            pool.import_until(&self.device, overhead, slot,
                              [shape.0 as usize, shape.1 as usize, shape.2 as usize], pos, encoding, true)?;
        }
        let first = far_pages(pos) * PAGE_ROWS;
        let recent_bytes = (0..N_SLOT).filter(|&slot| full(slot)).count()
            * RECENT_ROWS * encoding.row_words() * size_of::<u16>();
        self.device.check_live_packed_growth(
            overhead + pool.allocation(), pool.serving_backing_bytes(), recent_bytes,
        )?;
        let recent = self.cache.recent_candidate(&self.device, first, pos, RECENT_ROWS,
                                                 overhead + pool.allocation())?;
        self.device.stream.synchronize()?;
        // No source owners are retired until every imported page and the tail are ready.
        let [ram, file] = pool.backing_bytes();
        let recent_label = if encoding.is_kv8() { "KV8" } else { "FP16" };
        eprintln!("[inkspren] Full KV migrated at row {pos}: sparse before {first}, {recent_label} recent from {first}, {ram} RAM + {file} file B, {:.3} s", started.elapsed().as_secs_f64());
        pager.wht = Some(pool);
        self.cache.install_recent(&mut self.device, recent, RECENT_ROWS);
        self.pager = Some(pager);
        Ok(())
    }

    fn start_pager(&mut self, start: usize) -> Result<cache::pager::Pager> {
        self.start_pager_with_kv4(start, self.pager_policy.kv4)
    }

    fn start_pager_with_kv4(
        &mut self,
        start: usize,
        kv4: Option<Kv4Selection>,
    ) -> Result<cache::pager::Pager> {
        let encoding = self.cache.encoding();
        self.device.release_hot_pairs()?;
        self.device
            .load_paged(encoding, self.pager_policy.v8_on_spill)?;
        let pager = cache::pager::Pager::new(
            &self.device,
            start,
            self.position_limit(),
            self.prefill_width,
            encoding,
            |slot| self.cache.is_full(slot),
            self.pager_policy.page_device_cap,
        )?;
        if let Some(selection) = kv4 {
            assert_eq!(start, 0);
            use cache::pager::wht::{Mode, Pool, Selection};
            self.device.load_wht()?;
            let mut pager = pager;
            let mut pool = Pool::new(
                Mode::Kv4,
                self.position_limit(),
                (0..N_SLOT).filter(|&slot| self.cache.is_full(slot)).count(),
                self.pager_policy.page_device_cap,
                &self.device.sparse,
            )?;
            if selection == Kv4Selection::Sparse {
                let wht_top = wht_sparse_top(&self.device.sparse);
                pool.set_selection(
                    Selection::new(
                        &self.device,
                        Some(wht_top),
                        self.position_limit(),
                        &[],
                    )?,
                    &self.device.sparse,
                );
            }
            pager.wht = Some(pool);
            return Ok(pager);
        }
        eprintln!(
            "[inkspren] {} paging from logical row {start}, immutable dense stride {}",
            if encoding.is_kv8() { "KV8" } else { "FP16" },
            self.cache.capacities_now()[1]
        );
        Ok(pager)
    }

    #[cfg(feature = "rocm")]
    fn start_auto_sparse_at_zero(&mut self, end: usize) -> Result<()> {
        self.cache.reserve_swa(end, &mut self.device)?;
        self.pager = Some(self.start_pager_with_kv4(0, Some(Kv4Selection::Sparse))?);
        eprintln!(
            "[inkspren] auto-sparse: prompt ({end} rows) exceeds dense KV8; starting WHT KV4 sparse pager at row 0"
        );
        Ok(())
    }

    fn reset_target(&mut self) -> Result<()> {
        // Retire every asynchronous page reader before dropping its allocation owner.
        if self.pager.is_some() {
            self.device.stream.synchronize()?;
            self.pager = None;
        }
        self.each_shard(|device| {
            device.reset_implants()?;
            device.reset()
        })
    }

    pub(crate) fn reset(&mut self) -> Result<()> {
        self.reset_target()?;
        #[cfg(all(feature = "rocm", feature = "iq3"))]
        self.reset_drafting()?;
        Ok(())
    }

    pub(crate) fn attach_patches(
        &mut self,
        cmd: &str,
        explicit: &[String],
        no_patch: bool,
        loop_break: u8,
        quiet: bool,
        // A policy circuit reads the tokenizer. Callers that already loaded one pass it;
        // `None` parses it only when such a circuit is actually active.
        tk: Option<&Tokenizer>,
    ) -> Result<()> {
        let effective_no_patch = no_patch || (loop_break == 0 && explicit.is_empty());
        let fp = inkspren_core::implant::ModelFingerprint::from_gguf(&self.model.g);
        let plan = inkspren_core::implant::PatchPlan::resolve_for_cli(cmd, explicit, effective_no_patch, &fp)
            .map_err(|detail| ImplantGpuError::PatchPlan {
                detail: detail.into(),
            })?;
        if !quiet {
            for (name, reason) in &plan.skipped {
                eprintln!("[implant] skipped {name:?} (incompatible): {reason}");
            }
            if !plan.is_empty() {
                eprintln!(
                    "[implant] active: {} (cache_key=0x{:016x})",
                    plan.summary(),
                    plan.cache_key()
                );
            }
        }
        // Attach compiled policy state-machine circuit if requested in the PatchPlan.
        let policy_path = plan.patches().find_map(|p| match p {
            inkspren_core::implant::PatchSpec::PolicyCircuit { path, .. } => Some(path.clone()),
            _ => None,
        });
        if let Some(path) = policy_path {
            let parsed;
            let tk = match tk {
                Some(tk) => tk,
                None => {
                    parsed = Tokenizer::load(&self.model.g);
                    &parsed
                }
            };
            let stream = self.tail().stream.clone();
            let head = policy_head::Head::attach_from_json(&stream, &self.model, tk, &path)?;
            self.tail().policy_head = Some(head);
        }
        // Per-layer implant buffers live on the shard that runs the layer; the plan and the
        // loop-break strength are the same on both.
        let replica = plan.clone();
        self.device.set_patch_plan(&self.model, plan)?;
        self.device.set_loop_break_strength(loop_break);
        if let Some(split) = self.split.as_mut() {
            split.device.set_patch_plan(&self.model, replica)?;
            split.device.set_loop_break_strength(loop_break);
        }
        if let Some(cfg) = self.device.implants.think_compress_coda().cloned() {
            if cfg.scale != 0.0 {
                let dir = inkspren_core::assets::load_think_effort_l17(cfg.dir.as_deref())
                    .map_err(crate::Error::from)?;
                let (think_id, end_msg_id, text_id) = match tk {
                    Some(t) => {
                        let special_id = |tok: &str| -> u32 {
                            match t.encode(tok, true).as_slice() {
                                &[id] if t.is_special(id) => id,
                                _ => 0,
                            }
                        };
                        (
                            special_id("<|content_thinking|>"),
                            special_id("<|end_message|>"),
                            special_id("<|content_text|>"),
                        )
                    }
                    None => (0, 0, 0),
                };
                self.tail()
                    .enable_l17_coda(cfg.scale, &dir, think_id, end_msg_id, text_id)?;
                if !quiet {
                    eprintln!(
                        "[inkspren] L17-Coda thinking compression: scale={:.2} (think={think_id} end_msg={end_msg_id} text={text_id})",
                        cfg.scale
                    );
                }
            }
        }
        Ok(())
    }

    #[cfg(feature = "serve")]
    fn release_idle_kv(&mut self) -> Result<()> {
        let started = Instant::now();
        self.sync_all()?;
        let before = self.device.cache_headroom(0)?;
        let pager_bytes = self
            .pager
            .take()
            .map_or(0, |pager| pager.allocated_device_bytes());
        let mut dense_bytes = self.cache.release_dense(&mut self.device)?;
        dense_bytes += self.release_replica_dense()?;
        // Dense resize can retire asynchronous allocations; measure only after
        // the stream has processed the frees. A pool may still reserve memory.
        self.device.stream.synchronize()?;
        let after = self.device.cache_headroom(0)?;
        eprintln!("[inkspren] Messages idle KV: retired_dense_bytes={dense_bytes} retired_pager_bytes={pager_bytes} hip_free_before={} hip_free_after={} pci_free_before={} pci_free_after={} elapsed_ms={:.3}",
            before.hip_free, after.hip_free, before.pci_free, after.pci_free,
            started.elapsed().as_secs_f64() * 1000.);
        Ok(())
    }

    fn set_tokens(&mut self, pos: usize, tokens: &[u32]) -> Result<()> {
        if let Some(&id) = tokens
            .iter()
            .find(|&&token| token as usize >= self.model.n_vocab)
        {
            return Err(ScheduleError::TokenOutOfVocab {
                id,
                vocab: self.model.n_vocab,
            }
            .into());
        }
        let end = pos
            .checked_add(tokens.len())
            .ok_or(ScheduleError::PositionOverflow)?;
        self.reserve_token_tape(end)?;
        // The sampled decode path feeds exactly one id at a time.
        let [token] = tokens else {
            let signed: Vec<_> = tokens.iter().map(|&token| token as i32).collect();
            self.each_shard(|device| {
                device
                    .stream
                    .memcpy_htod(&signed, &mut device.toks.slice_mut(pos..end))
                    .map_err(Into::into)
            })?;
            return Ok(());
        };
        self.each_shard(|device| {
            device
                .stream
                .memcpy_htod(&[*token as i32], &mut device.toks.slice_mut(pos..pos + 1))
                .map_err(Into::into)
        })
    }

    fn reserve_token_tape(&mut self, occupied: usize) -> Result<()> {
        self.check_position(occupied)?;
        let limit = self.position_limit() + 1;
        let before = self.device.toks.len();
        self.each_shard(|device| device.reserve_tokens(occupied + 1, limit))?;
        // Segment graphs on both shards bake the token tape: a growth of either retires them.
        if self.split.is_some() && self.device.toks.len() != before {
            self.each_shard(|device| {
                device.stream.synchronize()?;
                device.invalidate_decode_graphs();
                Ok(())
            })?;
        }
        Ok(())
    }

    #[allow(dead_code)]
    fn step(&mut self, pos: usize, token: u32, logits: bool, argmax: bool) -> Result<()> {
        self.step_inner(pos, token, logits, argmax, false)
    }

    fn step_inner(
        &mut self,
        pos: usize,
        token: u32,
        logits: bool,
        argmax: bool,
        generation: bool,
    ) -> Result<()> {
        self.step_with_taps(pos, token, logits, argmax, generation, false)
    }

    fn step_with_taps(
        &mut self,
        pos: usize,
        token: u32,
        logits: bool,
        argmax: bool,
        generation: bool,
        _tap: bool,
    ) -> Result<()> {
        let end = pos.checked_add(1).ok_or(ScheduleError::PositionOverflow)?;
        self.reserve_token_tape(end)?;
        self.prepare_range(pos, end)?;
        #[cfg(all(feature = "rocm", feature = "iq3"))]
        let tapped = _tap && self.device.draft_capacity().is_some();
        let arena = self
            .device
            .prefill_geometry(self.arena, self.prefill_width)
            .0;
        #[cfg(all(feature = "rocm", feature = "iq3"))]
        let _tap = _tap && self.device.draft_capacity().is_some();
        let mut step = Step::new(
            &self.model,
            &mut self.device,
            self.split.as_mut(),
            &self.cache,
            arena,
            self.prefill,
        );
        step.use_pager(self.pager.as_mut());
        #[cfg(all(feature = "rocm", feature = "iq3"))]
        if tapped {
            step.enable_draft_taps(1);
        }
        step.decode(pos, token, logits, argmax, generation)
    }

    /// Greedy choice after the forward at `pos`: one wait for the id and the expert receipt.
    fn next_token(&mut self, pos: usize) -> Result<u32> {
        let device::Selected::Token(token) = self.tail().select(device::SelectionInput::Token(pos))? else {
            unreachable!()
        };
        Ok(token)
    }

    /// Sampled choice: the valid logits row lands in the device's pinned area and is
    /// scanned there, so no owned copy is made per token.
    fn sample(&mut self, sampler: &mut Sampler) -> Result<u32> {
        self.sample_at(sampler, self.arena.logits)
    }

    fn sample_at(&mut self, sampler: &mut Sampler, offset: u32) -> Result<u32> {
        if sampler.temp > 0.0 {
            let input = device::SelectionInput::SampleCands {
                offset,
                count: self.model.n_vocab,
                softcap: sampler.softcap,
                temp: sampler.temp,
            };
            let device::Selected::SampleCands(cands) = self.tail().select(input)? else {
                unreachable!()
            };
            if let Some(tok) = sampler.sample_candidates(cands) {
                return Ok(tok);
            }
        }
        let input = device::SelectionInput::Logits { offset, count: self.model.n_vocab };
        let device::Selected::Logits(logits) = self.tail().select(input)? else {
            unreachable!()
        };
        Ok(sampler.sample(logits))
    }

    fn verify_draft_at(
        &mut self,
        sampler: &mut Sampler,
        offset: u32,
        draft_tok: u32,
        draft_dist: &[(u32, f32)],
    ) -> Result<std::result::Result<(), u32>> {
        if sampler.temp > 0.0 {
            let input = device::SelectionInput::SampleCands {
                offset,
                count: self.model.n_vocab,
                softcap: sampler.softcap,
                temp: sampler.temp,
            };
            let device::Selected::SampleCands(cands) = self.tail().select(input)? else {
                unreachable!()
            };
            if let Some(outcome) = sampler.verify_draft_candidates(cands, draft_tok, draft_dist) {
                return Ok(outcome);
            }
        }
        let input = device::SelectionInput::Logits { offset, count: self.model.n_vocab };
        let device::Selected::Logits(logits) = self.tail().select(input)? else {
            unreachable!()
        };
        Ok(sampler.verify_draft_logits(logits, draft_tok, draft_dist))
    }

    fn sample_excluding(&mut self, sampler: &mut Sampler, banned: u32) -> Result<u32> {
        let input = device::SelectionInput::Logits {
            offset: self.arena.logits,
            count: self.model.n_vocab,
        };
        let device::Selected::Logits(logits) = self.tail().select(input)? else {
            unreachable!()
        };
        Ok(sampler.sample_excluding(logits, banned))
    }

    /// Owned logits for tests and witnesses; the sampled hot path reads the pinned row.
    #[cfg(any(test, feature = "cartridge"))]
    fn logits(&self) -> Result<Vec<f32>> {
        let (arena, n_vocab) = (self.arena, self.model.n_vocab);
        self.tail_ref().read_logits(arena, n_vocab)
    }

    #[cfg(feature = "serve")]
    pub(crate) fn uses_wht_pager(&self) -> bool {
        self.pager_policy.kv4.is_some() || self.pager.as_ref().is_some_and(|p| p.wht.is_some())
    }

    fn try_wide_prefill(&mut self, end: usize, new_ids: usize, _text_only: bool) -> Result<bool> {
        let iq3 = self.model.uses_packed_iq();
        if !prefill::wide_prefill_eligible(self.prefill, new_ids)
            || (iq3 && !self.device.supports_wide_iq3())
        {
            return Ok(false);
        }
        #[cfg(feature = "rocm")]
        if self.pager_policy.auto_sparse
            && self.pager.is_none()
            && end == new_ids
            && !self.dense_covers(end)
        {
            self.start_auto_sparse_at_zero(end)?;
        }
        let wht_active =
            self.pager_policy.kv4.is_some() || self.pager.as_ref().is_some_and(|p| p.wht.is_some());
        let (pager_bytes, wht_plan) = if wht_active {
            let start = end - new_ids;
            let plan_end = (start + 32_768).min(end);
            let Some((bytes, reserve, half_cap)) = self.prepare_wht_prefill(start, plan_end)?
            else {
                return Ok(false);
            };
            (bytes, Some((reserve, half_cap)))
        } else if self.dense_covers(end) {
            (0, None)
        } else {
            return Ok(false);
        };
        let row_bytes = self.model.tok_embd.row_bytes as usize;
        let vocab_pad = self.model.output.rows as usize;
        let guidance = self.guidance();
        let wide_splits = if cfg!(feature = "rocm")
            && wht_active
            && !self
                .pager
                .as_ref()
                .is_some_and(|p| p.wht.as_ref().is_some_and(|w| w.recent.is_some()))
        {
            1
        } else {
            8
        };
        let arena = |width| Arena::new(wide_splits, vocab_pad, width, guidance);
        const COMPOSITOR_MARGIN: usize = 256 * 1024 * 1024;
        let headroom = |device: &Device| -> Result<cache::Headroom> {
            match wht_plan {
                Some((reserve, _)) => device.physical_headroom(reserve + COMPOSITOR_MARGIN),
                None => device.pager_headroom(pager_bytes, 0),
            }
        };
        let cap_spare = |avail: usize| -> usize {
            match wht_plan {
                Some((_, true)) => avail / 2,
                _ => avail,
            }
        };
        let mut live = headroom(&self.device)?;
        if let Some(split) = self.split.as_ref() {
            let other = headroom(&split.device)?;
            live = cache::Headroom {
                hip_free: live.hip_free.min(other.hip_free),
                pci_free: live.pci_free.min(other.pci_free),
                reserve_bytes: live.reserve_bytes,
            };
        }
        let wide_cap = self
            .device
            .sparse
            .max_wide_width
            .filter(|&w| w >= 256)
            .unwrap_or(prefill::MAX_WIDE);
        let new_ids = new_ids.min(wide_cap.min(prefill::MAX_WIDE));
        let q4_integer = self.device.q4_integer_prefill();
        #[cfg(all(feature = "rocm", feature = "iq3"))]
        let has_draft_taps = self.device.draft_capacity().is_some();
        #[cfg(not(all(feature = "rocm", feature = "iq3")))]
        let has_draft_taps = false;
        let widths = |spare| {
            prefill::transient_widths(new_ids, cap_spare(spare), |width| {
                Device::wide_prefill_bytes(
                    arena(width),
                    width,
                    row_bytes,
                    iq3,
                    q4_integer,
                    has_draft_taps,
                )
            })
        };
        let reclaim = self.device.hot_pair_bytes();
        if reclaim != 0
            && widths(live.available()).next()
                != widths(live.with_reclaim(reclaim).available()).next()
        {
            self.device.release_hot_pairs()?;
            live = headroom(&self.device)?;
        }
        for width in widths(live.available()) {
            let arena_here = arena(width);
            if self.device.try_wide_prefill(arena_here, width, row_bytes)? {
                if let Some(split) = self.split.as_mut() {
                    if !split.device.try_wide_prefill(arena_here, width, row_bytes)? {
                        self.device.finish_wide_prefill(self.arena, false)?;
                        return Ok(false);
                    }
                }
                #[cfg(all(feature = "rocm", feature = "iq3"))]
                if _text_only && self.pager.is_none() && self.split.is_none() {
                    if let Err(error) = self.device.start_prefill_graphs(new_ids, pager_bytes, self.cache.encoding()) {
                        driver::before_cleanup(&error);
                        self.device.finish_wide_prefill(self.arena, false)?;
                        return Err(error);
                    }
                }
                return Ok(true);
            }
            if self.device.hot_pair_bytes() != 0 {
                // An actual allocation failure can reveal pressure not captured in the estimate.
                self.device.release_hot_pairs()?;
                return self.try_wide_prefill(end, new_ids, _text_only);
            }
        }
        Ok(false)
    }

    /// Returns `(pager_bytes, extra_physical_reserve, cap_wide_to_half_free)` for WHT wide prefill.
    fn prepare_wht_prefill(&mut self, start: usize, end: usize) -> Result<Option<(usize, usize, bool)>> {
        self.prepare_range(start, end)?;
        self.reserve_token_tape(end)?;
        let next = (end + 1).min(self.position_limit());
        let pager = self.pager.as_mut().unwrap();
        let overhead = pager.allocated_workspace().0;
        let pool = pager.wht.as_mut().unwrap();
        let slots = (0..N_SLOT).filter(|&slot| self.cache.is_full(slot));
        if pool.recent.is_none()
            && pool.can_reserve_prefill(&self.device, overhead, slots.clone(), end, next)?
        {
            // Admit pages, tables, summaries and the anticipated decode workspace
            // before optional prefill scratch competes for the remaining VRAM.
            let mut all_reserved = true;
            for slot in slots.clone() {
                if !pool.reserve_prefill(&self.device, overhead, slot, end)? {
                    all_reserved = false;
                    break;
                }
            }
            if all_reserved {
                if next > end {
                    pool.reserve_decode_partial(&self.device, overhead, next)?;
                }
                self.device.stream.synchronize()?;
                return Ok(Some((pager.allocated_device_bytes(), 0, false)));
            }
        }
        // Spilling KV4 prefill: allow wide activation scratch as long as physical VRAM
        // retains room for KV metadata growth, cold staging/cache, and any remaining KV cap.
        let Some(kv_reserve) = pool.spilling_prefill_reserve_bytes(slots, end, next)? else {
            return Ok(None);
        };
        let pager_bytes = pager.allocated_device_bytes();
        let (extra_reserve, cap_half) = match self.device.remaining_device_budget(pager_bytes) {
            Some(rem) => (rem.max(kv_reserve), false),
            None => (kv_reserve, false),
        };
        Ok(Some((pager_bytes, extra_reserve, cap_half)))
    }

    #[cfg(feature = "serve")]
    pub(crate) fn wht_wide_under_pressure(&self, pos: usize) -> Result<bool> {
        if !self.device.has_wide_prefill() || !self.uses_wht_pager() {
            return Ok(false);
        }
        let Some(pool) = self.pager.as_ref().and_then(|p| p.wht.as_ref()) else {
            return Ok(false);
        };
        let next_end = (pos + 32_768).min(self.position_limit());
        let slots = (0..N_SLOT).filter(|&slot| self.cache.is_full(slot));
        let Some(reserve) = pool.spilling_prefill_reserve_bytes(slots, next_end, next_end + 1)?
        else {
            return Ok(false);
        };
        const COMPOSITOR_MARGIN: usize = 256 * 1024 * 1024;
        let live = self.device.physical_headroom(reserve + COMPOSITOR_MARGIN)?;
        Ok(live.available() == 0)
    }

    fn prefill_with_lease(
        &mut self,
        pos: usize,
        tokens: &[u32],
        emit_last: bool,
        cancelled: Option<&impl Fn() -> bool>,
    ) -> Result<bool> {
        if cancelled.is_some_and(|check| check()) {
            return Ok(false);
        }
        #[cfg(all(feature = "rocm", feature = "iq3"))]
        if self.deferred_draft.is_some() {
            let tail = draft_runtime::DFLASH2_WINDOW;
            if tokens.len() > tail {
                let split = tokens.len() - tail;
                if !self.prefill_with_lease_inner(pos, &tokens[..split], false, cancelled)? {
                    return Ok(false);
                }
                self.activate_deferred_draft(pos + split)?;
                return self.prefill_with_lease_inner(
                    pos + split,
                    &tokens[split..],
                    emit_last,
                    cancelled,
                );
            }
            self.activate_deferred_draft(pos)?;
        }
        self.prefill_with_lease_inner(pos, tokens, emit_last, cancelled)
    }

    fn prefill_with_lease_inner(
        &mut self,
        pos: usize,
        tokens: &[u32],
        emit_last: bool,
        cancelled: Option<&impl Fn() -> bool>,
    ) -> Result<bool> {
        const WHT_LEASE_SPAN: usize = 32_768;
        let wht_active =
            self.pager_policy.kv4.is_some() || self.pager.as_ref().is_some_and(|p| p.wht.is_some());
        if wht_active && tokens.len() > WHT_LEASE_SPAN {
            let mut offset = 0;
            while offset < tokens.len() {
                let end = (offset + WHT_LEASE_SPAN).min(tokens.len());
                let is_last = end == tokens.len();
                if !self.prefill_single_lease(
                    pos + offset,
                    &tokens[offset..end],
                    emit_last && is_last,
                    cancelled,
                )? {
                    return Ok(false);
                }
                offset = end;
            }
            return Ok(true);
        }
        self.prefill_single_lease(pos, tokens, emit_last, cancelled)
    }

    fn prefill_single_lease(
        &mut self,
        pos: usize,
        tokens: &[u32],
        emit_last: bool,
        cancelled: Option<&impl Fn() -> bool>,
    ) -> Result<bool> {
        if cancelled.is_some_and(|check| check()) {
            return Ok(false);
        }
        if !self.try_wide_prefill(pos + tokens.len(), tokens.len(), true)? {
            return self.prefill_range(pos, tokens, emit_last, cancelled, None);
        }
        let result = self.prefill_range(pos, tokens, emit_last, cancelled, None);
        if let Err(error) = &result {
            driver::before_cleanup(&error);
        }
        // Shard 1 may still be reading shard 0's arena through a crossing: drain both, then
        // retire the replica before the primary's scratch goes. The head runs on shard 1, so
        // in a split the emitted logits row is kept there, not on the primary.
        let (arena, keep) = (self.arena, emit_last && matches!(result, Ok(true)));
        let (replica, primary_keep) = match self.split.as_mut() {
            None => (Ok(()), keep),
            Some(split) => (
                split
                    .pair
                    .sync()
                    .and_then(|()| split.device.finish_wide_prefill(arena, keep)),
                false,
            ),
        };
        let cleanup = self
            .device
            .finish_wide_prefill(arena, primary_keep)
            .and(replica);
        let completed = result?;
        cleanup?;
        Ok(completed && !cancelled.is_some_and(|check| check()))
    }

    fn prefill_range(
        &mut self,
        pos: usize,
        tokens: &[u32],
        emit_last: bool,
        cancelled: Option<&impl Fn() -> bool>,
        readout: Option<LogitReadout<'_>>,
    ) -> Result<bool> {
        self.prefill_range_media(pos, tokens, emit_last, cancelled, readout, &[])
    }

    /// Prefill with the first-layer residual of the image rows a vision projector supplied;
    /// `prefill_range` is this call without any. Text rows embed exactly as before. A chunk
    /// holding an image row skips the single-token shortcut, so its residual lands after the
    /// embedding stage and before layer 0, in place of the placeholder id's lookup. Rows are
    /// absolute prompt indices, so a chunked caller can pass the whole prompt's set: whatever
    /// falls outside this call's span waits for the call that covers it. Wide-scratch
    /// admission stays with the caller, exactly as it does around `prefill_range`.
    fn prefill_range_media(
        &mut self,
        pos: usize,
        tokens: &[u32],
        emit_last: bool,
        cancelled: Option<&impl Fn() -> bool>,
        readout: Option<LogitReadout<'_>>,
        images: &[ImageRows],
    ) -> Result<bool> {
        if let Some(rows) = images.iter().find(|rows| !rows.values.len().is_multiple_of(E)) {
            return Err(ScheduleError::ImageRowsMisaligned {
                start: rows.start,
                len: rows.values.len(),
                embed_dim: E,
            }
            .into());
        }
        self.prefill_span(pos, tokens, emit_last, cancelled, readout, images)
    }

    fn prefill_span(
        &mut self,
        pos: usize,
        tokens: &[u32],
        emit_last: bool,
        cancelled: Option<&impl Fn() -> bool>,
        mut readout: Option<LogitReadout<'_>>,
        images: &[ImageRows],
    ) -> Result<bool> {
        let end = pos
            .checked_add(tokens.len())
            .ok_or(ScheduleError::PositionOverflow)?;
        #[cfg(all(feature = "rocm", feature = "iq3"))]
        self.tail().check_draft_frontier(pos)?;
        self.set_tokens(pos, tokens)?;
        let (arena, width) = self.device.prefill_geometry(self.arena, self.prefill_width);
        #[cfg(all(feature = "rocm", feature = "iq3"))]
        let tap_capacity = self.device.draft_capacity();
        #[cfg(all(feature = "rocm", feature = "iq3"))]
        let step_width = tap_capacity.map_or(width, |cap| width.min(cap));
        #[cfg(not(all(feature = "rocm", feature = "iq3")))]
        let step_width = width;
        let checkpoint = cancelled
            .filter(|_| width > self.prefill_width)
            .map(|check| check as &dyn Fn() -> bool);
        #[cfg(all(feature = "rocm", feature = "iq3"))]
        let mut cursor = pos;
        #[cfg(not(all(feature = "rocm", feature = "iq3")))]
        let cursor = pos;
        let mut indexer_tap = if pos == 0 {
            indexer_tap::IndexerTap::from_options(end, &self.device.sparse)
        } else {
            None
        };
        let mut l5_tap = if pos == 0 {
            l5_tap::L5Tap::from_env(end)
        } else {
            None
        };
        let l5_inject = l5_tap::L5Inject::from_env()?;
        let has_l5_hook = l5_tap.is_some() || l5_inject.is_some();
        #[cfg(all(feature = "rocm", feature = "iq3"))]
        if indexer_tap.is_none() && !has_l5_hook && self.device.indexer.is_none() {
            match self.try_prefill_wavefront(
                pos,
                tokens,
                arena,
                step_width,
                emit_last,
                readout.is_some(),
                images,
                checkpoint,
            ) {
                Err(error) if error.is_cancelled() => return Ok(false),
                Err(error) => return Err(error),
                Ok(Some(consumed)) => {
                    cursor += consumed;
                    if cursor == end {
                        return Ok(true);
                    }
                }
                Ok(None) => {}
            }
        }
        if let Some(split) = self.split.as_mut().filter(|_| schedule::trace_pipeline()) {
            split.trace = Some(schedule::PipeTrace::new());
        }
        #[cfg(all(feature = "rocm", feature = "iq3"))]
        if indexer_tap.is_none() && !has_l5_hook && images.is_empty() {
            match self.pipelined_prefill(
                &tokens[cursor - pos..],
                pos,
                emit_last,
                cancelled.map(|check| check as &dyn Fn() -> bool),
                &mut readout,
                arena,
            ) {
                Err(error) if error.is_cancelled() => return Ok(false),
                Err(error) => return Err(error),
                Ok(None) => {}
                Ok(Some(done)) => return Ok(done && !cancelled.is_some_and(|check| check())),
            }
        }
        for (index, start) in (cursor..end).step_by(step_width).enumerate() {
            if let Some(trace) = self.split.as_mut().and_then(|split| split.trace.as_mut()) {
                trace.set_segment(index, 0);
            }
            if cancelled.is_some_and(|check| check()) {
                return Ok(false);
            }
            let stop = (start + step_width).min(end);
            let emit = emit_last && stop == end;
            let ids = &tokens[start - pos..stop - pos];
            // A media row's residual replaces the embedding stage's write, so its chunk
            // runs the ordinary multi-row path where that write can be placed.
            let media = images.iter().any(|rows| rows.covers(start, stop));
            let single = if indexer_tap.is_some() || has_l5_hook {
                None
            } else {
                match ids {
                    [id] if !media => Some(*id),
                    _ => None,
                }
            };
            if let Some(id) = single {
                let readout = readout.as_mut().filter(|r| start >= r.first);
                #[cfg(all(feature = "rocm", feature = "iq3"))]
                self.step_with_taps(start, id, emit || readout.is_some(), emit, false, tap_capacity.is_some())?;
                #[cfg(not(all(feature = "rocm", feature = "iq3")))]
                self.step(start, id, emit || readout.is_some(), emit)?;
                if let Some(readout) = readout {
                    readout.read(self.tail_ref(), arena, start)?;
                }
            } else {
                self.prepare_range(start, stop)?;
                #[cfg(all(feature = "rocm", feature = "iq3"))]
                let tapped = self.device.draft_capacity().is_some();
                let mut step = Step::new(
                    &self.model,
                    &mut self.device,
                    self.split.as_mut(),
                    &self.cache,
                    arena,
                    self.prefill,
                );
                step.use_pager(self.pager.as_mut());
                step.use_indexer_tap(indexer_tap.as_mut());
                step.use_l5_tap(l5_tap.as_mut());
                step.use_l5_inject(l5_inject.as_ref());
                #[cfg(all(feature = "rocm", feature = "iq3"))]
                if tapped {
                    step.enable_draft_taps(ids.len());
                }
                match step.prefill_chunk(start, ids, emit, readout.as_mut(), checkpoint, images) {
                    Err(error) if error.is_cancelled() => return Ok(false),
                    result => result?,
                }
                if let Some(trace) = self.split.as_mut().and_then(|split| split.trace.as_mut()) {
                    trace.chunk_enqueued();
                }
            }
            // Narrow paths with no interior fences drain each intermediate chunk.
            // The final chunk is drained by the host readback.
            if cancelled.is_some() && checkpoint.is_none() && !emit {
                self.sync_all()?;
            }
            #[cfg(all(feature = "rocm", feature = "iq3"))]
            if self.tail_ref().draft_capacity().is_some() {
                if cancelled.is_some_and(|check| check()) {
                    return Ok(false);
                }
                self.tail().publish_draft(start, ids)?;
            }
        }
        if let Some(trace) = self.split.as_mut().and_then(|split| split.trace.take()) {
            self.sync_all()?;
            trace.report()?;
        }
        if let Some(tap) = l5_tap {
            tap.finish_and_write()?;
        }
        if let Some(tap) = indexer_tap {
            if self.pager.is_none() {
                tap.finish_and_write(&self.device, &self.model, &self.cache)?;
            } else {
                eprintln!("[indexer-tap] skipped: prompt spilled to paged/sparse KV");
            }
        }
        Ok(true)
    }

    /// Pipelined split prefill of the remaining `tokens` at `pos` (`schedule::pipe`): sub-chunks
    /// of the wide arena in flight on both shards. `Ok(None)` when this configuration keeps the
    /// sequential schedule (nothing was launched); otherwise the prefill ran to the end.
    #[cfg(all(feature = "rocm", feature = "iq3"))]
    #[allow(clippy::too_many_arguments)]
    fn pipelined_prefill(
        &mut self,
        tokens: &[u32],
        pos: usize,
        emit_last: bool,
        cancelled: Option<&dyn Fn() -> bool>,
        readout: &mut Option<LogitReadout<'_>>,
        arena: Arena,
    ) -> Result<Option<bool>> {
        use schedule::{MIN_PIPE_ROWS, PIPE_DEPTH, TENSOR_QUERY_TILE, pipelined_prefill};
        let Some(split) = self.split.as_ref() else {
            return Ok(None);
        };
        let (first, second) = (&self.device, &split.device);
        if !pipelined_prefill()
            || !self.prefill.is_fast()
            || !self.prefill.batches_experts()
            || self.pager.is_some()
            || !first.has_wide_prefill()
            || !second.has_wide_prefill()
            || !self.model.uses_packed_iq()
            || !first.uses_native_iq3_prefill()
            || first.implants.has_wide_prefill_hooks()
            || second.implants.has_wide_prefill_hooks()
        {
            return Ok(None);
        }
        let width = first.wide_width();
        let pipe = width / PIPE_DEPTH;
        let count = tokens.len().div_ceil(pipe);
        let last_len = tokens.len() - (count - 1) * pipe;
        // One sub-chunk has nothing to overlap, a tiny last one would leave the tensor path,
        // and sub-chunks under `MIN_PIPE_ROWS` rows lose more to per-chunk fixed costs and
        // kernel efficiency than the overlap hides (2.4K prompt: 7% slower than sequential).
        if count < 2 || last_len < TENSOR_QUERY_TILE || pipe < MIN_PIPE_ROWS {
            return Ok(None);
        }
        // Draft taps ride their chunk's crossings into one lease whose consumer reads rows from
        // zero after each chunk: the drafter keeps the sequential schedule.
        if self.device.draft_capacity().is_some() {
            return Ok(None);
        }
        if cancelled.is_some_and(|check| check()) {
            return Ok(Some(false));
        }
        let mut readout = readout.take();
        let first_readout = readout.as_ref().map(|readout| readout.first);
        self.prepare_range(pos, pos + tokens.len())?;
        self.device.set_embedding_ring(PIPE_DEPTH)?;
        if let Some(pair) = self.split.as_mut().map(|split| &mut split.pair) {
            pair.set_stage_slots(PIPE_DEPTH)?;
        }
        let bounds = |index: usize| (index * pipe, if index == count - 1 { last_len } else { pipe });
        let mut step = Step::new(
            &self.model,
            &mut self.device,
            self.split.as_mut(),
            &self.cache,
            arena,
            self.prefill,
        );
        // Two sub-chunks are in flight, on rows `0..pipe` and `pipe..2 * pipe` of the arena.
        // `A*` are shard 0's segments (slots 0..11, 24..29, 36..41), `B*` shard 1's
        // (12..23, 30..35, 42..53). Sub-chunk `k` starts with `A0(k), B0(k)`; the next round
        // enqueues `A1(k), B1(k), A2(k), B2(k)` (then its head rows), and only then the newer
        // sub-chunk's `A0(k+1), B0(k+1)`, whose rows are the ones `k` has just left on both
        // shards. So shard 1 runs `B0(k), B1(k), B2(k), B0(k+1), ...` and `A0(k+1)` (embedding
        // stage, prelude, first loop pass) covers `B2(k)`; `A1(k)` and `A2(k)` depend on
        // `B0(k)` and `B1(k)` and cannot be hidden with two sub-chunks.
        let mut live: Vec<Option<schedule::PipeChunk>> = (0..PIPE_DEPTH).map(|_| None).collect();
        let start = |step: &mut Step<'_>, live: &mut Vec<Option<schedule::PipeChunk>>, k: usize| -> Result<()> {
            let (offset, len) = bounds(k);
            let rows = (k % PIPE_DEPTH) * pipe;
            let mut chunk = step.pipe_chunk(pos + offset, len, rows, first_readout);
            if let Some(trace) = step.trace_mut() {
                trace.set_segment(k, 0);
            }
            step.pipe_embed(&mut chunk, &tokens[offset..offset + len], cancelled)?;
            step.pipe_segment(&mut chunk, 0, cancelled)?;
            step.pipe_segment(&mut chunk, 1, cancelled)?;
            live[k % PIPE_DEPTH] = Some(chunk);
            if let Some(trace) = step.trace_mut() {
                trace.chunk_enqueued();
            }
            Ok(())
        };
        // The two segments a sub-chunk runs in this step, shard 0's then shard 1's.
        let middle = |step: &mut Step<'_>, live: &mut Vec<Option<schedule::PipeChunk>>, segments: [usize; 2], k: usize| -> Result<()> {
            let chunk = live[k % PIPE_DEPTH].as_mut().expect("sub-chunk in flight");
            for &segment in &segments {
                if let Some(trace) = step.trace_mut() {
                    trace.set_segment(k, segment);
                }
                step.pipe_segment(chunk, segment, cancelled)?;
            }
            Ok(())
        };
        start(&mut step, &mut live, 0)?;
        for round in 1..count + 1 {
            let k = round - 1;
            middle(&mut step, &mut live, [2, 3], k)?;
            middle(&mut step, &mut live, [4, 5], k)?;
            let chunk = live[k % PIPE_DEPTH].take().expect("sub-chunk in flight");
            step.pipe_finish(chunk, emit_last && k == count - 1, readout.as_mut())?;
            if round < count {
                start(&mut step, &mut live, round)?;
            }
        }
        // Wide chunks write no implant signal; the mirror keeps shard 0's copy current anyway.
        step.pipe_mirror_bus()?;
        drop(step);
        // Both shards are drained before anything that follows the prompt reads its state.
        self.sync_all()?;
        if let Some(pair) = self.split.as_mut().map(|split| &mut split.pair) {
            pair.set_stage_slots(1)?;
        }
        if let Some(trace) = self.split.as_mut().and_then(|split| split.trace.take()) {
            self.sync_all()?;
            trace.report()?;
        }
        Ok(Some(true))
    }

    #[cfg(all(feature = "rocm", feature = "iq3"))]
    #[allow(clippy::too_many_arguments)]
    fn try_prefill_wavefront(
        &mut self,
        pos: usize,
        tokens: &[u32],
        arena: Arena,
        step_width: usize,
        emit_last: bool,
        has_readout: bool,
        images: &[ImageRows],
        checkpoint: Option<&dyn Fn() -> bool>,
    ) -> Result<Option<usize>> {
        // When the wide arena already holds >= 2048 tokens sequentially, or holds the
        // entire prompt in one sequential chunk, sequential reads all 48 layers at full
        // width (beating wf_chunk = width/3 on prelude/coda). Wavefront activates via
        // INK_WAVEFRONT=1 or when sequential must split across chunks with step_width < 2048.
        let wf_env = std::env::var_os("INK_WAVEFRONT");
        if self.split.is_some() || wf_env.as_deref() == Some(std::ffi::OsStr::new("0")) {
            return Ok(None);
        }
        let force_wf = wf_env.as_deref() == Some(std::ffi::OsStr::new("1"));
        if !force_wf && (step_width >= 2048 || tokens.len() <= step_width) {
            return Ok(None);
        }
        if !self.prefill.is_fast()
            || !self.model.uses_packed_iq()
            || !self.device.uses_native_iq3_prefill()
            || self.pager.is_some()
            || has_readout
            || !images.is_empty()
            || self.device.implants.has_persona()
            || self.device.implants.has_imsa()
        {
            return Ok(None);
        }
        // Choose largest wf_chunk in {1024, 512, 256} where 3 * wf_chunk fits inside
        // the leased wide arena (step_width) and we have at least 2 chunks to overlap.
        let max_wf = (step_width / 3).min(model::EXT);
        let mut wf_chunk = if max_wf >= 1024 && tokens.len() >= 2048 {
            1024
        } else if max_wf >= 512 && tokens.len() >= 1024 {
            512
        } else if max_wf >= 256 && tokens.len() >= 512 {
            256
        } else {
            return Ok(None);
        };
        let end = pos + tokens.len();
        self.prepare_range(pos, end)?;
        if self.pager.is_some() {
            return Ok(None);
        }
        let has_loopcd = arena.loopcd_reference.is_some();
        let mut ring = None;
        while wf_chunk >= 256 {
            if tokens.len() >= 2 * wf_chunk {
                let words = schedule::wavefront::ring_words(wf_chunk, has_loopcd);
                if let Some(buf) = cache::DedicatedBuffer::allocate_words(&self.device.stream, words)? {
                    ring = Some(buf);
                    break;
                }
            }
            wf_chunk /= 2;
        }
        let Some(ring) = ring else {
            return Ok(None);
        };
        // Keep every wavefront chunk >= 16 tokens so tensor attention always engages.
        let rem = tokens.len() % wf_chunk;
        let wf_len = if rem > 0 && rem < 16 {
            tokens.len() - rem
        } else {
            tokens.len()
        };
        let wf_emit = emit_last && wf_len == tokens.len();
        let tapped = self.device.draft_capacity().is_some();
        let mut step = Step::new(
            &self.model,
            &mut self.device,
            self.split.as_mut(),
            &self.cache,
            arena,
            self.prefill,
        );
        step.prefill_wavefront(
            pos,
            &tokens[..wf_len],
            wf_chunk,
            &ring,
            wf_emit,
            tapped,
            checkpoint,
        )?;
        Ok(Some(wf_len))
    }
}

type ConsumeLogits<'a> = dyn FnMut(usize, &mut [f32]) -> Result<()> + 'a;

struct LogitReadout<'a> {
    first: usize,
    logits: Vec<f32>,
    consume: &'a mut ConsumeLogits<'a>,
}

impl LogitReadout<'_> {
    fn read(&mut self, device: &Device, arena: Arena, pos: usize) -> Result<()> {
        device.copy_logits(arena, &mut self.logits)?;
        (self.consume)(pos, &mut self.logits)
    }
}

struct Session<'a> {
    engine: &'a mut Engine,
    eos: u32,
    pos: usize,
    pending: Option<u32>,
    stats: Stats,
}

/// A decode step handed to `Engine::stagger_replay`: its captured graph (back in the
/// request's list once replayed) and that list's slot.
#[cfg(feature = "serve")]
pub(crate) struct StaggerMember {
    graph: Option<crate::device::whole_decode::SegmentGraph>,
    index: usize,
    /// Implant signal values of the member's sequence, per shard.
    signals: Option<[Option<u64>; 2]>,
    /// Blocks of `graph` enqueued so far.
    enqueued: usize,
    /// The gather of the boundary after the last enqueued block, to scatter before the next.
    staged: Option<(u64, usize)>,
    /// Device address of the token this step writes (shard 1's token tape at `pos + 1`).
    token_at: u64,
}

impl StaggerMember {
    /// A member without a graph (a placeholder while another one is handed around).
    pub(crate) fn empty() -> Self {
        Self { graph: None, index: 0, signals: None, enqueued: 0, staged: None, token_at: 0 }
    }

}

/// Outcome of a staggered step's launch.
#[cfg(feature = "serve")]
pub(crate) enum StaggerLaunch {
    Graph(Box<StaggerMember>),
    Eager,
    Stopped,
}

impl Session<'_> {
    fn generate_turn(
        &mut self,
        first: Option<u32>,
        max: usize,
        sampler: &mut Sampler,
        mut on_token: impl FnMut(u32) -> bool,
    ) -> Result<()> {
        if max == 0 || self.pos >= self.engine.position_limit() {
            return Ok(());
        }
        self.pending = Some(match first {
            Some(token) => token,
            None => self.choose(sampler)?,
        });
        let maximum = self.stats.gen_tokens + max;
        let mut first = true;
        while !self.advance_decode(maximum, first, true, sampler, &mut on_token)? {
            first = false;
        }
        Ok(())
    }

    fn advance_decode(
        &mut self,
        maximum: usize,
        first: bool,
        hot_pairs: bool,
        sampler: &mut Sampler,
        on_token: &mut impl FnMut(u32) -> bool,
    ) -> Result<bool> {
        let started = Instant::now();
        let result = self.advance_body(maximum, first, hot_pairs, sampler, on_token);
        self.stats.gen_time += started.elapsed();
        result
    }

    fn advance_body(
        &mut self,
        maximum: usize,
        first: bool,
        hot_pairs: bool,
        sampler: &mut Sampler,
        on_token: &mut impl FnMut(u32) -> bool,
    ) -> Result<bool> {
        let remaining = maximum.saturating_sub(self.stats.gen_tokens);
        if remaining == 0 {
            return Ok(true);
        }
        let token = self.pending.expect("prefill or previous decode selected a token");
        #[cfg(all(feature = "rocm", feature = "iq3"))]
        if self.engine.draft.is_some() {
            match self.draft_group(token, remaining, sampler, on_token)? {
                draft_runtime::Group::Progress { consumed, next } => {
                    debug_assert!(consumed > 0);
                    self.pending = Some(next);
                    return Ok(false);
                }
                draft_runtime::Group::Stopped => return Ok(true),
                draft_runtime::Group::Scalar => {}
            }
        }
        if !self.offer_token(token, remaining, on_token) {
            return Ok(true);
        }
        let _ = self.engine.tail().flush_cycle_escape()?;
        self.decode_forward(first, hot_pairs, sampler)?;
        Ok(false)
    }

    /// Phase 1 of a staggered scalar token (`Engine::stagger_eligible`): offers `pending`
    /// and enqueues its forward. The whole-step graph is taken out for
    /// `Engine::stagger_replay`; `Eager` when its capture failed and the step already ran
    /// (only its mirror and readback remain); `Stopped` when the turn ended before a forward.
    #[cfg(feature = "serve")]
    pub(crate) fn stagger_launch(
        &mut self,
        maximum: usize,
        sampler: &mut Sampler,
        mut on_token: impl FnMut(u32) -> bool,
    ) -> Result<StaggerLaunch> {
        let remaining = maximum.saturating_sub(self.stats.gen_tokens);
        if remaining == 0 {
            return Ok(StaggerLaunch::Stopped);
        }
        let token = self.pending.expect("prefill or previous decode selected a token");
        if !self.offer_token(token, remaining, &mut on_token) {
            return Ok(StaggerLaunch::Stopped);
        }
        let _ = self.engine.tail().flush_cycle_escape()?;
        let greedy = sampler.greedy();
        if !greedy {
            self.engine.set_tokens(self.pos, &[token])?;
        }
        let pos = self.pos;
        self.engine.reserve_token_tape(pos + 1)?;
        self.engine.prepare_range(pos, pos + 1)?;
        let arena = self.engine.device.prefill_geometry(self.engine.arena, self.engine.prefill_width).0;
        // As `Step::decode`: launches start on shard 0 with the thread bound to it.
        self.engine.device.stream.context().bind_to_thread()?;
        let mut step = Step::new(
            &self.engine.model,
            &mut self.engine.device,
            self.engine.split.as_mut(),
            &self.engine.cache,
            arena,
            self.engine.prefill,
        );
        // As `Step::decode`: launches start on shard 0 with the thread bound to it.
        step.generation = true;
        step.carry_all = true;
        let index = step.decode_whole_upload(pos, token, greedy)?;
        step.stagger_retire_solo(index)?;
        if !step.decode_whole_capture(index, greedy)? {
            step.mirror_signal_bus()?;
            return Ok(StaggerLaunch::Eager);
        }
        let graph = step.stagger_take(index).expect("captured split graph");
        let signals = step.stagger_signal_addresses();
        use crate::driver::DevicePtr as _;
        // The forward ends on shard 1: its replica of the token tape receives the token.
        let tail = self.engine.tail();
        let view = tail.toks.slice(pos + 1..pos + 2);
        let (pointer, _guard) = view.device_ptr(&tail.stream);
        let token_at = crate::driver::address(pointer);
        Ok(StaggerLaunch::Graph(Box::new(StaggerMember {
            graph: Some(graph),
            index,
            signals,
            enqueued: 0,
            staged: None,
            token_at,
        })))
    }

    /// Phase 2: shard 1's implant signal values back to shard 0 (as after every forward
    /// that ends there), then the readback of the token after the forward at `pos`. With
    /// `INKSPREN_TRACE_STAGGER`, `wait` receives the µs that readback blocked.
    #[cfg(feature = "serve")]
    pub(crate) fn stagger_collect(&mut self, member: &mut StaggerMember, position: usize, sampler: &mut Sampler) -> Result<()> {
        if let Some(graph) = member.graph.take() {
            self.engine.device.stream.context().bind_to_thread()?;
            let mut step = Step::new(
                &self.engine.model,
                &mut self.engine.device,
                self.engine.split.as_mut(),
                &self.engine.cache,
                self.engine.arena,
                self.engine.prefill,
            );
            step.stagger_return(member.index, graph);
        }
        self.pos += 1;
        let started = Instant::now();
        // Only this member's token is awaited: later members' last blocks may still be queued.
        let token = if member.token_at != 0 && sampler.greedy() {
            schedule::stagger_readback::take(position)?
        } else {
            self.choose(sampler)?
        };
        self.pending = Some(token);
        schedule::stagger_trace::wait(started.elapsed().as_secs_f64() * 1e6);
        schedule::stagger_trace::host("readback");
        Ok(())
    }

    fn offer_token(&mut self, token: u32, remaining: usize, on_token: &mut impl FnMut(u32) -> bool) -> bool {
        self.stats.gen_tokens += 1;
        self.pending = Some(token);
        self.engine.tail().observe_committed_token(token);
        token != self.eos && on_token(token) && remaining > 1 && self.ctx_left() != 0
    }

    /// Draws the id that follows the forward at the current position from what is still
    /// live on the device: one wait either way.
    fn choose(&mut self, sampler: &mut Sampler) -> Result<u32> {
        self.engine.trace_logits(self.pos);
        let token = if let Some(banned) = self.engine.tail().take_cycle_ban_token() {
            self.engine.sample_excluding(sampler, banned)?
        } else if sampler.greedy() {
            self.engine.next_token(self.pos)?
        } else {
            self.engine.sample(sampler)?
        };
        if std::env::var_os("INK_TRACE_LOGITS").is_some() {
            eprintln!("[trace-logits] pos={} token={token}", self.pos);
        }
        Ok(token)
    }

    /// Feeds the pending id through one decode forward and leaves the next id in `pending`.
    /// `first` promotes a packed pager once per turn; `hot_pairs` installs the solo decode
    /// staging a turn needs, which a paged session does not use.
    fn decode_forward(&mut self, first: bool, hot_pairs: bool, sampler: &mut Sampler) -> Result<()> {
        let token = self.pending.expect("prefill or previous decode selected a token");
        if first && hot_pairs && self.engine.pager.is_none() {
            let reserve = Engine::pager_workspace(self.engine.prefill_width, self.engine.cache.encoding());
            self.engine
                .device
                .install_hot_pairs(&self.engine.model, reserve)?;
        }
        #[cfg(feature = "iq3")]
        if first && self.engine.model.uses_packed_iq() {
            if let Some(pager) = &mut self.engine.pager {
                pager.promote_for_decode(&self.engine.device)?;
            }
        }
        let greedy = sampler.greedy();
        if !greedy {
            self.engine.set_tokens(self.pos, &[token])?;
        }
        #[cfg(all(feature = "rocm", feature = "iq3"))]
        let tapped = self.engine.device.draft_capacity().is_some();
        #[cfg(all(feature = "rocm", feature = "iq3"))]
        self.engine.tail().check_draft_frontier(self.pos)?;
        if let Some(diag) = self.engine.device.loop_diag.as_mut() {
            diag.begin_step(self.pos, self.stats.gen_tokens);
        }
        #[cfg(all(feature = "rocm", feature = "iq3"))]
        self.engine.step_with_taps(self.pos, token, true, greedy, true, tapped)?;
        #[cfg(not(all(feature = "rocm", feature = "iq3")))]
        self.engine.step_inner(self.pos, token, true, greedy, true)?;
        if self.engine.device.loop_diag.as_ref().is_some_and(|d| d.is_active()) {
            let ar = self.engine.arena;
            let fout_off = ar.rows(0..1).start + ar.fout as usize;
            let logits_off = ar.logits as usize;
            let n_vocab = self.engine.model.n_vocab;
            let softcap = self.engine.model.softcap;
            let eos = self.eos;
            if let Some(mut diag) = self.engine.device.loop_diag.take() {
                let res = diag.finish_step(
                    &self.engine.device.stream,
                    self.engine.device.active_act(),
                    fout_off,
                    logits_off,
                    n_vocab,
                    softcap,
                    eos,
                );
                self.engine.device.loop_diag = Some(diag);
                if let Some((entropy, margin, max_cos_hist, far_pages)) = res? {
                    if let Some(sel) = self
                        .engine
                        .pager
                        .as_mut()
                        .and_then(|p| p.wht.as_mut())
                        .and_then(|w| w.selection.as_mut())
                    {
                        sel.update_adaptive_top(entropy, margin, max_cos_hist, far_pages);
                    }
                }
            }
        }
        self.pos += 1;
        #[cfg(all(feature = "rocm", feature = "iq3"))]
        draft_runtime::step_trace::mark("scalar_fwd");
        self.pending = Some(self.choose(sampler)?);
        #[cfg(all(feature = "rocm", feature = "iq3"))]
        draft_runtime::step_trace::mark("scalar_pick");
        if self.engine.tail_ref().draft_capacity().is_some() {
            self.engine.tail().publish_draft(self.pos - 1, &[token])?;
        }
        Ok(())
    }

    fn prefill_inner(
        &mut self,
        tokens: &[u32],
        cancelled: Option<impl Fn() -> bool>,
        greedy: bool,
    ) -> Result<Option<Option<u32>>> {
        let is_cancelled = || cancelled.as_ref().is_some_and(|check| check());
        if is_cancelled() {
            return Ok(None);
        }
        let started = Instant::now();
        let input: Vec<_> = self
            .pending
            .into_iter()
            .chain(tokens.iter().copied())
            .collect();
        if input.is_empty() {
            return Err(ScheduleError::EmptyPrompt.into());
        }
        self.engine.tail().observe_prompt_tokens(&input)?;
        let end = self
            .pos
            .checked_add(input.len())
            .ok_or(ScheduleError::PositionOverflow)?;
        self.engine.reserve(end)?;
        // If this retained turn will require migration, do it while no writes from
        // the turn exist. The pending token remains outside the committed rows.
        #[cfg(feature = "rocm")]
        if self.engine.pager_policy.auto_sparse && self.pos >= cache::pager::wht::RECENT_ROWS {
            self.engine.prepare_range(self.pos, end)?;
        }
        if !self
            .engine
            .prefill_with_lease(self.pos, &input, true, cancelled.as_ref())?
        {
            return Ok(None);
        }
        // A sampled turn draws from the logits that are still live, so the argmax id
        // is only read back when it is the id to emit. Still synchronize before
        // stopping the prefill clock so GPU prefill work does not leak into decode_ms.
        let first = if greedy {
            Some(self.engine.next_token(end)?)
        } else {
            self.engine.sync_all()?;
            None
        };
        if is_cancelled() {
            return Ok(None);
        }
        self.commit_prefill(end, input.len(), started);
        Ok(Some(first))
    }

    fn prefill_range(
        &mut self,
        pos: usize,
        tokens: &[u32],
        emit_last: bool,
        cancelled: Option<&impl Fn() -> bool>,
    ) -> Result<bool> {
        if cancelled.is_some() {
            self.engine
                .prefill_with_lease(pos, tokens, emit_last, cancelled)
        } else {
            self.engine
                .prefill_range(pos, tokens, emit_last, cancelled, None)
        }
    }

    fn commit_prefill(&mut self, end: usize, prompt_tokens: usize, started: Instant) {
        self.pos = end;
        self.pending = None;
        self.stats.prompt_tokens += prompt_tokens;
        self.stats.prompt_time += started.elapsed();
    }
}

impl Session<'_> {
    fn clear_turn(&mut self) {
        self.stats = Stats::default();
        self.pos = 0;
        self.pending = None;
    }

    #[cfg(feature = "serve")]
    fn reset_messages(&mut self) -> Result<()> {
        // Prefix lookup requires a clean target but may have the exact live producer.
        self.engine.reset_target()?;
        self.clear_turn();
        Ok(())
    }
}

impl InferenceSession for Session<'_> {
    fn reset(&mut self) -> inkspren_core::Result<()> {
        self.engine.reset()?;
        self.clear_turn();
        Ok(())
    }
    fn ctx_left(&self) -> usize {
        self.engine.position_limit().saturating_sub(self.pos + 1)
    }
    fn position(&self) -> usize {
        self.pos
    }
    fn context_cap(&self) -> Option<usize> {
        self.engine.context_cap
    }
    fn softcap(&self) -> f32 {
        self.engine.model.softcap
    }
    fn prepare(&mut self, tokens: usize) -> inkspren_core::Result<()> {
        let target = self
            .pos
            .checked_add(tokens)
            .ok_or_else(|| GpuError::from(ScheduleError::PositionOverflow))?;
        self.engine.reserve(target)?;
        Ok(())
    }

    fn prefill(&mut self, tokens: &[u32], greedy: bool) -> inkspren_core::Result<Option<u32>> {
        Ok(self
            .prefill_inner(tokens, None::<fn() -> bool>, greedy)?
            .expect("prefill cannot stop without a cancellation check"))
    }

    fn generate(
        &mut self,
        first: Option<u32>,
        max: usize,
        sampler: &mut Sampler,
        on_token: impl FnMut(u32) -> bool,
    ) -> inkspren_core::Result<()> {
        if max == 0 {
            return Ok(());
        }
        #[cfg(all(feature = "rocm", feature = "iq3"))]
        let started = Instant::now();
        #[cfg(all(feature = "rocm", feature = "iq3"))]
        let before_graph = self.engine.device.whole_decode.replays;
        #[cfg(all(feature = "rocm", feature = "iq3"))]
        let before_draft = self.engine.draft_counts();
        #[cfg(all(feature = "rocm", feature = "iq3"))]
        let before_pos = self.pos;
        // Pre-reserve dense KV + token tape once for the decode turn (capped at +512 rows)
        // so captured HIP decode/verify graphs are not repeatedly wiped every 64 tokens.
        #[cfg(all(feature = "rocm", feature = "iq3"))]
        if self.engine.pager.is_none()
            && self.engine.pager_policy.kv4.is_none()
            && self.engine.device.can_capture_whole_decode()
            && self.engine.tail_ref().can_capture_whole_decode()
        {
            let target = self
                .pos
                .saturating_add(max.min(512).saturating_add(schedule::verify_graph::WIDTH))
                .min(self.engine.position_limit());
            if target > self.pos {
                let _ = self.engine.reserve(target);
                let _ = self.engine.reserve_token_tape(target);
            }
        }
        self.engine.device.begin_hot_turn();
        let result = self.generate_turn(first, max, sampler, on_token);
        self.engine
            .device
            .finish_hot_turn(result.is_ok() && self.pending == Some(self.eos));
        result?;
        #[cfg(all(feature = "rocm", feature = "iq3"))]
        let elapsed = started.elapsed();
        #[cfg(all(feature = "rocm", feature = "iq3"))]
        {
            let graph = self.engine.device.whole_decode.replays - before_graph;
            let draft = before_draft.zip(self.engine.draft_counts());
            if self.engine.device.whole_decode.enabled || graph != 0 || draft.is_some() {
                let (mode, windows, accepted) = draft.map_or(("off", 0, 0), |((_, w0, a0), (mode, w1, a1))| (mode, w1-w0, a1-a0));
                let widths = self.engine.draft_width_hist();
                if let Some(hist) = widths.as_deref() {
                    eprintln!("[inkspren] decode: drafter={mode} windows={windows} kept={accepted} widths={hist} whole_B1={graph} committed={} retained_input_end={before_pos} pending={} decode_ms={:.3}", self.pos-before_pos, self.pending.map_or(0, |id| id), elapsed.as_secs_f64()*1000.);
                } else {
                    eprintln!("[inkspren] decode: drafter={mode} W4_windows={windows} W4_kept={accepted} whole_B1={graph} committed={} retained_input_end={before_pos} pending={} decode_ms={:.3}", self.pos-before_pos, self.pending.map_or(0, |id| id), elapsed.as_secs_f64()*1000.);
                }
            }
        }
        if !self.engine.device.implants.plan().is_empty() {
            let trace = self.engine.device.read_implant_trace()?;
            if trace.any_fired() {
                eprintln!("[implant] fired: {trace}");
            }
        }
        Ok(())
    }

    fn stats(&self) -> Stats {
        self.stats
    }

    fn memory_note(&self, bench: bool) -> String {
        let mib = |bytes| bytes as f64 / 1048576.0;
        let bytes = self.engine.device.swa.buffer().num_bytes()
            + self.engine.device.full.buffer().num_bytes();
        let encoding = if self.engine.cache.encoding().is_kv8() {
            " KV8"
        } else {
            ""
        };
        let mut note = format!("K/V cache{encoding} {:.1} MiB dense", mib(bytes));
        if let Some(pager) = &self.engine.pager {
            if let Some(pool) = &pager.wht {
                let [ram, disk] = pool.backing_bytes();
                return format!(
                    "{note} | KV4 {:.1} MiB GPU, {:.1} MiB RAM, {:.1} MiB file payload; {:.1} MiB GPU pager total",
                    mib(pool.bytes()),
                    ram as f64 / 1048576.0,
                    disk as f64 / 1048576.0,
                    mib(pager.allocated_device_bytes())
                );
            }
            let t = &pager.traffic;
            note.push_str(&format!(
                " | paged origin {}: {} GPU, {} RAM, {} disk tiles",
                pager.resident_rows, t.gpu_pages, t.ram_pages, t.disk_pages
            ));
        }
        if bench {
            note.push_str(&format!(
                " | activation scratch {:.1} MiB; {} profile, persistent width {} tokens",
                mib(self.engine.device.act.len() * size_of::<f32>()),
                self.engine.prefill.label(),
                self.engine.prefill_width
            ));
        }
        note
    }
}

fn check(engine: &mut Engine, prefix: &str) -> Result<()> {
    if prefix.is_empty() {
        return Err(ScheduleError::MissingReferencePrefix.into());
    }
    let tokens: Vec<u32> = fs::read_to_string(format!("{prefix}.tokens"))?
        .lines()
        .map(|line| line.trim().parse())
        .collect::<std::result::Result<_, _>>()?;
    let mut reference = BufReader::new(File::open(format!("{prefix}.logits"))?);
    let mut raw = vec![0u8; engine.model.n_vocab * 4];
    let size = reference.get_ref().metadata()?.len();
    let rows = (size / raw.len() as u64) as usize;
    if rows == 0 || rows > tokens.len() || size % raw.len() as u64 != 0 {
        return Err(ScheduleError::ReferenceLengthMismatch.into());
    }
    let from = tokens.len() - rows;
    engine.reserve(tokens.len())?;
    let mut passed = true;
    let softcap_value = engine.model.softcap;
    let mut consume = |pos: usize, logits: &mut [f32]| -> Result<()> {
        let token = tokens[pos];
        reference.read_exact(&mut raw)?;
        let expected: Vec<f32> = raw
            .as_chunks::<4>().0.iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        for value in logits.iter_mut() {
            *value = softcap(*value, softcap_value);
        }
        let scores = compare(&expected, logits)?;
        let ok = (scores.expected == scores.actual || scores.margin <= 0.02)
            && scores.max_error <= 0.15
            && scores.kl <= 0.01;
        println!(
            "pos {pos:3} tok {token:6} oracle {} actual {} margin {:.6} maxdiff {:.6} KL {:.8} {}",
            scores.expected,
            scores.actual,
            scores.margin,
            scores.max_error,
            scores.kl,
            if ok { "OK" } else { "FAIL" }
        );
        passed &= ok;
        Ok(())
    };
    engine.prefill_range(
        0,
        &tokens,
        false,
        None::<&fn() -> bool>,
        Some(LogitReadout {
            first: from,
            logits: vec![0.; engine.model.n_vocab],
            consume: &mut consume,
        }),
    )?;
    if !passed {
        return Err(ScheduleError::ReferenceLogitGateFailed.into());
    }
    Ok(())
}

struct Scores {
    expected: usize,
    actual: usize,
    margin: f32,
    max_error: f32,
    kl: f64,
}

fn compare(expected: &[f32], actual: &[f32]) -> Result<Scores> {
    if !expected.iter().chain(actual).all(|x| x.is_finite()) {
        return Err(ScheduleError::NonFiniteLogits.into());
    }
    fn peak(xs: &[f32]) -> (usize, f32) {
        xs.iter()
            .copied()
            .enumerate()
            .fold((0, f32::NEG_INFINITY), |best, (i, value)| {
                if value > best.1 {
                    (i, value)
                } else {
                    best
                }
            })
    }
    let (a, pa) = peak(expected);
    let (b, pb) = peak(actual);
    let runner_up = expected
        .iter()
        .enumerate()
        .filter(|(i, _)| *i != a)
        .map(|(_, &v)| v)
        .fold(f32::NEG_INFINITY, f32::max);
    let lse = |xs: &[f32], p: f32| {
        f64::from(p)
            + xs.iter()
                .map(|&v| (f64::from(v) - f64::from(p)).exp())
                .sum::<f64>()
                .ln()
    };
    let (la, lb) = (lse(expected, pa), lse(actual, pb));
    let mut kl = 0.0;
    let mut max_error: f32 = 0.0;
    for (&x, &y) in expected.iter().zip(actual) {
        let (p, q) = (f64::from(x) - la, f64::from(y) - lb);
        kl += p.exp() * (p - q);
        max_error = max_error.max((x - y).abs());
    }
    Ok(Scores {
        expected: a,
        actual: b,
        margin: pa - runner_up,
        max_error,
        kl,
    })
}

pub(crate) struct SessionSnapshot {
    target: device::PrefixState,
    wht: Option<cache::pager::wht::WhtSnapshot>,
    #[cfg(all(feature = "rocm", feature = "iq3"))]
    draft: Option<(native_draft::Checkpoint, usize)>,
}

impl SessionSnapshot {
    pub(crate) fn bytes(&self) -> usize {
        #[cfg(all(feature = "rocm", feature = "iq3"))]
        let draft_bytes = self.draft.as_ref().map_or(0, |(_, b)| *b);
        #[cfg(not(all(feature = "rocm", feature = "iq3")))]
        let draft_bytes = 0usize;
        self.target.bytes()
            + self.wht.as_ref().map_or(0, |w| w.bytes())
            + draft_bytes
    }
}

impl Engine {
    fn snapshot_dense_rows(&self, pos: usize) -> Option<usize> {
        let [swa, full] = self.cache.capacities_now();
        if pos.min(self::model::EXT) > swa {
            return None;
        }
        match &self.pager {
            None => (pos <= full).then_some(pos),
            Some(pager) => {
                let pool = pager.wht.as_ref()?;
                if pool.recent.is_some() {
                    Some(pos.min(full))
                } else {
                    Some(0)
                }
            }
        }
    }

    pub(crate) fn can_snapshot_prefix(&self, tokens: usize) -> bool {
        self.dense_covers(tokens) || self.pager_policy.kv4.is_some()
    }

    pub(crate) fn estimated_snapshot_bytes(&self, pos: usize) -> usize {
        if pos == 0 {
            return 0;
        }
        let target_bytes = if self.pager_policy.kv4.is_some() {
            let shape = self.device.prefix_shape_at(&self.cache, pos, 0);
            let full_slots = (0..N_SLOT).filter(|&s| self.cache.is_full(s)).count();
            let pages = pos.div_ceil(cache::pager::wht::PAGE_ROWS);
            let wht_bytes = full_slots * pages * cache::pager::wht::Mode::Kv4.page_bytes();
            let summary_bytes = if self.pager_policy.kv4 == Some(Kv4Selection::Sparse) {
                full_slots * (pos / cache::pager::wht::PAGE_ROWS) * self::model::NKV * 416
            } else {
                0
            };
            self.device.prefix_state_bytes_at(&self.cache, shape) + wht_bytes + summary_bytes
        } else {
            self.device.prefix_state_bytes(&self.cache, pos)
        };
        #[cfg(all(feature = "rocm", feature = "iq3"))]
        let draft_bytes = self.draft_checkpoint_bytes(pos).unwrap_or(0) as usize;
        #[cfg(not(all(feature = "rocm", feature = "iq3")))]
        let draft_bytes = 0usize;
        target_bytes + draft_bytes
    }

    pub(crate) fn snapshot_bytes(&self, pos: usize) -> Option<usize> {
        if pos == 0 {
            return Some(0);
        }
        let dense_rows = self.snapshot_dense_rows(pos)?;
        let shape = self.device.prefix_shape_at(&self.cache, pos, dense_rows);
        let target_bytes = self.device.prefix_state_bytes_at(&self.cache, shape);
        let wht_bytes = self
            .pager
            .as_ref()
            .and_then(|p| p.wht.as_ref())
            .map_or(0, |w| w.snapshot_bytes());
        #[cfg(all(feature = "rocm", feature = "iq3"))]
        let draft_bytes = self.draft_checkpoint_bytes(pos).unwrap_or(0) as usize;
        #[cfg(not(all(feature = "rocm", feature = "iq3")))]
        let draft_bytes = 0usize;
        Some(target_bytes + wht_bytes + draft_bytes)
    }

    pub(crate) fn snapshot_fits(&self, snap: &SessionSnapshot) -> bool {
        if snap.wht.is_some() {
            snap.target.pos() <= self.position_limit()
        } else if self.pager.is_none() {
            self.device.prefix_state_fits(&self.cache, &snap.target)
        } else {
            snap.target.pos() <= self.position_limit()
        }
    }

    pub(crate) fn capture_session_snapshot(&mut self, pos: usize) -> Result<SessionSnapshot> {
        let dense_rows = self
            .snapshot_dense_rows(pos)
            .ok_or(CacheError::SnapshotUnsupportedLayout)?;
        let shape = self.device.prefix_shape_at(&self.cache, pos, dense_rows);
        let target = self.device.capture_prefix_at(&self.cache, shape)?;
        let wht = match self.pager.as_ref().and_then(|p| p.wht.as_ref()) {
            Some(pool) => Some(pool.capture_snapshot(&self.device)?),
            None => None,
        };
        #[cfg(all(feature = "rocm", feature = "iq3"))]
        let draft = if let Some(bytes) = self.draft_checkpoint_bytes(pos) {
            Some((self.capture_draft_checkpoint(pos)?, bytes as usize))
        } else {
            None
        };
        Ok(SessionSnapshot {
            target,
            wht,
            #[cfg(all(feature = "rocm", feature = "iq3"))]
            draft,
        })
    }

    pub(crate) fn restore_session_snapshot(
        &mut self,
        snap: &SessionSnapshot,
        bypass_reason: &str,
    ) -> Result<()> {
        let pos = snap.target.pos();
        self.check_position(pos)?;
        self.device.stream.synchronize()?;
        if self.pager.is_some() {
            self.pager = None;
        }
        self.reserve_token_tape(pos)?;
        self.cache.reserve_swa(pos, &mut self.device)?;
        if let Some(wht_snap) = &snap.wht {
            use cache::pager::wht::{Pool, Selection};
            let encoding = self.cache.encoding();
            self.device.release_hot_pairs()?;
            self.device.load_paged(encoding, false)?;
            self.device.load_wht()?;
            if wht_snap.has_recent {
                #[cfg(feature = "rocm")]
                {
                    let recent_rows = cache::pager::wht::RECENT_ROWS;
                    let [swa, full] = self.cache.capacities_now();
                    if full != recent_rows {
                        let target_swa = swa.max(pos.min(self::model::EXT));
                        if !self.cache.resize(&mut self.device, [target_swa, recent_rows])? {
                            return Err(CacheError::AllocationFailed {
                                buffer: "recent KV ring for snapshot restore",
                            }
                            .into());
                        }
                    }
                }
            }
            let full_count = (0..N_SLOT).filter(|&s| self.cache.is_full(s)).count();
            let mut pager = cache::pager::Pager::new(
                &self.device,
                0,
                self.position_limit(),
                self.prefill_width,
                encoding,
                |slot| self.cache.is_full(slot),
                self.pager_policy.page_device_cap,
            )?;
            let mut pool = Pool::new(
                wht_snap.mode,
                self.position_limit(),
                full_count,
                self.pager_policy.page_device_cap,
                &self.device.sparse,
            )?;
            if wht_snap.has_selection {
                let top = (wht_snap.top != 0).then_some(wht_snap.top);
                pool.set_selection(
                    Selection::new(
                        &self.device,
                        top,
                        self.position_limit(),
                        &[],
                    )?,
                    &self.device.sparse,
                );
            }
            let overhead = pager.allocated_workspace().0;
            #[cfg(feature = "rocm")]
            if wht_snap.has_recent {
                pool.enable_recent(&self.device, overhead + pool.allocation())?;
            }
            self.device.restore_prefix_state(&self.cache, &snap.target)?;
            pool.restore_snapshot(&self.device, overhead, wht_snap)?;
            pager.wht = Some(pool);
            self.pager = Some(pager);
        } else {
            if !self.dense_covers(pos) {
                let ok = self.cache.reserve_dense(
                    pos,
                    self.position_limit(),
                    &mut self.device,
                    self.pager_policy.contiguous_cap,
                    Self::pager_workspace(self.prefill_width, self.cache.encoding()),
                    false,
                )?;
                if !ok {
                    return Err(CacheError::AllocationFailed {
                        buffer: "dense KV cache for snapshot restore",
                    }
                    .into());
                }
            }
            self.device.restore_prefix_state(&self.cache, &snap.target)?;
        }
        #[cfg(all(feature = "rocm", feature = "iq3"))]
        self.restore_draft_or_bypass(
            pos,
            snap.draft.as_ref().map(|(c, _)| c),
            bypass_reason,
        )?;
        #[cfg(not(all(feature = "rocm", feature = "iq3")))]
        let _ = bypass_reason;
        Ok(())
    }
}

#[cfg(all(feature = "rocm", feature = "iq3"))]
impl Engine {
    fn configure_sparse_migration(&mut self, cmd: &str, options: &Opts) {
        self.pager_policy.auto_sparse = matches!(cmd, "run" | "chat" | "serve")
            && self.prefill.is_fast()
            && self.guidance() == Guidance::Hidden
            && !options.kv_exact && !options.kv8 && !options.kv_v8_on_spill
            && options.kv4.is_none()
            && self.model.uses_packed_iq()
            && !self.model.uses_mixed_iq()
            && self.device.uses_resident_native_iq3()
            && self.split.is_none();
    }
}

fn load_command_engine(cmd: &str, options: &Opts) -> Result<(Engine, Tokenizer)> {
    if options.kv_disk {
        return Err(ScheduleError::UnsupportedOption {
            option: "--kv-disk",
            requirement: "Metal-only option",
        }
        .into());
    }
    let profile = Profile::select(cmd, options.gpu_profile);
    let encoding = cache_encoding(cmd, options, profile)?;
    validate_kv4_options(cmd, options, profile)?;
    let device = driver::device_ordinal()?;
    let kind = match cmd {
        "serve" => SessionKind::Messages,
        "chat" if options.reuse_prefix_tokens.is_some() => SessionKind::PrivateChat,
        _ => SessionKind::Command,
    };
    let mut engine = Engine::load_encoded_with_sparse(
        &options.model,
        options.ctx,
        device,
        kind,
        options.guidance,
        profile,
        reload::Placement::Untracked,
        encoding,
        &options.sparse,
    )?;
    engine.pager_policy.v8_on_spill = options.kv_v8_on_spill;
    let tk = Tokenizer::load(&engine.model.g);
    engine.device.set_profile(profile);
    engine.attach_patches(cmd, &options.patches, options.no_patch, options.loop_break, options.quiet, Some(&tk))?;
    if options.kv4.is_some() {
        if engine.model.uses_mixed_iq() {
            return Err(ScheduleError::UnsupportedOption {
                option: "--kv4",
                requirement: "not supported with mixed IQ checkpoints",
            }
            .into());
        }
        if engine.model.uses_packed_iq() && !engine.device.uses_native_iq3_prefill() {
            return Err(ScheduleError::UnsupportedOption {
                option: "--kv4",
                requirement: "requires the native IQ3 backend",
            }
            .into());
        }
        engine.pager_policy.kv4 = options.kv4;
    }
    #[cfg(all(feature = "rocm", feature = "iq3"))]
    {
        #[cfg(feature = "serve")]
        let exclusive = cmd != "serve" || options.concurrency.active_requests == 1;
        #[cfg(not(feature = "serve"))]
        let exclusive = true;
        engine.configure_decode(options, cmd, exclusive)?;
        engine.configure_sparse_migration(cmd, options);
    }
    report_policy(&engine);
    Ok((engine, tk))
}

pub fn command(cmd: &str, options: &Opts) -> Result<()> {
    match cmd {
        "run" | "chat" | "bench" | "check" => {}
        #[cfg(feature = "serve")]
        "serve" => {}
        _ => {
            return Err(ScheduleError::UnsupportedOption {
                option: "command",
                requirement: "not available on this GPU backend",
            }
            .into())
        }
    }
    if cmd == "chat" && options.reuse_prefix_tokens.is_none() && !options.local_slots {
        if options.kv_disk {
            return Err(ScheduleError::UnsupportedOption {
                option: "--kv-disk",
                requirement: "Metal-only option",
            }
            .into());
        }
        let profile = Profile::select(cmd, options.gpu_profile);
        let encoding = cache_encoding(cmd, options, profile)?;
        validate_kv4_options(cmd, options, profile)?;
        return ordinary_chat(options, driver::device_ordinal()?, profile, encoding);
    }
    let (mut engine, tk) = load_command_engine(cmd, options)?;
    if cmd == "check" {
        return check(&mut engine, &options.reference);
    }
    let mut session = fresh_session(&mut engine, tk.eos);
    if options.local_slots {
        let mut slots = local_slots::LocalSlots::new(session, options.seed);
        return cli_runtime::command(cmd, options, &tk, &mut slots).map_err(Into::into);
    }
    if cmd == "chat" {
        if let Some(tokens) = options.reuse_prefix_tokens {
            let mut chat = private_chat::PrivateChat::new(session, tokens)?;
            return cli_runtime::command(cmd, options, &tk, &mut chat).map_err(Into::into);
        }
    }
    #[cfg(feature = "serve")]
    if cmd == "serve" {
        return serve::run(options, &tk, &mut session);
    }
    cli_runtime::command(cmd, options, &tk, &mut session).map_err(Into::into)
}

fn validate_kv4_options(cmd: &str, options: &Opts, profile: Profile) -> Result<()> {
    if options.kv4.is_none() {
        return Ok(());
    }
    if !matches!(cmd, "run" | "chat" | "serve") {
        return Err(ScheduleError::UnsupportedOption {
            option: "--kv4",
            requirement: "available for native GPU run, chat, and serve",
        }
        .into());
    }
    if options.kv8 || options.kv_v8_on_spill {
        return Err(ScheduleError::UnsupportedOption {
            option: "--kv4",
            requirement: "mutually exclusive with --kv8 and --kv-v8-on-spill",
        }
        .into());
    }
    if !matches!(profile, Profile::Fast | Profile::Ws3p) {
        return Err(ScheduleError::UnsupportedOption {
            option: "--kv4",
            requirement: "requires --profile fast or --profile ws3p",
        }
        .into());
    }
    Ok(())
}

fn default_auto_sparse_kv8(cmd: &str, options: &Opts, profile: Profile) -> bool {
    #[cfg(all(feature = "rocm", feature = "iq3"))]
    {
        matches!(cmd, "run" | "chat" | "serve")
            && matches!(profile, Profile::Fast | Profile::Ws3p)
            && options.guidance == Guidance::Hidden
            && !options.kv_exact
            && !options.kv8
            && !options.kv_v8_on_spill
            && options.kv4.is_none()
    }
    #[cfg(not(all(feature = "rocm", feature = "iq3")))]
    {
        let _ = (cmd, options, profile);
        false
    }
}

fn cache_encoding(cmd: &str, options: &Opts, profile: Profile) -> Result<cache::Encoding> {
    if options.kv8 && options.kv_v8_on_spill {
        return Err(ScheduleError::UnsupportedOption {
            option: "--kv8",
            requirement: "mutually exclusive with --kv-v8-on-spill",
        }
        .into());
    }
    if options.kv8 && !matches!(cmd, "run" | "chat" | "serve") {
        return Err(ScheduleError::UnsupportedOption {
            option: "--kv8",
            requirement: "available for native GPU run, chat, and serve",
        }
        .into());
    }
    Ok(if options.kv8 || default_auto_sparse_kv8(cmd, options, profile) {
        cache::Encoding::Kv8
    } else {
        cache::Encoding::Fp16
    })
}

fn ordinary_chat(
    options: &Opts,
    ordinal: usize,
    profile: Profile,
    encoding: cache::Encoding,
) -> Result<()> {
    let mut previous = None;
    loop {
        // Options are fixed for the lifetime of the loop. The model file and PCI
        // device are reidentified by the loader, not inferred from the ordinal.
        let mut engine = Engine::load_encoded_with_sparse(
            &options.model,
            options.ctx,
            ordinal,
            SessionKind::Command,
            options.guidance,
            profile,
            reload::Placement::Chat(previous.as_ref()),
            encoding,
            &options.sparse,
        )?;
        if previous.take().is_some() {
            eprintln!("[model reloaded; context cleared]");
        }
        engine.pager_policy.v8_on_spill = options.kv_v8_on_spill;
        let tk = Tokenizer::load(&engine.model.g);
        engine.device.set_profile(profile);
        engine.attach_patches("chat", &options.patches, options.no_patch, options.loop_break, options.quiet, Some(&tk))?;
        #[cfg(all(feature = "rocm", feature = "iq3"))]
        {
            engine.configure_decode(options, "chat", true)?;
            engine.configure_sparse_migration("chat", options);
        }
        report_policy(&engine);
        let allow_reload = !engine.model.uses_packed_iq();
        let session = fresh_session(&mut engine, tk.eos);
        let mut chat = local_chat::LocalChat::new(session);
        eprintln!("[inkspren] /new starts a chat keeping input checkpoints; /reset forgets them");
        if cli_runtime::chat(options, &tk, &mut chat, allow_reload)? == cli_runtime::ChatExit::Done
        {
            return Ok(());
        }
        previous = engine.device.take_reload_hint();
        reload::retire(engine)?;
    }
}

fn fresh_session(engine: &mut Engine, eos: u32) -> Session<'_> {
    Session {
        engine,
        eos,
        pos: 0,
        pending: None,
        stats: Stats::default(),
    }
}

fn report_policy(engine: &Engine) {
    let [swa, full] = engine.cache.capacities_now();
    let tape = engine.device.toks.len();
    let cap = match engine.context_cap {
        Some(cap) => format!("configured context cap {cap} tokens"),
        None => "no configured context cap".into(),
    };
    eprintln!("[inkspren] {cap}; initial KV rows SWA={swa}, full={full}; token tape {tape} entries");
    eprintln!(
        "[inkspren] native prefill: {} B{}",
        engine.prefill.label(),
        engine.prefill_width
    );
    if engine.cache.encoding().is_kv8() {
        eprintln!("[inkspren] cache: KV8 (keys and values)");
    }
    if let Some(mode) = engine.pager_policy.kv4 {
        let selection = match mode {
            Kv4Selection::Full => "full scan",
            Kv4Selection::Sparse => "WHT2 (24 far pages per head and query group)",
        };
        eprintln!("[inkspren] cache: KV4 full-attention K/V, FP16 sliding; selection: {selection}");
    }
    if engine.guidance() == Guidance::Hidden {
        eprintln!("[inkspren] generation: LoopCD-Hidden (alpha=0.30, passes=3)");
    }
}

#[cfg(test)]
mod tests;

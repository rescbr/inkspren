// Layer-major verification. Dense W2..W8 trials lazily capture and replay
// whole-step HIP graphs over shared MAX_WIDTH=8 buffers; short and paged
// trials run the same grouped traversal eagerly. The verifier owns the bounded
// undo journal and commits only the accepted prefix.

use super::{
    Arena, ArgPack, Argument, AttnArgs, CombineChunkArgs, EmbedArgs, FullAttentionArgs,
    GraphBuilder, KernelId, MoeArgs, NH, NKV, Result, SPLIT_TARGET, Step, Visit, full_tau,
    whole_decode::step_meta,
};
use crate::{
    decode_graph::DecodeGraph,
    device::Device,
    schedule::Geometry,
    device::whole_decode::{PagedCut, PagedVerifyGraph},
    driver::{self, DevicePtr, DevicePtrMut, LaunchConfig},
    model::{EMBED_SET, EXT},
    Engine, Sampler,
};
use std::{ops::Range, ptr::NonNull, sync::Arc, time::Instant};

pub(super) struct PagedCapture {
    stream: Arc<driver::Stream>,
    segments: Vec<DecodeGraph>,
    cuts: Vec<PagedCut>,
    total_nodes: usize,
}

impl PagedCapture {
    pub(super) fn cut(
        &mut self,
        slot: usize,
        layer: usize,
        weight: usize,
        remaining: usize,
        xin: [u32; 3],
    ) -> Result<()> {
        let graph = driver::end_graph_capture(&self.stream)?;
        self.total_nodes += driver::graph_nodes(&self.stream, graph)?;
        self.segments
            .push(GraphBuilder::finish_captured(&self.stream, graph)?);
        self.cuts.push(PagedCut {
            slot,
            layer,
            weight,
            remaining,
            xin,
        });
        driver::begin_graph_capture(&self.stream)?;
        Ok(())
    }
}

pub(crate) const WIDTH: usize = 8;
pub(crate) const JOURNAL_SLOTS: usize = WIDTH - 3;
pub(crate) const DETECTOR: usize = 8 + WIDTH;
pub(crate) const RECEIPT_WORDS: usize = DETECTOR + 1;

// A pre-launch capture or instantiate failure: nothing of the trial executed,
// the snapshot is restored and the stream is drained, so the controller may
// degrade to the whole B1 graph instead of treating this as a device fault.
fn capture_unavailable(source: crate::GpuError) -> crate::GpuError {
    crate::ScheduleError::VerifyGraphUnavailable { source }.into()
}

fn words(address: u64) -> [u32; 2] {
    [address as u32, (address >> 32) as u32]
}

fn pointer_words(ptr: u64) -> [u32; 2] {
    words(ptr)
}

/// Device inputs of a trial. The step metadata is uploaded on every shard (each shard's
/// kernels read their own copy); the proposals and the embedding table live on shard 0.
#[derive(Clone, Copy)]
pub(super) struct LiveInputs {
    metadata: [u64; 2],
    /// Packed proposals per shard (shard 1's L17 steering reads its own copy).
    pub(super) proposals: [u64; 2],
    table: u64,
    head: VerifyHead,
    pub(super) patch_transaction: bool,
}

impl LiveInputs {
    /// Metadata words of `row` on the shard selected last.
    pub(super) fn meta_at(self, row: usize, shard: usize) -> [u32; 2] {
        words(self.metadata[shard] + (row * 32) as u64)
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct PackProposal {
    source: [u32; 2],
    proposals: [u32; 2],
    receipt: [u32; 2],
    conf: [u32; 2],
    root: u32,
    eos: u32,
    width: u32,
    vocab: u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct CollectProposal {
    receipt: [u32; 2],
    pos: u32,
    width: u32,
}
unsafe impl Argument for PackProposal {}
unsafe impl Argument for CollectProposal {}
const _: () = assert!(size_of::<PackProposal>() == 48 && size_of::<CollectProposal>() == 16);

#[derive(Clone, Copy)]
#[repr(C)]
struct LiveEmbed {
    embed: EmbedArgs,
    metadata: [u32; 2],
    proposals: [u32; 2],
    table: [u32; 2],
}

#[derive(Clone, Copy)]
#[repr(C)]
struct LiveAttention {
    attn: AttnArgs,
    arena_base: u32,
    arena_stride: u32,
}

#[derive(Clone, Copy)]
#[repr(C)]
struct LiveSliding {
    chunk: LiveAttention,
    kv_stage_off: u32,
}

#[derive(Clone, Copy)]
#[repr(C)]
struct LiveCombine {
    part_off: u32,
    gate_off: u32,
    out_off: u32,
    arena_base: u32,
    arena_stride: u32,
}

// C layouts of initialized, four-byte aligned scalar fields only.
unsafe impl Argument for LiveEmbed {}
unsafe impl Argument for LiveAttention {}
unsafe impl Argument for LiveSliding {}
unsafe impl Argument for LiveCombine {}
const _: () = assert!(size_of::<LiveEmbed>() == 56);
const _: () = assert!(size_of::<LiveAttention>() == 144);
const _: () = assert!(size_of::<LiveSliding>() == 148);
const _: () = assert!(size_of::<LiveCombine>() == 20);

impl From<&FullAttentionArgs> for LiveAttention {
    fn from(arg: &FullAttentionArgs) -> Self {
        Self {
            attn: arg.attn,
            arena_base: arg.arena_base,
            arena_stride: arg.arena_stride,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct HeadArgs {
    pub(super) weight: [u32; 2],
    pub(super) row_bytes: u32,
    pub(super) rows: u32,
    pub(super) k: u32,
    pub(super) input: u32,
    pub(super) stride: u32,
    pub(super) logits: u32,
    pub(super) extra_logits: u32,
    pub(super) width: u32,
}
unsafe impl Argument for HeadArgs {}
const _: () = assert!(size_of::<HeadArgs>() == 40);

#[derive(Clone, Copy, PartialEq, Eq)]
struct HeadLogits {
    first: u32,
    extra: u32,
    rows: u32,
    width: usize,
}

impl HeadLogits {
    fn new(ar: Arena, rows: u32, width: usize) -> Option<Self> {
        // Borrow only the space after the live activation rows and before
        // the normal logits tail. This allocation is already owned by the arena.
        let extra = q5_extra_logits(ar.stride, rows, ar.logits, width)?;
        Some(Self { first: ar.logits, extra, rows, width })
    }

    fn at(self, chronological_row: usize) -> u32 {
        match physical_row(chronological_row, self.width) {
            0 => self.first,
            row => self.extra + (row as u32 - 1) * self.rows,
        }
    }
}

fn q5_extra_logits(stride: u32, rows: u32, tail: u32, width: usize) -> Option<u32> {
    // Always place extra verify logits past all WIDTH (8) live activation rows
    // so a narrower width's batched head never overwrites higher rows' zeroed
    // CtrlNormB1 arrival counters before a wider verify graph runs.
    let extra = stride.checked_mul(WIDTH as u32)?;
    let end = extra.checked_add(rows.checked_mul(width as u32 - 1)?)?;
    (end <= tail).then_some(extra)
}

fn physical_row(chronological_row: usize, width: usize) -> usize {
    width - 1 - chronological_row
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum VerifyHead {
    Greedy,
    GreedyBatch(HeadLogits),
    Sampled,
    SampledBatch(HeadLogits),
}

impl VerifyHead {
    fn new(sampled: bool, q5_logits: Option<HeadLogits>) -> Self {
        match (sampled, q5_logits) {
            (false, None) => Self::Greedy,
            (false, Some(logits)) => Self::GreedyBatch(logits),
            (true, None) => Self::Sampled,
            (true, Some(logits)) => Self::SampledBatch(logits),
        }
    }

    fn sampled(self) -> bool {
        matches!(self, Self::Sampled | Self::SampledBatch(_))
    }

    fn label(self) -> &'static str {
        match self {
            Self::Greedy => "scalar",
            Self::GreedyBatch(_) => "batched-q5",
            Self::Sampled => "sampled-lazy",
            Self::SampledBatch(_) => "sampled-batched-q5",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct VerifyKey {
    /// Per shard, its conv journal `row0` pointer (the trial's `VerifierPrefix`).
    journal: [[u32; 3]; 2],
    width: usize,
    tapped: bool,
    head: VerifyHead,
    patch_transaction: bool,
}

impl Step<'_> {
    fn verify_head_scratch(&self, width: usize) -> Option<HeadLogits> {
        if self.model.output.ty != inkspren_core::gguf::T_Q5_K || width < 2 {
            return None;
        }
        HeadLogits::new(self.ar, self.model.output.rows, width)
    }

    // Tapped verification has already mixed the same normalized head inputs.
    fn verify_project_logits(&mut self, logits: HeadLogits, states: &[usize]) -> Result<()> {
        if self.draft_rows == 0 {
            self.mix_head(0..logits.width, states)?;
        }
        let ar = self.ar;
        let head = &self.model.output;
        self.go_in(
            if logits.width <= 4 {
                KernelId::VerifyQ5Head
            } else {
                KernelId::VerifyQ5HeadWide
            },
            &HeadArgs {
                weight: words(head.off),
                row_bytes: head.row_bytes,
                rows: logits.rows,
                k: head.k,
                input: ar.fout,
                stride: ar.stride,
                logits: logits.first,
                extra_logits: logits.extra,
                width: logits.width as u32,
            },
            ((logits.rows as usize).div_ceil(8), 1, 1),
            128,
            0..ar.allocation_words(),
            0,
        )
    }

    pub(super) fn verify_output(
        &mut self,
        live: LiveInputs,
        positions: Range<usize>,
        states: &[usize],
    ) -> Result<()> {
        let width = positions.len();
        debug_assert_eq!(positions, 0..width);
        match live.head {
            VerifyHead::Sampled => Ok(()),
            VerifyHead::SampledBatch(logits) => self.verify_project_logits(logits, states),
            VerifyHead::GreedyBatch(logits) => {
                self.verify_project_logits(logits, states)?;
                for pos in positions {
                    self.write_argmax(pos, logits.at(pos))?;
                }
                Ok(())
            }
            VerifyHead::Greedy => {
                for pos in positions {
                    self.project_head(physical_row(pos, width), states)?;
                    self.write_argmax(pos, self.ar.logits)?;
                }
                Ok(())
            }
        }
    }

    // A short valid prefix of the producer buffer is the entire trial. The return
    // receipt is host-visible before traversal, so no EOS/padding row is executed.
    /// Packs the producer's rows on the shard that owns the drafter and the head (shard 1
    /// of a split), and returns the receipt with the packed proposals `[root, ids..]`.
    fn verify_proposals(
        &mut self,
        rows: NonNull<i32>,
        conf: Option<NonNull<f32>>,
        root: u32,
        eos: u32,
        limit: usize,
    ) -> Result<([u32; DETECTOR], Option<[f32; 7]>, [u32; WIDTH])> {
        self.device.select(super::OUTPUT_SET);
        let stream = self.device.dev().stream.clone();
        let v = self.device.dev().whole_decode.verify.as_ref().unwrap();
        let proposals = words(driver::address(v.proposals.device_ptr(&stream).0));
        let receipt = words(driver::address(v.receipt.device_ptr(&stream).0));
        let conf_words = conf.map_or([0, 0], |p| words(p.as_ptr() as u64));
        self.go(
            KernelId::VerifyPack,
            &PackProposal {
                source: words(rows.as_ptr() as u64),
                proposals,
                receipt,
                conf: conf_words,
                root,
                eos,
                width: limit as u32,
                vocab: self.model.n_vocab as u32,
            },
            (1, 1, 1),
            1,
        )?;
        let v = self.device.dev().whole_decode.verify.as_ref().unwrap();
        let mut result = [0; DETECTOR];
        let proposals = stream.clone_dtoh(&v.proposals.slice(..WIDTH))?;
        let mut proposals: [u32; WIDTH] = proposals.try_into().unwrap();
        if conf.is_some() {
            let raw = stream.clone_dtoh(&v.receipt.slice(..15))?;
            result[..8].copy_from_slice(&raw[..8]);
            let parsed = std::array::from_fn(|i| f32::from_bits(raw[8 + i]));
            return Ok((result, Some(parsed), proposals));
        }
        let _ = &mut proposals;
        result[..8].copy_from_slice(&stream.clone_dtoh(&v.receipt.slice(..8))?);
        Ok((result, None, proposals))
    }

    /// Trial inputs for every shard: uploads the step metadata on each and, for a captured
    /// trial, the packed proposals into shard 1's token tape (shard 0's VerifyEmbed writes
    /// them inside the graph). Returns the inputs and whether both shards hold verifier buffers.
    fn verify_inputs(
        &mut self,
        pos: usize,
        width: usize,
        proposals: &[u32],
        head: VerifyHead,
        patch_transaction: bool,
    ) -> Result<LiveInputs> {
        let metadata: [[u32; 8]; WIDTH] = std::array::from_fn(|i| {
            if i < width {
                step_meta(pos + i, full_tau(self.model, pos + i))
            } else {
                [0; 8]
            }
        });
        let mut live = LiveInputs {
            metadata: [0; 2],
            proposals: [0; 2],
            table: 0,
            head,
            patch_transaction,
        };
        for shard in 0..2 {
            let Some(device) = self.device.shard(shard) else {
                continue;
            };
            let stream = device.stream.clone();
            let verify = device.whole_decode.verify.as_mut().expect("verifier buffers");
            stream.memcpy_htod(metadata[..width].as_flattened(), &mut verify.metadata.slice_mut(..width * 8))?;
            live.metadata[shard] = driver::address(verify.metadata.device_ptr(&stream).0);
            if shard == 0 {
                live.table = driver::address(verify.table.device_ptr(&stream).0);
            }
            let proposals_words = driver::address(verify.proposals.device_ptr(&stream).0);
            live.proposals[shard] = proposals_words;
            stream.memcpy_htod(proposals, &mut verify.proposals.slice_mut(..proposals.len()))?;
            if shard != 0 {
                let tape: Vec<_> = proposals.iter().map(|&id| id as i32).collect();
                stream.memcpy_htod(&tape, &mut device.toks.slice_mut(pos..pos + width))?;
            }
        }
        Ok(live)
    }

    /// Pipeline split with a live implant transaction: folds shard 0's staged trial after its
    /// last launch and returns the earlier of the two shards' cutoff rows. A shard that cannot
    /// cut contributes nothing. `gate` unchanged without a split.
    fn split_cutoff(&mut self, gate: u32, width: usize, patch_transaction: bool) -> Result<u32> {
        let pending = self.split_cutoff_start(width, patch_transaction)?;
        self.split_cutoff_finish(gate, pending)
    }

    /// Queues shard 0's trial fold and its one-word readback behind the shard's last launch:
    /// its inputs (the shard's transaction and the bus of its last crossing) are final there,
    /// and the fold then runs before the GPU idles instead of waking it ~5 ms later. Returns
    /// the pinned buffer to finish with; `None` without a cut.
    fn split_cutoff_start(
        &mut self,
        width: usize,
        patch_transaction: bool,
    ) -> Result<Option<driver::ReadBack<u32>>> {
        if !patch_transaction || !self.device.is_split() {
            return Ok(None);
        }
        if !self.device.shard_ref(0).expect("split shard 0").implants.can_cut_verify() {
            return Ok(None);
        }
        #[cfg(all(feature = "rocm", feature = "iq3"))]
        crate::draft::step_trace::mark("cutoff_finish");
        let stream = self.device.shard_ref(0).expect("split shard 0").stream.clone();
        // A pageable copy's blocking wait sleeps; the word lands in a pinned buffer instead.
        let slot = self.device.cutoff_readback().expect("split readback slot");
        let mut readback = match slot.borrow_mut().take() {
            Some(readback) => readback,
            None => driver::read_back(&stream, 1)?,
        };
        let first = self.device.shard(0).expect("split shard 0");
        first.finish_verify_trial(width)?;
        let receipt = &first.whole_decode.verify.as_ref().unwrap().receipt;
        #[cfg(all(feature = "rocm", feature = "iq3"))]
        crate::draft::step_trace::mark("cutoff_launch");
        stream.memcpy_dtoh(&receipt.slice(DETECTOR..DETECTOR + 1), &mut readback)?;
        #[cfg(all(feature = "rocm", feature = "iq3"))]
        crate::draft::step_trace::mark("cutoff_copy");
        Ok(Some(readback))
    }

    /// Waits for the readback `split_cutoff_start` queued (complete by now in a captured
    /// trial) and returns the earlier cutoff row; parks the buffer for the next trial.
    fn split_cutoff_finish(&mut self, gate: u32, pending: Option<driver::ReadBack<u32>>) -> Result<u32> {
        let Some(readback) = pending else {
            return Ok(gate);
        };
        readback.wait_polled()?;
        let cutoff = unsafe { readback.completed_slice()[0] };
        self.device
            .cutoff_readback()
            .expect("split readback slot")
            .borrow_mut()
            .replace(readback);
        Ok(gate.min(cutoff))
    }

    fn verify_eager(&mut self, pos: usize, ids: &[u32], key: VerifyKey) -> Result<()> {
        self.verifying = true;
        self.verifier_journals = key.journal;
        self.verifier_prefix = key.journal[0];
        self.verify_patch_eager = key.patch_transaction;
        let ids_i32: Vec<_> = ids.iter().map(|&id| id as i32).collect();
        for shard in 0..2 {
            if let Some(device) = self.device.shard(shard) {
                device.stream.memcpy_htod(&ids_i32, &mut device.toks.slice_mut(pos..pos + ids.len()))?;
            }
        }
        self.device.select(0);
        self.device.dev().stage_embedding(self.model, ids)?;
        let all_argmax = !key.head.sampled();
        self.prefill_body(pos, ids.len(), false, None, None, &[], all_argmax)?;
        if key.patch_transaction {
            self.device.dev().finish_verify_trial(ids.len())?;
        }
        Ok(())
    }

    // Caller has already packed a valid proposal of length `key.width` (2..=WIDTH) and saved the transaction.
    #[allow(clippy::too_many_arguments)]
    fn verify_graph(&mut self, pos: usize, key: VerifyKey, proposals: &[u32]) -> Result<()> {
        let width = key.width;
        assert!((2..=WIDTH).contains(&width));
        let slot = width - 2;
        self.device.select(0);
        let stream = self.device.dev().stream.clone();
        stream.context().bind_to_thread()?;
        let split = self.device.is_split();
        let rebuild = {
            self.verify_live = Some(self.verify_inputs(pos, width, proposals, key.head, key.patch_transaction)?);
            let verify = self.device.shard(0).unwrap().whole_decode.verify.as_mut().unwrap();
            if split {
                !verify.split_graphs[slot].as_ref().is_some_and(|(old, _)| *old == key)
            } else {
                !verify.graphs[slot].as_ref().is_some_and(|(old, _)| *old == key)
            }
        };
        self.verifying = true;
        self.verifier_journals = key.journal;
        self.verifier_prefix = key.journal[0];
        if rebuild {
            let started = Instant::now();
            if split {
                let captured = self.capture_split(|step| {
                    step.prefill_body(0, width, false, None, None, &[], false)?;
                    if key.patch_transaction {
                        step.device.dev().finish_verify_trial(width)?;
                    }
                    Ok(())
                });
                match captured {
                    Ok(Some(graph)) => {
                        let (segments, nodes) = (graph.segments.len(), graph.segments.iter().map(|g| g.node_count()).sum::<usize>());
                        let verify = self.device.shard(0).unwrap().whole_decode.verify.as_mut().unwrap();
                        verify.split_graphs[slot] = Some((key, graph));
                        verify.builds += 1;
                        if std::env::var_os("INKSPREN_TRACE_GRAPHS").is_some() {
                            eprintln!(
                                "\n[inkspren] split W{width} HIP graphs: taps={} sampled={} segments={segments} nodes={nodes} build_ms={:.3} head={}",
                                key.tapped,
                                key.head.sampled(),
                                started.elapsed().as_secs_f64() * 1000.,
                                key.head.label(),
                            );
                        }
                    }
                    Ok(None) => return Err(capture_unavailable(crate::ScheduleError::VerifyGraphUnavailable {
                        source: crate::GpuError::from(crate::ScheduleError::HipGraphCaptureEmpty),
                    }.into())),
                    Err(error) => return Err(capture_unavailable(error)),
                }
            } else {
            let captured = GraphBuilder::capture(&stream, || {
                self.prefill_body(0, width, false, None, None, &[], false)?;
                if key.patch_transaction {
                    self.device.dev().finish_verify_trial(width)?;
                }
                Ok(())
            })
            .and_then(|builder| {
                let nodes = builder.node_count();
                builder
                    .finish((0, MoeArgs::default()), 0, nodes)
                    .map(|graph| (nodes, graph))
            });
            match captured {
                Ok((nodes, graph)) => {
                    let verify = self.device.dev().whole_decode.verify.as_mut().unwrap();
                    verify.graphs[slot] = Some((key, graph));
                    verify.builds += 1;
                    if std::env::var_os("INKSPREN_TRACE_GRAPHS").is_some() {
                        eprintln!(
                            "\n[inkspren] whole W{width} HIP graph: taps={} sampled={} nodes={nodes} build_ms={:.3} head={}",
                            key.tapped,
                            key.head.sampled(),
                            started.elapsed().as_secs_f64() * 1000.,
                            key.head.label(),
                        );
                    }
                }
                Err(error) => {
                    // Nothing of this graph executed: body launches were held
                    // by the (now ended) capture, instantiate precedes launch.
                    return Err(capture_unavailable(error));
                }
            }
            }
        }
        if split {
            let verify = self.device.shard(0).unwrap().whole_decode.verify.as_mut().unwrap();
            let mut graph = verify.split_graphs[slot].take().map(|(_, graph)| graph);
            let replay = self.replay_split_graph(&mut graph);
            let verify = self.device.shard(0).unwrap().whole_decode.verify.as_mut().unwrap();
            verify.split_graphs[slot] = graph.map(|graph| (key, graph));
            if replay.is_ok() {
                verify.replays += 1;
            }
            return replay;
        }
        {
            let verify = self.device.dev().whole_decode.verify.as_mut().unwrap();
            verify.graphs[slot].as_ref().unwrap().1.launch()?;
            verify.replays += 1;
        }
        Ok(())
    }

    // Segmented HIP graph capture for paged (KV4 / auto-sparse / V8-on-spill) trials:
    // captures every non-full-attention segment (embed, SWA layers, MoE/MLP, batched LM head)
    // around the dynamic `paged_attention` calls so only full-attention paging runs eagerly.
    fn verify_paged_graph(&mut self, pos: usize, key: VerifyKey) -> Result<()> {
        let width = key.width;
        assert!((2..=WIDTH).contains(&width));
        let slot = width - 2;
        let stream = self.device.dev().stream.clone();
        stream.context().bind_to_thread()?;
        let metadata: [[u32; 8]; WIDTH] = std::array::from_fn(|i| {
            if i < width {
                step_meta(pos + i, full_tau(self.model, pos + i))
            } else {
                [0; 8]
            }
        });
        let rebuild = {
            let verify = self.device.dev().whole_decode.verify.as_mut().unwrap();
            stream.memcpy_htod(
                metadata[..width].as_flattened(),
                &mut verify.metadata.slice_mut(..width * 8),
            )?;
            self.verify_live = Some(LiveInputs {
                metadata: [driver::address(verify.metadata.device_ptr(&stream).0), 0],
                proposals: [driver::address(verify.proposals.device_ptr(&stream).0); 2],
                table: driver::address(verify.table.device_ptr(&stream).0),
                head: key.head,
                patch_transaction: key.patch_transaction,
            });
            !verify.paged_graphs[slot]
                .as_ref()
                .is_some_and(|(old, _)| *old == key)
        };
        self.verifying = true;
        self.verifier_journals = key.journal;
        self.verifier_prefix = key.journal[0];
        if rebuild {
            let started = Instant::now();
            stream
                .synchronize()
                .map_err(|e| capture_unavailable(e.into()))?;
            let captured = driver::without_capture_waits(&stream, || -> Result<_> {
                driver::begin_graph_capture(&stream)?;
                self.paged_capture = Some(PagedCapture {
                    stream: stream.clone(),
                    segments: Vec::new(),
                    cuts: Vec::new(),
                    total_nodes: 0,
                });
                let body = (|| -> Result<()> {
                    self.prefill_body(0, width, false, None, None, &[], false)?;
                    if key.patch_transaction {
                        self.device.dev().finish_verify_trial(width)?;
                    }
                    Ok(())
                })();
                let tail = driver::end_graph_capture(&stream);
                let mut cap = self.paged_capture.take().unwrap();
                body?;
                let tail_graph = tail?;
                cap.total_nodes += driver::graph_nodes(&stream, tail_graph)?;
                cap.segments
                    .push(GraphBuilder::finish_captured(&stream, tail_graph)?);
                Ok(cap)
            });
            match captured {
                Ok(cap) => {
                    let segs = cap.segments.len();
                    let cuts = cap.cuts.len();
                    let nodes = cap.total_nodes;
                    let verify = self.device.dev().whole_decode.verify.as_mut().unwrap();
                    verify.paged_graphs[slot] = Some((
                        key,
                        PagedVerifyGraph {
                            segments: cap.segments,
                            cuts: cap.cuts,
                        },
                    ));
                    verify.builds += 1;
                    eprintln!(
                        "[inkspren] paged W{width} HIP graph: segments={segs} cuts={cuts} taps={} sampled={} nodes={nodes} build_ms={:.3} head={}",
                        key.tapped,
                        key.head.sampled(),
                        started.elapsed().as_secs_f64() * 1000.,
                        key.head.label(),
                    );
                }
                Err(error) => {
                    return Err(capture_unavailable(error));
                }
            }
        }
        let taken = self
            .device
            .dev()
            .whole_decode
            .verify
            .as_mut()
            .unwrap()
            .paged_graphs[slot]
            .take()
            .unwrap();
        let replay_res = (|| -> Result<()> {
            for (idx, cut) in taken.1.cuts.iter().enumerate() {
                taken.1.segments[idx].launch()?;
                self.weight = cut.weight;
                self.sliding = false;
                self.arena_index = 0;
                self.last_attn_xin = cut.xin;
                if self.device.dev().indexer.is_some() {
                    let (arenas, arena_stride) = self.act_rows(cut.remaining);
                    self.project_indexer_keys(
                        cut.slot,
                        pos,
                        width,
                        arenas,
                        arena_stride,
                        cut.xin[1],
                    )?;
                }
                let base = self.attention_args(
                    pos,
                    Visit {
                        slot: cut.slot,
                        layer: cut.layer,
                    },
                );
                self.paged_attention(cut.slot, base, width, cut.remaining)?;
            }
            taken.1.segments[taken.1.cuts.len()].launch()?;
            Ok(())
        })();
        let verify = self.device.dev().whole_decode.verify.as_mut().unwrap();
        verify.paged_graphs[slot] = Some(taken);
        if replay_res.is_ok() {
            verify.replays += 1;
        }
        replay_res
    }

    fn verify_collect(
        &mut self,
        pos: usize,
        width: usize,
        result: &mut [u32; DETECTOR],
        read_gate: bool,
    ) -> Result<u32> {
        self.device.select(super::OUTPUT_SET);
        let stream = self.device.dev().stream.clone();
        let buffer = &self.device.dev().whole_decode.verify.as_ref().unwrap().receipt;
        let receipt = words(driver::address(buffer.device_ptr(&stream).0));
        self.go(
            KernelId::VerifyCollect,
            &CollectProposal {
                receipt,
                pos: pos as u32,
                width: width as u32,
            },
            (1, 1, 1),
            32,
        )?;
        let buffer = &self.device.dev().whole_decode.verify.as_ref().unwrap().receipt;
        if read_gate {
            let words = stream.clone_dtoh(&buffer.slice(8..RECEIPT_WORDS))?;
            result[8..8 + width].copy_from_slice(&words[..width]);
            Ok(words[DETECTOR - 8])
        } else {
            result[8..8 + width].copy_from_slice(&stream.clone_dtoh(&buffer.slice(8..8 + width))?);
            Ok(width as u32)
        }
    }

    pub(super) fn verify_embed(&mut self, row: usize, live: LiveInputs) -> Result<()> {
        self.weight = EMBED_SET;
        let args = LiveEmbed {
            embed: EmbedArgs {
                emb_lo: 0,
                emb_hi: 0,
                row_bytes: self.model.tok_embd.row_bytes,
                norm_off: self.model.tok_norm,
                out0: Arena::vec(0),
                out1: Arena::vec(0),
                tok_index: row as u32,
                eps: self.model.eps,
            },
            metadata: live.meta_at(0, 0),
            proposals: words(live.proposals[0]),
            table: words(live.table),
        };
        self.go(KernelId::VerifyEmbed, &args, (1, 1, 1), 256)
    }

    fn go_verify<T: Argument>(
        &mut self,
        name: KernelId,
        arg: &T,
        grid: (usize, usize, usize),
        arenas: Range<usize>,
        ring: bool,
    ) -> Result<()> {
        let packed = ArgPack::with_verify(
            arg,
            self.verify_live.unwrap().meta_at(0, self.device.index()),
            ring,
            self.verifier_prefix,
        );
        self.go_packed(name, &packed, grid, 128, arenas, 0)
    }

    pub(super) fn verify_prepare_full(
        &mut self,
        args: &FullAttentionArgs,
        arenas: Range<usize>,
    ) -> Result<()> {
        self.go_verify(
            KernelId::VerifyFullKvPrepare,
            &LiveAttention::from(args),
            (args.tokens as usize, 1, NKV),
            arenas,
            false,
        )
    }

    pub(super) fn verify_attention(
        &mut self,
        positions: Range<usize>,
        visit: Visit,
        arenas: Range<usize>,
        combine: &CombineChunkArgs,
        swa: bool,
        kv_prepared: bool,
    ) -> Result<()> {
        let width = positions.len();
        assert_eq!(positions, 0..width);
        let args = LiveAttention::from(&self.full_attention_args(
            positions,
            visit,
            combine.arena_base,
            combine.arena_stride,
        ));
        let queries = (width, SPLIT_TARGET, NKV);
        if swa {
            let args = LiveSliding {
                chunk: args,
                kv_stage_off: self.ar.act,
            };
            self.go_verify(
                KernelId::VerifySwaKvPrepare,
                &args,
                (width, 1, NKV),
                arenas.clone(),
                true,
            )?;
            self.go_verify(
                KernelId::VerifySwaAttn,
                &args,
                queries,
                arenas.clone(),
                true,
            )?;
            self.go_verify(
                KernelId::VerifySwaKvCommit,
                &args,
                (width, 1, NKV),
                arenas,
                true,
            )
        } else {
            if !kv_prepared {
                self.go_verify(
                    KernelId::VerifyFullKvPrepare,
                    &args,
                    (width, 1, NKV),
                    arenas.clone(),
                    false,
                )?;
            }
            self.go_verify(KernelId::VerifyFullAttn, &args, queries, arenas, false)
        }
    }

    pub(super) fn verify_combine(
        &mut self,
        combine: &CombineChunkArgs,
        tokens: usize,
        arenas: Range<usize>,
        swa: bool,
    ) -> Result<()> {
        let args = LiveCombine {
            part_off: combine.part_off,
            gate_off: combine.gate_off,
            out_off: combine.out_off,
            arena_base: combine.arena_base,
            arena_stride: combine.arena_stride,
        };
        self.go_verify(
            KernelId::VerifyAttnCombine,
            &args,
            (tokens, NH, 1),
            arenas,
            swa,
        )
    }
}

/// Controller for the dense W4 whole-step verify graph. `check` saves the
/// physical undo journal, runs the trial from the producer's device rows and
/// restores the snapshot before propagating any error; `commit` turns the
/// trial into `keep` accepted rows (0 restores).
pub(crate) struct Verify {
    undo: Undo,
        active: Option<Trial>,
    expert_checks: u32,
    /// Packed proposals of the current trial (host copy, mirrored to every shard).
    proposals: [u32; WIDTH],
}

#[derive(Clone, Copy)]
struct Trial {
    pos: usize,
    width: usize,
    pager: TrialPager,
}

#[derive(Clone, Copy)]
enum TrialPager {
    Dense,
    Raw,
    Packed,
    Recent,
}

pub(crate) struct Checked {
    pub receipt: [u32; DETECTOR],
    pub safe_rows: usize,
    head: VerifyHead,
    pub width: usize,
    pub conf: Option<[f32; 7]>,
}

impl Checked {
    pub(crate) fn crossing_offer(&self, keep: usize, next: Option<u32>) -> Option<u32> {
        let offered = self.receipt[7] as usize;
        if keep == self.safe_rows && (1..offered).contains(&keep) {
            next.filter(|&id| id == self.receipt[keep - 1])
        } else {
            None
        }
    }

    pub(crate) fn predict(&self, e: &mut Engine, row: usize, sampler: &mut Sampler) -> Result<u32> {
        assert!(row < self.safe_rows);
        match self.head {
            VerifyHead::Greedy | VerifyHead::GreedyBatch(_) => Ok(self.receipt[8 + row]),
            VerifyHead::SampledBatch(logits) => e.sample_at(sampler, logits.at(row)),
            VerifyHead::Sampled => {
                // The tapped trunk left the normalized inputs in their reverse
                // chronological rows. Project only the row the walk reached.
                let ar = e.arena;
                let row = self.width - 1 - row;
                let mut step = Step::new(&e.model, &mut e.device, e.split.as_mut(), &e.cache, ar, e.prefill);
                step.weight = super::OUTPUT_SET;
                step.device.select(super::OUTPUT_SET);
                step.device.dev().bind(step.model, step.weight)?;
                step.project_mixed_head(ar.rows(row..row + 1).start as u32 + ar.fout)?;
                e.sample(sampler)
            }
        }
    }

    pub(crate) fn diag_finish_step(&self, e: &mut Engine, eos: u32) -> Result<()> {
        // The diagnostic reads the head's arena rows on the single device.
        if e.split.is_some() {
            return Ok(());
        }
        if !e.device.loop_diag.as_ref().is_some_and(|d| d.is_active()) {
            return Ok(());
        }
        let ar = e.arena;
        let phys_row = self.width - 1;
        let fout_off = ar.rows(phys_row..phys_row + 1).start + ar.fout as usize;
        let logits_off = match self.head {
            VerifyHead::SampledBatch(logits) | VerifyHead::GreedyBatch(logits) => {
                logits.at(0) as usize
            }
            VerifyHead::Greedy | VerifyHead::Sampled => {
                let mut step = Step::new(&e.model, &mut e.device, e.split.as_mut(), &e.cache, ar, e.prefill);
                step.weight = super::OUTPUT_SET;
                step.device.dev().bind(step.model, step.weight)?;
                step.project_mixed_head(fout_off as u32)?;
                ar.logits as usize
            }
        };
        if let Some(mut diag) = e.device.loop_diag.take() {
            let res = diag.finish_step(
                &e.device.stream,
                e.device.active_act(),
                fout_off,
                logits_off,
                e.model.n_vocab,
                e.model.softcap,
                eos,
            );
            e.device.loop_diag = Some(diag);
            if let Some((entropy, margin, max_cos_hist, far_pages)) = res? {
                if let Some(sel) = e
                    .pager
                    .as_mut()
                    .and_then(|p| p.wht.as_mut())
                    .and_then(|w| w.selection.as_mut())
                {
                    sel.update_adaptive_top(entropy, margin, max_cos_hist, far_pages);
                }
            }
        }
        Ok(())
    }

    pub(crate) fn verify_draft(
        &self,
        e: &mut Engine,
        row: usize,
        draft_tok: u32,
        draft_dist: &[(u32, f32)],
        sampler: &mut Sampler,
    ) -> Result<std::result::Result<(), u32>> {
        assert!(row < self.safe_rows);
        match self.head {
            VerifyHead::Greedy | VerifyHead::GreedyBatch(_) => {
                let target = self.receipt[8 + row];
                Ok(if target == draft_tok { Ok(()) } else { Err(target) })
            }
            VerifyHead::SampledBatch(logits) => {
                e.verify_draft_at(sampler, logits.at(row), draft_tok, draft_dist)
            }
            VerifyHead::Sampled => {
                let ar = e.arena;
                let row = self.width - 1 - row;
                let mut step = Step::new(&e.model, &mut e.device, e.split.as_mut(), &e.cache, ar, e.prefill);
                step.weight = super::OUTPUT_SET;
                step.device.select(super::OUTPUT_SET);
                step.device.dev().bind(step.model, step.weight)?;
                step.project_mixed_head(ar.rows(row..row + 1).start as u32 + ar.fout)?;
                e.verify_draft_at(sampler, ar.logits, draft_tok, draft_dist)
            }
        }
    }
}

impl Verify {
    pub(crate) fn new(e: &mut Engine) -> Result<Self> {
        // A captured graph bakes the journal row0 pointer of the Verify that
        // captured it; drop a possibly-stale executable before allocating a
        // fresh journal. `release_verify` remains the controller's orderly path.
        e.device.drop_verify_graph()?;
        e.device.load_speculation(e.cache.encoding())?;
        let encoding = e.cache.encoding();
        e.device.load_verify_graph(&e.model, WIDTH, encoding, true)?;
        // A split's head shard runs the verifier's pack, head and trial kernels too.
        let split = e.split.is_some();
        let tail = match e.split.as_mut() {
            Some(split) => &mut split.device,
            None => &mut e.device,
        };
        tail.load_speculation(encoding)?;
        tail.load_verify_graph(&e.model, WIDTH, encoding, !split)?;
        let cs_words = e.device.speculation_cs().len();
        let undo = Undo::new(e, &e.cache, cs_words)?;
        Ok(Self {
            undo,
            active: None,
            expert_checks: 0,
            proposals: [0; WIDTH],
        })
    }

    #[cfg(feature = "serve")]
    pub(crate) fn for_sequence(e: &Engine, cache: &super::super::Geometry) -> Result<Self> {
        Ok(Self {
            undo: Undo::new(e, cache, e.device.sequence_cs_bytes() / size_of::<f32>())?,
            active: None,
            expert_checks: 0,
            proposals: [0; WIDTH],
        })
    }

    #[cfg(feature = "serve")]
    pub(crate) fn sequence_bytes(e: &Engine) -> usize {
        let [swa, full] = e.cache.prefix_planes(0, 0);
        let vector = e.cache.encoding().vector_words();
        let cs = e.device.sequence_cs_bytes();
        (swa.heads + full.heads) * WIDTH * vector * size_of::<u16>()
            + cs
            + (cs / 3) * JOURNAL_SLOTS
            + (WIDTH + 1) * size_of::<i32>()
    }

    #[cfg(test)]
    pub(crate) fn check(
        &mut self,
        e: &mut Engine,
        pos: usize,
        root: u32,
        eos: u32,
        rows: NonNull<i32>,
        sampled: bool,
    ) -> Result<Checked> {
        self.check_width_with_conf(e, pos, root, eos, rows, None, sampled, WIDTH, |valid, _| valid)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn check_width_with_conf(
        &mut self,
        e: &mut Engine,
        pos: usize,
        root: u32,
        eos: u32,
        rows: NonNull<i32>,
        conf: Option<NonNull<f32>>,
        sampled: bool,
        limit: usize,
        choose_width: impl FnOnce(usize, Option<[f32; 7]>) -> usize,
    ) -> Result<Checked> {
        assert!(self.active.is_none() && (1..=WIDTH).contains(&limit));
        e.check_position(pos + limit)?;
        e.prepare_range(pos, pos + limit)?;
        #[cfg(all(feature = "rocm", feature = "iq3"))]
        crate::draft::step_trace::mark("prep");
        let limit = if e.pager.as_ref().is_some_and(|p| p.wht.is_some()) {
            // Keep the selected far set identical to the row's own causal set.
            // The next trial may start at that far frontier; it need not be scalar.
            packed_width(pos, limit)
        } else {
            limit
        };
        e.reserve_token_tape(pos + limit)?;
        let arena = e.device.prefill_geometry(e.arena, e.prefill_width).0;
        let (mut receipt, parsed_conf, proposals) =
            Step::new(&e.model, &mut e.device, e.split.as_mut(), &e.cache, arena, e.prefill)
                .verify_proposals(rows, conf, root, eos, limit)?;
        self.proposals = proposals;
        #[cfg(all(feature = "rocm", feature = "iq3"))]
        crate::draft::step_trace::mark("pack_wait");
        let valid_cap = receipt[7] as usize;
        assert!((1..=limit).contains(&valid_cap));
        let width = choose_width(valid_cap, parsed_conf).clamp(1, valid_cap);
        receipt[7] = width as u32;
        let pager_kind = if let Some(pager) = e.pager.as_mut() {
            let overhead = pager.allocated_workspace().0;
            if let Some(pool) = &mut pager.wht {
                let slots = (0..crate::model::N_SLOT).filter(|&slot| e.cache.is_full(slot));
                if pool.recent.is_some() {
                    for slot in slots {
                        let (k, v, cap) = e.cache.slot(slot);
                        pool.import_until(
                            &e.device,
                            overhead,
                            slot,
                            [k as usize, v as usize, cap as usize],
                            pos,
                            e.cache.encoding(),
                            false,
                        )?;
                    }
                    TrialPager::Recent
                } else {
                    pool.begin_trial(&e.device, overhead, slots, pos, width)?;
                    TrialPager::Packed
                }
            } else {
                pager.begin_trial(&e.device, pos, width)?;
                TrialPager::Raw
            }
        } else {
            TrialPager::Dense
        };
        let trial = Trial {
            pos,
            width,
            pager: pager_kind,
        };
        if let Err(error) = self.undo.save(e, trial) {
            Self::finish_pager(e, trial, 0)?;
            return Err(error);
        }
        self.active = Some(trial);
        #[cfg(all(feature = "rocm", feature = "iq3"))]
        crate::draft::step_trace::mark("save");
        match self.trial(e, root, sampled, &mut receipt) {
            Ok((head, gate)) => {
                let safe_rows = gate as usize;
                assert!(safe_rows <= width);
                Ok(Checked {
                    receipt,
                    head,
                    width,
                    safe_rows,
                    conf: parsed_conf,
                })
            }
            Err(error) => {
                self.commit(e, pos, 0)?;
                Err(error)
            }
        }
    }

    fn finish_pager(e: &mut Engine, trial: Trial, keep: usize) -> Result<()> {
        match trial.pager {
            TrialPager::Raw => e.pager.as_mut().unwrap().commit_trial(&e.device, keep),
            TrialPager::Packed => {
                e.pager
                    .as_mut()
                    .unwrap()
                    .wht
                    .as_mut()
                    .unwrap()
                    .finish_trial(keep);
                Ok(())
            }
            TrialPager::Dense | TrialPager::Recent => Ok(()),
        }
    }

    pub(crate) fn commit_selected(
        &mut self,
        e: &mut Engine,
        pos: usize,
        keep: usize,
        correction: Option<u32>,
    ) -> Result<()> {
        self.commit(e, pos, keep)?;
            if keep != 0 {
            e.each_shard(|device| {
                if device.implants.has_verify_transaction() {
                    return device.publish_verify_trial(keep);
                }
                Ok(())
            })?;
        }
        if let Some(id) = correction {
            e.set_tokens(pos + keep, &[id])?;
        }
        Ok(())
    }

    pub(crate) fn commit(&mut self, e: &mut Engine, pos: usize, keep: usize) -> Result<()> {
        let trial = self.active.take().expect("unchecked verifier commit");
        assert_eq!(trial.pos, pos);
        assert!(keep <= trial.width);
        if let Err(error) = Self::finish_pager(e, trial, keep) {
            Self::finish_pager(e, trial, 0)?;
            self.undo.restore(e, trial, 0)?;
            return Err(error);
        }
        if keep < trial.width {
            self.undo.restore(e, trial, keep)?;
        }
        #[cfg(all(feature = "rocm", feature = "iq3"))]
        crate::draft::step_trace::mark("restore");
        Ok(())
    }

    fn trial(
        &mut self,
        e: &mut Engine,
        root: u32,
        sampled: bool,
        receipt: &mut [u32; DETECTOR],
    ) -> Result<(VerifyHead, u32)> {
        let Trial { pos, width, pager } = self.active.unwrap();
        let journal = self.undo.journal(e)?;
        let arena = e.device.prefill_geometry(e.arena, e.prefill_width).0;
        let tapped = e.device.draft_capacity().is_some();
        let patch_transaction = e.device.implants.has_verify_transaction();
        let can_graph = (2..=WIDTH).contains(&width)
            && pos % EXT + width <= e.cache.capacities_now()[0]
            && e.device.can_capture_whole_decode()
            && e.tail_ref().can_capture_whole_decode();
        let dense_graph = can_graph && matches!(pager, TrialPager::Dense);
        let paged_graph = can_graph && !matches!(pager, TrialPager::Dense);
        let key = VerifyKey {
            journal,
            width,
            tapped,
            head: VerifyHead::new(sampled, None),
            patch_transaction,
        };
        assert!(!sampled || tapped);
        if dense_graph || paged_graph {
            let mut step = Step::new(&e.model, &mut e.device, e.split.as_mut(), &e.cache, arena, e.prefill);
            if paged_graph {
                step.use_pager(e.pager.as_mut());
            }
            if tapped {
                step.enable_draft_taps(width);
            }
            let head = VerifyHead::new(sampled, step.verify_head_scratch(width));
            let res = if dense_graph {
                step.verify_graph(pos, VerifyKey { head, ..key }, &self.proposals[..width])
            } else {
                step.verify_paged_graph(pos, VerifyKey { head, ..key })
            };
            match res {
                Ok(()) => {
                    let pending = step.split_cutoff_start(width, key.patch_transaction)?;
                    #[cfg(all(feature = "rocm", feature = "iq3"))]
                    crate::draft::step_trace::mark("verify");
                    let read_gate = step.device.dev_ref().implants.can_cut_verify();
                    let gate = if !sampled {
                        step.verify_collect(pos, width, receipt, read_gate)?
                    } else if read_gate {
                        step.device.select(super::OUTPUT_SET);
                        let buffer = &step.device.dev_ref().whole_decode.verify.as_ref().unwrap().receipt;
                        step.device.dev_ref().stream.clone().clone_dtoh(&buffer.slice(DETECTOR..DETECTOR + 1))?[0]
                    } else {
                        width as u32
                    };
                    #[cfg(all(feature = "rocm", feature = "iq3"))]
                    crate::draft::step_trace::mark("collect");
                    let gate = step.split_cutoff_finish(gate, pending)?;
                    self.expert_checks = self.expert_checks.wrapping_add(1);
                    if self.expert_checks == 1 || self.expert_checks.is_multiple_of(16) {
                        step.device.dev().check_experts()?;
                    }
                    #[cfg(all(feature = "rocm", feature = "iq3"))]
                    crate::draft::step_trace::mark("cutoff");
                    return Ok((head, gate));
                }
                Err(error) if error.is_verify_graph_unavailable() => {
                    step.device.shard(0).unwrap().stream.synchronize()?;
                    if step.device.is_split() {
                        step.device.shard(1).unwrap().stream.synchronize()?;
                    }
                }
                Err(error) => return Err(error),
            }
        }
        let mut step = Step::new(&e.model, &mut e.device, e.split.as_mut(), &e.cache, arena, e.prefill);
        step.use_pager(e.pager.as_mut());
        if tapped {
            step.enable_draft_taps(width);
        }
        let mut ids = [root; WIDTH];
        ids[1..width].copy_from_slice(&receipt[..width - 1]);
        step.verify_eager(pos, &ids[..width], key)?;
        #[cfg(all(feature = "rocm", feature = "iq3"))]
        crate::draft::step_trace::mark("verify_eager");
        let read_gate = step.device.tail_ref().implants.can_cut_verify();
        let gate = if !sampled {
            step.verify_collect(pos, width, receipt, read_gate)?
        } else if read_gate {
            step.device.select(super::OUTPUT_SET);
            let buffer = &step.device.dev_ref().whole_decode.verify.as_ref().unwrap().receipt;
            step.device.dev_ref().stream.clone().clone_dtoh(&buffer.slice(DETECTOR..DETECTOR + 1))?[0]
        } else {
            width as u32
        };
        #[cfg(all(feature = "rocm", feature = "iq3"))]
        crate::draft::step_trace::mark("collect");
        let gate = step.split_cutoff(gate, width, key.patch_transaction)?;
        self.expert_checks = self.expert_checks.wrapping_add(1);
        if self.expert_checks == 1 || self.expert_checks.is_multiple_of(16) {
            step.device.dev().check_experts()?;
        }
        #[cfg(all(feature = "rocm", feature = "iq3"))]
        crate::draft::step_trace::mark("cutoff");
        Ok((key.head, gate))
    }
}

// Only the physical rows touched by <=WIDTH inputs and the fixed conv/tape state, one
// journal per shard: each saves the KV, conv state and token tape that shard owns.
struct Undo {
    shards: Vec<UndoShard>,
}

/// KV planes, capacities and vector words a trial's undo copies are shaped by.
type UndoShape = ([crate::cache::PrefixPlane; 2], [usize; 2], usize);

fn undo_shape(cache: &Geometry) -> UndoShape {
    (cache.prefix_planes(0, 0), cache.capacities_now(), cache.encoding().vector_words())
}

#[allow(dead_code)]
struct UndoShard {
    swa: driver::Buffer<u16>,
    full: driver::Buffer<u16>,
    cs: driver::Buffer<f32>,
    toks: driver::Buffer<i32>,
    row0: driver::Buffer<f32>,
}

impl Undo {
    fn new(e: &Engine, cache: &super::super::Geometry, cs_words: usize) -> Result<Self> {
        let [swa, full] = cache.prefix_planes(0, 0);
        let vector = cache.encoding().vector_words();
        let mut shards = Vec::new();
        for index in 0..2 {
            let Some(device) = e.shard_ref(index) else {
                break;
            };
            let stream = &device.stream;
            shards.push(UndoShard {
                swa: stream.alloc_zeros(swa.heads * WIDTH * vector)?,
                full: stream.alloc_zeros(full.heads * WIDTH * vector)?,
                cs: stream.alloc_zeros(cs_words)?,
                row0: stream.alloc_zeros((cs_words / 3) * JOURNAL_SLOTS)?,
                toks: stream.alloc_zeros(WIDTH + 1)?,
            });
        }
        Ok(Self { shards })
    }

    /// Per shard, the `[row0 lo, row0 hi, 0]` conv journal prefix its trial kernels take.
    fn journal(&self, e: &Engine) -> Result<[[u32; 3]; 2]> {
        let mut journal = [[0; 3]; 2];
        for (index, shard) in self.shards.iter().enumerate() {
            let stream = e.shard_ref(index).expect("journal shard").stream.clone();
            let (ptr, _read) = shard.row0.device_ptr(&stream);
            let [lo, hi] = pointer_words(ptr as u64);
            journal[index] = [lo, hi, 0];
        }
        Ok(journal)
    }

    fn save(&mut self, e: &mut Engine, trial: Trial) -> Result<()> {
        let shape = undo_shape(&e.cache);
        for index in 0..self.shards.len() {
            let device = e.shard_mut(index).expect("undo shard");
            self.shards[index].save(device, &shape, trial)?;
        }
        Ok(())
    }

    fn restore(&self, e: &mut Engine, trial: Trial, keep: usize) -> Result<()> {
        let shape = undo_shape(&e.cache);
        for index in 0..self.shards.len() {
            let device = e.shard_mut(index).expect("undo shard");
            self.shards[index].restore(device, &shape, trial, keep)?;
        }
        Ok(())
    }
}

impl UndoShard {
    fn save(&mut self, device: &mut Device, (planes, caps, vector): &UndoShape, trial: Trial) -> Result<()> {
        let Trial { pos, width, pager } = trial;
        let dense = matches!(pager, TrialPager::Dense | TrialPager::Recent);
        for index in 0..if dense { 2 } else { 1 } {
            for (physical, relative, count) in physical_window(pos, 0..width, caps[index]) {
                let (src_ptr, dst_ptr) = {
                    let stream = &device.stream;
                    let source = if index == 0 {
                        device.swa.buffer()
                    } else {
                        device.full.buffer()
                    };
                    let saved = if index == 0 { &mut self.swa } else { &mut self.full };
                    let src_at = physical * vector;
                    let dst_at = relative * vector;
                    let copy_width = count * vector;
                    assert!(src_at + (planes[index].heads - 1) * planes[index].pitch + copy_width <= source.len());
                    assert!(dst_at + (planes[index].heads - 1) * (WIDTH * vector) + copy_width <= saved.len());
                    let (src, _read) = source.device_ptr(stream);
                    let (dst, _write) = saved.device_ptr_mut(stream);
                    (
                        driver::address(src) + (src_at * 2) as u64,
                        driver::address(dst) + (dst_at * 2) as u64,
                    )
                };
                pitched_kernel(
                    device,
                    src_ptr,
                    planes[index].pitch,
                    dst_ptr,
                    WIDTH * vector,
                    count * vector,
                    planes[index].heads,
                )?;
            }
        }
        let stream = device.stream.clone();
        stream.memcpy_dtod(
            &device.toks.slice(pos..=pos + width),
            &mut self.toks.slice_mut(..=width),
        )?;
        let stream = stream.clone();
        stream.memcpy_dtod(device.speculation_cs(), &mut self.cs)?;
        Ok(())
    }

    fn restore(&self, device: &mut Device, (planes, caps, vector): &UndoShape, trial: Trial, keep: usize) -> Result<()> {
        let Trial { pos, width, pager } = trial;
        if keep == 0 {
            let stream = device.stream.clone();
            stream.memcpy_dtod(&self.cs, device.speculation_cs())?;
        } else {
            self.restore_conv(device, width, keep)?;
        }
        let dense = matches!(pager, TrialPager::Dense | TrialPager::Recent);
        for index in 0..if dense { 2 } else { 1 } {
            for (physical, relative, count) in physical_window(pos, keep..width, caps[index]) {
                let (src_ptr, dst_ptr) = {
                    let stream = &device.stream;
                    let saved = if index == 0 { &self.swa } else { &self.full };
                    let target = if index == 0 {
                        device.swa.buffer_mut()
                    } else {
                        device.full.buffer_mut()
                    };
                    let src_at = relative * vector;
                    let dst_at = physical * vector;
                    let copy_width = count * vector;
                    assert!(src_at + (planes[index].heads - 1) * (WIDTH * vector) + copy_width <= saved.len());
                    assert!(dst_at + (planes[index].heads - 1) * planes[index].pitch + copy_width <= target.len());
                    let (src, _read) = saved.device_ptr(stream);
                    let (dst, _write) = target.device_ptr_mut(stream);
                    (
                        driver::address(src) + (src_at * 2) as u64,
                        driver::address(dst) + (dst_at * 2) as u64,
                    )
                };
                pitched_kernel(
                    device,
                    src_ptr,
                    WIDTH * vector,
                    dst_ptr,
                    planes[index].pitch,
                    count * vector,
                    planes[index].heads,
                )?;
            }
        }
        let stream = &device.stream;
        // Keep the accepted input IDs and the one pending correction slot.
        // All subsequent work runs on this same stream, so no host synchronize is needed here.
        let first = if keep == 0 { 0 } else { keep + 1 };
        stream.memcpy_dtod(
            &self.toks.slice(first..=width),
            &mut device.toks.slice_mut(pos + first..=pos + width),
        )?;
        Ok(())
    }

    fn restore_conv(&self, device: &mut Device, rows: usize, keep: usize) -> Result<()> {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct Restore([u32; 4]);
        unsafe impl Argument for Restore {}
        assert!((1..rows).contains(&keep));
        let stream = device.stream.clone();
        let channels = self.cs.len() / 3;
        let (original, _read) = self.cs.device_ptr(&stream);
        let (row0, _journal) = self.row0.device_ptr(&stream);
        let [o_lo, o_hi] = pointer_words(original as u64);
        let [j_lo, j_hi] = pointer_words(row0 as u64);
        let args = ArgPack::with_prefix(
            &Restore([channels as u32, o_lo, o_hi, rows as u32]),
            [j_lo, j_hi, keep as u32],
        );
        device.dispatch(
            KernelId::CommitConvPrefix,
            &args,
            LaunchConfig {
                grid_dim: (channels.div_ceil(256) as u32, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            },
            device.housekeeping_weight(),
            false,
            0..1,
        )?;
        Ok(())
    }
}

// An armed readout decides its field on the row the accept walk reaches, and the
// publication lands after the trial commits. Rows computed past that row never
// saw the published verdict, so an armed window only ever offers its root row.

fn packed_width(pos: usize, limit: usize) -> usize {
    use crate::cache::pager::wht::{far_pages, PAGE_ROWS};
    let next = EXT + (far_pages(pos) + 1) * PAGE_ROWS - 1;
    limit.min(next - pos)
}

#[test]
fn trial_cuts_at_exact_sparse_frontier_not_at_swa_wrap() {
    assert_eq!(packed_width(EXT - 2, WIDTH), WIDTH);
    assert_eq!(packed_width(EXT + 3 * 128 - 3, WIDTH), 2);
    assert_eq!(packed_width(EXT + 3 * 128 - 2, WIDTH), 1);
    assert_eq!(packed_width(EXT + 3 * 128 - 1, WIDTH), WIDTH);
}

fn physical_window(
    pos: usize,
    rows: Range<usize>,
    cap: usize,
) -> impl Iterator<Item = (usize, usize, usize)> {
    let physical = (pos + rows.start) % cap;
    let first = rows.len().min(cap - physical);
    [
        (physical, rows.start, first),
        (0, rows.start + first, rows.len() - first),
    ]
    .into_iter()
    .filter(|&(_, _, count)| count != 0)
}

#[test]
fn undo_rows_wrap_after_the_accepted_prefix() {
    assert_eq!(
        physical_window(1022, 0..4, 1024).collect::<Vec<_>>(),
        [(1022, 0, 2), (0, 2, 2)]
    );
    assert_eq!(
        physical_window(1022, 1..4, 1024).collect::<Vec<_>>(),
        [(1023, 1, 1), (0, 2, 2)]
    );
    assert_eq!(
        physical_window(1022, 2..4, 1024).collect::<Vec<_>>(),
        [(0, 2, 2)]
    );
}

fn pitched_kernel(
    device: &mut Device,
    src_addr: u64,
    src_pitch: usize,
    dst_addr: u64,
    dst_pitch: usize,
    width: usize,
    planes: usize,
) -> Result<()> {
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Copy2dU16Args {
        src_lo: u32,
        src_hi: u32,
        dst_lo: u32,
        dst_hi: u32,
        src_pitch: u32,
        dst_pitch: u32,
        width: u32,
        planes: u32,
    }
    unsafe impl Argument for Copy2dU16Args {}
    let [src_lo, src_hi] = pointer_words(src_addr);
    let [dst_lo, dst_hi] = pointer_words(dst_addr);
    let args = ArgPack::new(&[Copy2dU16Args {
        src_lo,
        src_hi,
        dst_lo,
        dst_hi,
        src_pitch: src_pitch as u32,
        dst_pitch: dst_pitch as u32,
        width: width as u32,
        planes: planes as u32,
    }]);
    device.dispatch(
        KernelId::Copy2dU16,
        &args,
        LaunchConfig {
            grid_dim: (planes as u32, 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        },
        device.housekeeping_weight(),
        false,
        0..1,
    )
}

#[cfg(test)]
#[test]
fn q5_logits_fit_between_live_rows_and_the_tail() {
    let stride = 131_072;
    let rows = 201_024;
    for w in 2..=WIDTH {
        let extra = stride * WIDTH as u32;
        let end = extra + rows * (w as u32 - 1);
        assert_eq!(q5_extra_logits(stride, rows, end, w), Some(extra));
        assert_eq!(q5_extra_logits(stride, rows, end - 1, w), None);
        assert_eq!(q5_extra_logits(u32::MAX, rows, u32::MAX, w), None);
        let logits = HeadLogits { first: end, extra, rows, width: w };
        for row in 0..w {
            let expected = if row + 1 == w {
                end
            } else {
                extra + (w - 2 - row) as u32 * rows
            };
            assert_eq!(logits.at(row), expected);
        }
    }
    assert!(matches!(VerifyHead::new(true, None), VerifyHead::Sampled));
    assert!(matches!(VerifyHead::new(false, None), VerifyHead::Greedy));
}

#[cfg(test)]
#[test]
#[ignore = "requires a gfx1201 GPU and INK_TEST_IQ3_MODEL"]
fn sampled_w4_head_matches_scalar_bits_and_continuation() -> std::result::Result<(), Box<dyn std::error::Error>> {
    use inkspren_core::runtime::InferenceSession;
    use crate::{fresh_session, reload, Guidance, Profile, SessionKind, Tokenizer};

    let mut e = Engine::load_with_prefill(
        &std::env::var("INK_TEST_IQ3_MODEL")?,
        4096,
        0,
        SessionKind::Messages,
        Guidance::Hidden,
        Profile::Fast,
        reload::Placement::Untracked,
    )?;
    e.device.whole_decode.enabled = true;
    let mut verify = Verify::new(&mut e)?;
    e.device.attach_draft_taps(64, 0, Box::new(|_, _, _, _| Ok(())))?;
    let eos = Tokenizer::load(&e.model.g).eos;
    let mut session = fresh_session(&mut e, eos);
    session.prefill(&[100, 101, 102, 103, 104, 105, 106, 107], true)?;
    let pos = session.pos;
    let e = session.engine;
    let seed = e.device.capture_prefix_state(&e.cache, pos)?;
    let stream = e.device.stream.clone();
    let proposals = stream.clone_htod(&[108, 109, 110, 111, 112, 113, 114])?;
    let (ptr, _read) = proposals.device_ptr(&stream);
    let rows = NonNull::new(ptr.cast::<i32>()).unwrap();
    let selected = verify.check(e, pos, 99, eos, rows, true)?;
    assert_eq!(selected.receipt[7], WIDTH as u32);
    let VerifyHead::SampledBatch(logits) = selected.head else {
        panic!("stock native IQ3 should qualify for the W4 head");
    };
    for row in (0..WIDTH).rev() {
        let mut src = e.arena;
        src.logits = logits.at(row);
        let batch = e.device.read_logits(src, e.model.n_vocab)?;
        let ar = e.arena;
        let physical = physical_row(row, WIDTH);
        let mut step = Step::new(&e.model, &mut e.device, e.split.as_mut(), &e.cache, ar, e.prefill);
        step.weight = super::OUTPUT_SET;
        step.device.dev().bind(step.model, step.weight)?;
        step.project_mixed_head(ar.rows(physical..physical + 1).start as u32 + ar.fout)?;
        let scalar = e.logits()?;
        assert!(batch.iter().zip(&scalar).all(|(a, b)| a.to_bits() == b.to_bits()),
                "W4 projection changed f32 logits at row {row}");
    }

    // Replaying refreshes row zero, whose normal tail the scalar reads borrowed.
    verify.commit(e, pos, 0)?;
    let selected = verify.check(e, pos, 99, eos, rows, true)?;
    let mut batch = Sampler::new(0.81, 64, 0.9, e.model.softcap, 71);
    let mut scalar = Sampler::new(0.81, 64, 0.9, e.model.softcap, 71);
    let expected = selected.predict(e, 0, &mut batch)?;
    verify.commit_selected(e, pos, 1, Some(expected))?;
    let state = e.device.capture_prefix_state(&e.cache, pos + 1)?;
    let graphs = e.device.whole_decode.verify.as_ref().unwrap();
    assert_eq!((graphs.builds, graphs.replays), (1, 2));

    e.device.restore_prefix_state(&e.cache, &seed)?;
    e.device.release_verify()?;
    drop(verify);
    let mut verify = Verify::new(e)?;
    let mut lazy = verify.check(e, pos, 99, eos, rows, true)?;
    lazy.head = VerifyHead::Sampled;
    let actual = lazy.predict(e, 0, &mut scalar)?;
    assert_eq!(actual, expected);
    let resume = |rng| {
        let mut sampler = Sampler::new(1.0, 8, 1.0, 0.0, 0);
        sampler.set_rng(rng);
        std::array::from_fn::<_, 32, _>(|_| sampler.sample(&[1.0; 8]))
    };
    assert_eq!(resume(batch.rng()), resume(scalar.rng()));
    verify.commit_selected(e, pos, 1, Some(actual))?;
    let continuation = e.device.capture_prefix_state(&e.cache, pos + 1)?;
    assert!(state.exact_words(&continuation));
    let graphs = e.device.whole_decode.verify.as_ref().unwrap();
    assert_eq!((graphs.builds, graphs.replays), (1, 1));
    e.device.release_verify()?;
    e.device.remove_draft_taps()?;
    Ok(())
}

#[cfg(test)]
mod stock_cut_tests {
    use super::*;

    #[test]
    fn only_the_reached_crossing_offer_requires_scalar() {
        for safe_rows in 1..WIDTH {
            let mut receipt = [0; DETECTOR];
            receipt[..7].copy_from_slice(&[11, 12, 13, 14, 15, 16, 17]);
            receipt[7] = WIDTH as u32;
            let mut checked = Checked {
                head: VerifyHead::Greedy,
                receipt,
                safe_rows,
                width: WIDTH,
                conf: None,
            };
            let cut = Some(checked.receipt[safe_rows - 1]);
            assert_eq!(checked.crossing_offer(safe_rows, cut), cut);
            assert_eq!(checked.crossing_offer(safe_rows - 1, cut), None);
            assert_eq!(checked.crossing_offer(safe_rows, Some(18)), None);
            assert_eq!(checked.crossing_offer(safe_rows, None), None);
            checked.receipt[7] = safe_rows as u32;
            assert_eq!(checked.crossing_offer(safe_rows, cut), None);
        }
    }
}

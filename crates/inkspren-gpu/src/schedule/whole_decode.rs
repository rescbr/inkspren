use super::{full_tau, split_work, ArgmaxArgs, Argument, AttnArgs, CombineArgs, GraphBuilder,
    Arena, Blocks, KernelId, MoeArgs, Result, Step, Visit, E, EXT, NH, NKV, OUTPUT_SET, SPLIT_TARGET};
use std::ops::Range;

#[repr(C)]
#[derive(Clone, Copy)]
struct LiveAttention {
    attn: AttnArgs,
    meta: [u32; 2],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct LiveCombine {
    combine: CombineArgs,
    ring: u32,
    meta: [u32; 2],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct LiveArgmax {
    argmax: ArgmaxArgs,
    meta: [u32; 2],
}

// Repr(C), only initialized 32-bit POD fields.
unsafe impl Argument for LiveAttention {}
unsafe impl Argument for LiveCombine {}
unsafe impl Argument for LiveArgmax {}
const _: () = assert!(size_of::<LiveAttention>() == 144);
const _: () = assert!(size_of::<LiveCombine>() == 28);
const _: () = assert!(size_of::<LiveArgmax>() == 40);

#[repr(C)]
#[derive(Clone, Copy)]
struct DraftTapArgs {
    src: u32,
    stride: u32,
    rows: u32,
    tap: u32,
    dst: [u32; 2],
}
unsafe impl Argument for DraftTapArgs {}
const _: () = assert!(size_of::<DraftTapArgs>() == 24);

pub(super) fn step_meta(pos: usize, tau: f32) -> [u32; 8] {
    let split = |keys| {
        let (span, count) = split_work(keys);
        [keys as u32, span as u32, count as u32]
    };
    let [keys, span, count] = split(pos + 1);
    let [swa_keys, swa_span, swa_count] = split((pos + 1).min(EXT));
    [pos as u32, tau.to_bits(), keys, span, count, swa_keys, swa_span, swa_count]
}

use super::split::{Crossing, SegmentCapture};
    use crate::device::whole_decode::{SegmentGraph, split_slot};
impl Step<'_> {
    pub(super) fn can_capture_whole(&self) -> bool {
        self.prefill.is_fast()
            && self.pager.is_none()
            && self.device.can_capture_whole()
    }

    /// Captures `body` (one split forward starting on shard 0) as a `SegmentGraph`: stream
    /// capture moves from shard to shard at the recorded boundaries (`enter_shard`). On failure
    /// both streams are drained, the partial capture is discarded and whole-step graphs stay
    /// disabled on both shards; returns `None`. Ends with the thread bound to the last shard.
    pub(super) fn capture_split(
        &mut self,
        body: impl FnOnce(&mut Self) -> Result<()>,
    ) -> Result<Option<SegmentGraph>> {
        let [first, second] =
            [0, 1].map(|shard| self.device.shard_ref(shard).expect("split shard").stream.clone());
        let captured = crate::driver::without_capture_waits(&first, || {
            crate::driver::without_capture_waits(&second, || -> Result<_> {
                crate::driver::begin_graph_capture(&first)?;
                self.split_capture = Some(SegmentCapture {
                    current: first.clone(),
                    segments: Vec::new(),
                    cuts: Vec::new(),
                    total_nodes: 0,
                });
                let ran = body(self);
                let capture = self.split_capture.take().unwrap();
                if let Err(error) = ran {
                    // Leave capture mode before anything else touches the stream.
                    let _ = crate::driver::end_graph_capture(&capture.current);
                    return Err(error);
                }
                let capture = capture.finish()?;
                debug_assert_eq!(capture.segments.len(), capture.cuts.len() + 1);
                Ok(SegmentGraph { segments: capture.segments, cuts: capture.cuts })
            })
        });
        match captured {
            Ok(graph) => Ok(Some(graph)),
            Err(error) => {
                self.disable_whole_split()?;
                eprintln!("[inkspren] split capture failed, whole B1 disabled: {error}");
                Ok(None)
            }
        }
    }

    /// Drains both shards and retires every captured whole-step graph on them.
    fn disable_whole_split(&mut self) -> Result<()> {
        for shard in 0..2 {
            if let Some(device) = self.device.shard(shard) {
                device.stream.synchronize()?;
                device.whole_decode.drop_graphs();
                device.whole_decode.enabled = false;
            }
        }
        Ok(())
    }

    /// Replays a captured split forward (segment, crossing, segment ... on the two shard
    /// streams); the graph leaves its slot for the replay and returns afterwards. Leaves
    /// shard 1 (the head) selected.
    pub(super) fn replay_split_graph(&mut self, graph: &mut Option<SegmentGraph>) -> Result<()> {
        let taken = graph.take().expect("captured split graph");
        let result = taken.replay(|cut| self.cross(cut).map(|_| ()));
        *graph = Some(taken);
        self.device.select(OUTPUT_SET);
        result
    }

    /// Replays whole-step variant `index` of the split (kept on shard 0).
    fn replay_split(&mut self, index: usize) -> Result<()> {
        let mut graph = self.device.shard(0).unwrap().whole_decode.split_graphs[index].take();
        let result = self.replay_split_graph(&mut graph);
        self.device.shard(0).unwrap().whole_decode.split_graphs[index] = graph;
        result
    }

    pub(super) fn decode_whole(&mut self, pos: usize, token: u32, argmax: bool) -> Result<()> {
        let index = self.decode_whole_upload(pos, token, argmax)?;
        if !self.device.is_split() {
            if self.device.dev().whole_decode.graphs[index].is_none() {
                let stream = self.device.dev().stream.clone();
                let started = std::time::Instant::now();
                // Only a pre-launch capture/instantiate failure degrades: drain and
                // disable, then run this step eagerly. A launch failure of an
                // already-built graph is a real error and propagates.
                let captured = GraphBuilder::capture(&stream, || self.decode_body(0, true, argmax))
                    .and_then(|builder| {
                        let nodes = builder.node_count();
                        builder
                            .finish((0, MoeArgs::default()), 0, nodes)
                            .map(|graph| (nodes, graph))
                    });
                match captured {
                    Ok((nodes, graph)) => {
                        self.device.dev().whole_decode.graphs[index] = Some(graph);
                        self.device.dev().whole_decode.builds += 1;
                        if std::env::var_os("INKSPREN_TRACE_GRAPHS").is_some() {
                            eprintln!(
                                "\n[inkspren] whole B1 HIP graph: argmax={argmax} taps={} nodes={nodes} build_ms={:.3}",
                                self.draft_rows != 0,
                                started.elapsed().as_secs_f64() * 1000.,
                            );
                        }
                    }
                    Err(error) => {
                        self.device.dev().drain_whole_decode()?;
                        eprintln!("[inkspren] whole B1 capture failed, disabled: {error}");
                        return self.decode_body(0, true, argmax);
                    }
                }
            }
            self.device.dev().whole_decode.graphs[index].as_ref().unwrap().launch()?;
            self.device.dev().whole_decode.replays += 1;
            return Ok(());
        }
        if !self.decode_whole_capture(index, argmax)? {
            return Ok(());
        }
        self.replay_split(index)
    }

    /// Step metadata and token of the forward at `pos` onto every shard's embedding stage
    /// (its own tile row); returns the whole-step variant (by argmax, taps and tile row).
    pub(crate) fn decode_whole_upload(&mut self, pos: usize, token: u32, argmax: bool) -> Result<usize> {
        let model = self.model;
        let meta = step_meta(pos, full_tau(model, pos));
        // Every shard's kernels read the step metadata from its own embedding stage.
        let mut uploaded: [Option<[u32; 2]>; 2] = [None, None];
        for shard in 0..2 {
            if let Some(device) = self.device.shard(shard) {
                let address: [u32; 2] = device.upload_whole_decode(model, token, meta)?;
                uploaded[shard] = Some(address);
            }
        }
        self.whole_meta_at = Some([uploaded[0].expect("shard 0"), uploaded[1].unwrap_or([0, 0])]);
        // Shard 0's list holds the stitched variants; the head and argmax sit in the
        // last segment on shard 1.
        self.stage_slot = self.device.shard_ref(0).map_or(0, |device| device.stage_slot());
        let index = usize::from(argmax) + usize::from(self.draft_rows != 0) * 2;
        Ok(split_slot(index, self.stage_slot))
    }

    /// Captures the split forward of variant `index` unless it exists. `false` when the
    /// capture failed: the step then ran eagerly and nothing is left to replay.
    pub(crate) fn decode_whole_capture(&mut self, index: usize, argmax: bool) -> Result<bool> {
        if self.device.shard_ref(0).unwrap().whole_decode.split_graphs[index].is_some() {
            return Ok(true);
        }
        let started = std::time::Instant::now();
        let graph = self.capture_split(|step| step.decode_body(0, true, argmax))?;
        let Some(graph) = graph else {
            self.device.select(0);
            self.decode_body(0, true, argmax)?;
            return Ok(false);
        };
        let segments = graph.segments.len();
        let nodes = graph.segments.iter().map(|segment| segment.node_count()).sum::<usize>();
        let whole = &mut self.device.shard(0).unwrap().whole_decode;
        whole.split_graphs[index] = Some(graph);
        whole.builds += 1;
        if std::env::var_os("INKSPREN_TRACE_GRAPHS").is_some() {
            eprintln!(
                "\n[inkspren] split whole B1 HIP graphs: slot={index} argmax={argmax} taps={} segments={segments} nodes={nodes} build_ms={:.3}",
                self.draft_rows != 0,
                started.elapsed().as_secs_f64() * 1000.,
            );
        }
        Ok(true)
    }

    /// A graph captured for solo replay carries each crossing's scatter inside the destination
    /// segment, reading the fixed capture staging buffer. A staggered replay scatters its
    /// crossings eagerly from rotating slots, so that captured copy would overwrite them with
    /// whatever the buffer last held (another request's crossing). Retires such a graph so the
    /// next capture rebuilds it for the staggered replay; the streams are drained first because
    /// the graph may still be replaying.
    pub(crate) fn stagger_retire_solo(&mut self, index: usize) -> Result<()> {
        let solo = self
            .device
            .shard_ref(0)
            .is_some_and(|device| device.whole_decode.split_graphs[index].as_ref().is_some_and(|graph| graph.cuts.iter().any(Crossing::scatter_in_graph)));
        if !solo {
            return Ok(());
        }
        self.stagger_sync_all()?;
        self.device.shard(0).unwrap().whole_decode.split_graphs[index] = None;
        Ok(())
    }

    /// Takes the stitched graph of variant `index` out of shard 0's list for a caller that
    /// replays it segment by segment (`stagger_segment`).
    pub(crate) fn stagger_take(&mut self, index: usize) -> Option<crate::device::whole_decode::SegmentGraph> {
        self.device.shard(0)?.whole_decode.split_graphs[index].take()
    }

    /// Returns a graph taken by `stagger_take`.
    pub(crate) fn stagger_return(&mut self, index: usize, graph: crate::device::whole_decode::SegmentGraph) {
        self.device.shard(0).unwrap().whole_decode.split_graphs[index] = Some(graph);
    }

    /// Launches segment `i` of `graph` on its own shard's stream.
    pub(crate) fn stagger_segment(graph: &crate::device::whole_decode::SegmentGraph, i: usize) -> Result<()> {
        graph.segments[i].launch()
    }

    /// Segments of a captured split forward.
    pub(crate) fn stagger_count(graph: &crate::device::whole_decode::SegmentGraph) -> usize {
        graph.segments.len()
    }

    /// `INKSPREN_DBG_STEPSYNC`: drains both shard streams (the one device without a split).
    pub(crate) fn stagger_sync_all(&mut self) -> Result<()> {
        for shard in 0..2 {
            if let Some(device) = self.device.shard(shard) {
                device.stream.synchronize()?;
            }
        }
        Ok(())
    }

    /// `INKSPREN_TRACE_STAGGER`: the mark `label` on `shard`'s stream at its current tail.
    pub(crate) fn stagger_mark(&mut self, label: &'static str, shard: usize) -> Result<()> {
        match self.device.shard_ref(shard) {
            Some(device) => super::stagger_trace::mark(label, shard, &device.stream),
            None => Ok(()),
        }
    }

    pub(crate) fn enable_draft_taps(&mut self, rows: usize) {
        self.draft_rows = rows;
    }

    pub(super) fn draft_enter(&mut self, visit: Visit, cur: usize) -> Result<()> {
        if self.draft_rows != 0 {
            let tap = match visit.slot {
                5 => 0,
                29 => 1,
                47 => 2,
                _ => return Ok(()),
            };
            self.draft_tap(tap, Arena::vec(cur))?;
        }
        Ok(())
    }

    pub(super) fn draft_head(&mut self, cur: usize, blocks: &mut Blocks) -> Result<()> {
        if self.draft_rows != 0 {
            blocks.push(cur);
            self.mix_head(self.row_offset..self.row_offset + self.draft_rows, blocks)?;
            blocks.pop();
            self.draft_tap(3, self.ar.fout)?;
        }
        Ok(())
    }

    pub(super) fn draft_tap(&mut self, tap: u32, src: u32) -> Result<()> {
        let rows = self.draft_rows;
        self.draft_tap_at(tap, src, rows, self.tap_row)
    }

    pub(super) fn draft_tap_at(
        &mut self,
        tap: u32,
        src: u32,
        rows: usize,
        tap_row_offset: usize,
    ) -> Result<()> {
        let (arenas, stride) = self.act_rows(rows);
        let args = DraftTapArgs {
            src,
            stride,
            rows: rows as u32,
            tap,
            dst: self.device.dev().draft_taps_address_at(tap_row_offset, rows),
        };
        // In a split the lease lives on the head shard; the next crossing carries this tap.
        if self.device.is_split() && self.device.index() != 1 {
            self.taps_stale |= 1 << tap;
        }
        self.go_in(KernelId::DraftTap, &args, (E / 256, rows, 1), 256, arenas, 0)
    }

    pub(super) fn whole_attention(&mut self, visit: Visit, meta: [u32; 2]) -> Result<()> {
        let (mut attn, swa) = self.visit_args(visit);
        let ring = u32::from(swa);
        attn.ring = ring;
        attn.pad = 1;
        self.go(KernelId::WholeAttn, &LiveAttention { attn, meta }, (SPLIT_TARGET, NKV, 1), 128)?;
        let combine = CombineArgs {
            part_off: self.ar.part,
            nsplit: 0,
            gate_off: self.ar.gate,
            out_off: self.ar.attn_g,
        };
        self.go(KernelId::WholeAttnCombine, &LiveCombine { combine, ring, meta }, (NH, 1, 1), 128)
    }

    pub(super) fn whole_argmax(&mut self, argmax: ArgmaxArgs, meta: [u32; 2], act: Range<usize>) -> Result<()> {
        self.go_in(KernelId::WholeArgmax2, &LiveArgmax { argmax, meta }, (1, 1, 1), 32, act, 0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;


    #[test]
    fn metadata_tracks_split_count_across_context_and_swa_wrap() {
        for occupied in [1, 31, 32, 33, 255, 256, 257, EXT - 1, EXT, EXT + 1, 12_293, 65_535] {
            let meta = step_meta(occupied - 1, 1.125);
            assert_eq!(meta[0] as usize, occupied - 1);
            assert_eq!(meta[1], 1.125f32.to_bits());
            for (first, expected_keys) in [(2, occupied), (5, occupied.min(EXT))] {
                let [keys, span, count]: [u32; 3] = meta[first..first+3].try_into().unwrap();
                assert_eq!(keys as usize, expected_keys);
                assert_eq!(span % 32, 0);
                assert!(count > 0 && count as usize <= SPLIT_TARGET);
                assert!((count - 1) * span < keys && count * span >= keys);
            }
        }
    }
}

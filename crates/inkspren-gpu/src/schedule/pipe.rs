//! Pipelined split prefill (`INK_ROCM_DEVICES=a,b`, `INKSPREN_PIPELINED_PREFILL` on).
//!
//! A wide prompt is cut into sub-chunks of `wide rows / PIPE_DEPTH` rows, each living in its own
//! arena rows on both shard replicas while in flight; see `Engine::pipelined_prefill` for the
//! schedule. Each shard keeps one stream and a sub-chunk keeps its own traversal cursor and
//! `VecAlloc`, so the crossings order the two streams.
//!
//! Why that is exact: a visit of slot `s` in sub-chunk `k` reads only slot `s` state of earlier
//! positions (KV, conv history, the SWA ring), which the same shard wrote for sub-chunks
//! before `k` on the same stream; everything else (residual pool, loop messages, LoopCD
//! reference) is intra-forward, in the sub-chunk's own arena rows. Decode starts after the
//! last sub-chunk's head ran on shard 1 and both shards drained, as with the sequential
//! schedule.

use super::{Blocks, LogitReadout, Result, Step, VecAlloc, Visit};
use inkspren_core::traversal::Cursor;

/// First visit of each segment: [0..12) [12..24) [24..30) [30..36) [36..42) [42..48).
pub(crate) const SEGMENTS: [usize; 7] = [0, 12, 24, 30, 36, 42, 48];

/// Sub-chunks in flight per shard; their rows fill the wide arena.
pub(crate) const PIPE_DEPTH: usize = 2;

/// Smallest sub-chunk worth pipelining (arena rows); below it the sequential schedule wins.
pub(crate) const MIN_PIPE_ROWS: usize = 2048;

/// Host state of one sub-chunk in flight: positions `start..start + count`, arena rows
/// `rows..rows + count` on both shard replicas, and the traversal cursor between segments.
pub(crate) struct PipeChunk {
    start: usize,
    count: usize,
    rows: usize,
    first_readout: Option<usize>,
    /// Shard that ran the last visit: the next segment's crossing starts there.
    shard: usize,
    visit: usize,
    taps_stale: u8,
    va: VecAlloc,
    cursor: Cursor,
}

impl Step<'_> {
    /// A sub-chunk at positions `start..start + count` using arena rows `rows`; nothing is
    /// launched until `pipe_embed`.
    pub(crate) fn pipe_chunk(&self, start: usize, count: usize, rows: usize, first_readout: Option<usize>) -> PipeChunk {
        PipeChunk {
            start,
            count,
            rows,
            first_readout,
            shard: 0,
            visit: 0,
            taps_stale: 0,
            va: VecAlloc::new(),
            cursor: Cursor::new(),
        }
    }

    /// Restores the per-chunk fields of `c` and selects the shard of its next visit.
    fn bind(&mut self, c: &mut PipeChunk) {
        self.visit = c.visit;
        self.row_offset = c.rows;
        self.taps_stale = c.taps_stale;
        self.draft_rows = 0;
        self.device.set_shard(c.shard);
    }

    /// Saves the per-chunk fields back into `c`.
    fn unbind(&mut self, c: &mut PipeChunk) {
        c.visit = self.visit;
        c.taps_stale = self.taps_stale;
        c.shard = self.device.index();
    }

    /// Shard 0's stream: embedding stage of sub-chunk `c` (`ids`) into its arena rows.
    pub(crate) fn pipe_embed(&mut self, c: &mut PipeChunk, ids: &[u32], cancel: Option<&dyn Fn() -> bool>) -> Result<()> {
        c.shard = 0;
        self.bind(c);
        self.visit = 0;
        self.arena_index = 0;
        self.reuse_experts = true;
        self.device.dev().stage_embedding(self.model, ids)?;
        let stream = self.device.dev_ref().stream.clone();
        if let Some(trace) = self.device.trace_mut() {
            trace.begin(&stream);
        }
        self.embed_batch(c.count)?;
        self.prefill_checkpoint(cancel)?;
        self.unbind(c);
        Ok(())
    }

    /// Visits `SEGMENTS[segment]..SEGMENTS[segment + 1]` of sub-chunk `c`, each on its shard's
    /// stream; a segment that starts on the other shard crosses there first.
    pub(crate) fn pipe_segment(&mut self, c: &mut PipeChunk, segment: usize, cancel: Option<&dyn Fn() -> bool>) -> Result<()> {
        self.bind(c);
        let PipeChunk { start, count, first_readout, cursor, va, .. } = c;
        let positions = *start..*start + *count;
        let rows = self.row_offset..self.row_offset + *count;
        for index in SEGMENTS[segment]..SEGMENTS[segment + 1] {
            let visit: Visit = inkspren_core::traversal::visit_at(index);
            let (cur, blocks, msg, pinned) = cursor.enter(visit);
            self.enter_shard(visit.layer, cur, blocks, pinned, va, rows.clone())?;
            #[cfg(all(feature = "rocm", feature = "iq3"))]
            self.draft_enter(visit, cur)?;
            self.loopcd_before(visit, *count, *start, blocks, cur)?;
            let out = self.grouped_ffn_visit(positions.clone(), *first_readout, visit, cur, blocks, msg, va, pinned, cancel)?;
            self.loopcd_after(visit, *count, blocks, out)?;
            self.prefill_checkpoint(cancel)?;
            cursor.leave(out);
        }
        self.unbind(c);
        Ok(())
    }

    /// Shard 1's stream, after segment 5 of `c`: draft head, requested head rows, and the
    /// emitted logits when `emit`. Same tail as a sequential chunk.
    pub(crate) fn pipe_finish(&mut self, c: PipeChunk, emit: bool, readout: Option<&mut LogitReadout<'_>>) -> Result<()> {
        let PipeChunk { start, count, rows, first_readout, .. } = c;
        self.row_offset = rows;
        self.draft_rows = 0;
        self.device.set_shard(1);
        let (shard, stream) = (self.device.index(), self.device.dev_ref().stream.clone());
        if let Some(trace) = self.device.trace_mut() {
            trace.finish(shard, &stream);
        }
        let (cur, mut blocks): (usize, Blocks) = c.cursor.finish();
        #[cfg(all(feature = "rocm", feature = "iq3"))]
        self.draft_head(cur, &mut blocks)?;
        self.prefill_heads(start, start + count - 1, cur, &mut blocks, emit, readout, false, first_readout)
    }

    /// Shard 1's implant signal values to shard 0, as after a sequential chunk.
    pub(crate) fn pipe_mirror_bus(&mut self) -> Result<()> {
        self.device.set_shard(1);
        self.mirror_signal_bus()
    }

    /// The split's armed prefill trace (`INKSPREN_TRACE_PIPELINE=1`).
    pub(crate) fn trace_mut(&mut self) -> Option<&mut super::PipeTrace> {
        self.device.trace_mut()
    }
}

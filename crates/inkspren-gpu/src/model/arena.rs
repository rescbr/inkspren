use crate::model::{E, FF, HD, NEXP, NH, NKV, NREL, TOPK};
use inkspren_core::guidance::Guidance;
use std::ops::Range;

// ----------------------------------------------------------------------------- activation arena (f32 offsets)
#[derive(Clone, Copy)]
pub struct Arena {
    pub q: u32,
    pub gate: u32,
    pub k: u32,
    pub v: u32,
    pub rel: u32,
    pub sink: u32,
    pub kdyn: u32,
    pub vdyn: u32,
    pub attn_g: u32,
    pub inp: [u32; 3],
    pub msg: [u32; 4],
    pub cin: [u32; 3],
    pub ctrlg: [u32; 4],
    pub ssp: [u32; 4],
    pub cat: [u32; 4],
    pub fin: u32,
    pub finc: u32,
    pub fout: u32,
    pub rlog: u32,
    pub sel_log: u32,
    pub act: u32,
    pub part: u32,
    pub logits: u32,
    pub amax: u32,
    pub loopcd_reference: Option<u32>,
    pub max_split: u32,
    pub stride: u32,
    /// Row-0 attention partials for wide decode splits (offset, splits).
    #[cfg(feature = "cuda")]
    pub decode_part: Option<(u32, u32)>,
    /// routed_q4 activation groups of one decode expert operand.
    #[cfg(feature = "cuda")]
    pub q8: Option<u32>,
    #[cfg(feature = "cuda")]
    tail_end: u32,
}
pub(crate) const N_VEC: usize = 16;
pub(crate) const ARGMAX_PARTS: usize = 128;

impl Arena {
    pub(crate) fn new(
        max_split: usize,
        vocab_pad: usize,
        width: usize,
        guidance: Guidance,
    ) -> Arena {
        let mut o = (N_VEC * E) as u32;
        let mut take = |n: usize| {
            let r = o;
            o += n.div_ceil(64) as u32 * 64;
            r
        };
        let q = take(NH * HD);
        let gate = take(NH * HD);
        let k = take(NKV * HD);
        let v = take(NKV * HD);
        let rel = take(NH * NREL);
        let sink = take(NH);
        let kdyn = take(32);
        let vdyn = take(32);
        let attn_g = take(NH * HD);
        let inp = [take(E), take(E), take(E)];
        let msg = [take(E), take(E), take(E), take(E)];
        let cin = [take(E), take(E), take(E)];
        let ctrlg = [take(64), take(64), take(64), take(64)];
        let ssp = [take(128), take(128), take(128), take(128)];
        let cat = [take(2 * E), take(2 * E), take(2 * E), take(2 * E)];
        let fin = take(E);
        let finc = take(E);
        let fout = take(E);
        let rlog = take(NEXP);
        let sel_log = take(64 * 16);
        let act = take(TOPK * FF);
        let part = take(NH * max_split * (HD + 2));
        let loopcd_reference = match guidance {
            Guidance::Off => None,
            Guidance::Hidden => Some(take(2 * E)),
        };
        let stride = o;
        // The head projects one row at a time. The staged Q4 router borrows
        // this tail before the head runs, outside every row's live operands.
        let logits = stride * width as u32;
        let amax = logits + vocab_pad.max(width * TOPK).next_multiple_of(64) as u32;
        Arena {
            q,
            gate,
            k,
            v,
            rel,
            sink,
            kdyn,
            vdyn,
            attn_g,
            inp,
            msg,
            cin,
            ctrlg,
            ssp,
            cat,
            fin,
            finc,
            fout,
            rlog,
            sel_log,
            act,
            part,
            logits,
            amax,
            loopcd_reference,
            max_split: max_split as u32,
            stride,
            #[cfg(feature = "cuda")]
            decode_part: None,
            #[cfg(feature = "cuda")]
            q8: None,
            #[cfg(feature = "cuda")]
            tail_end: 0,
        }
    }

    /// Reserves `words` after the argmax tail. Its offset is absolute: row r reaches it at
    /// `offset - r * stride`.
    #[cfg(feature = "cuda")]
    fn reserve_tail(&mut self, words: usize) -> u32 {
        let at = self.allocation_words() as u32;
        self.tail_end = at + words.next_multiple_of(64) as u32;
        at
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn with_decode_partials(mut self, splits: usize) -> Arena {
        self.decode_part = Some((self.reserve_tail(NH * splits * (HD + 2)), splits as u32));
        self
    }

    /// Sized for the larger operand, the SiTU activation (10 words per group).
    #[cfg(feature = "cuda")]
    pub(crate) fn with_decode_q8(mut self) -> Arena {
        self.q8 = Some(self.reserve_tail(TOPK * FF / 32 * 10));
        self
    }

    /// `offset` past the rows, relative to row `row`.
    #[cfg(feature = "cuda")]
    pub(crate) fn tail_at(self, offset: u32, row: usize) -> u32 {
        offset - row as u32 * self.stride
    }

    pub(crate) fn rows(self, rows: Range<usize>) -> Range<usize> {
        let stride = self.stride as usize;
        rows.start * stride..rows.end * stride
    }

    pub(crate) fn allocation_words(self) -> usize {
        let words = self.amax as usize + 2 * ARGMAX_PARTS;
        #[cfg(feature = "cuda")]
        let words = words.max(self.tail_end as usize);
        words
    }

    pub fn vec(i: usize) -> u32 {
        (i * E) as u32
    }
}

/// Round-robin vector allocator that never hands out a vector whose bit is live.
#[derive(Clone, Copy)]
pub(crate) struct VecAlloc {
    pub(crate) next: usize,
    pub(crate) n: usize,
    /// Shard running the current visit; a new vector is written there.
    pub(crate) shard: usize,
    /// Per shard, the vectors whose latest content lives on that shard (split mode only).
    pub(crate) dirty: [u32; 2],
}

/// Bit `v` is set while vector `v` is still read by a residual block, a pin or the
/// current input. Building it costs no allocation.
#[derive(Clone, Copy, Default)]
pub(crate) struct Live(pub(crate) u32);

impl Live {
    #[inline]
    pub(crate) fn keep(&mut self, vector: usize) {
        debug_assert!(vector < 32);
        self.0 |= 1 << vector;
    }
}

impl VecAlloc {
    /// Vector 0 is never allocated: the embedding stage writes it on shard 0.
    pub(crate) fn new() -> Self {
        Self { next: 1, n: N_VEC, shard: 0, dirty: [1, 0] }
    }

    /// Vector `v` was just written on the current shard: current there, stale on the other.
    #[inline]
    pub(crate) fn written(&mut self, v: usize) {
        self.dirty[self.shard] |= 1 << v;
        self.dirty[1 - self.shard] &= !(1 << v);
    }

    pub(crate) fn alloc(&mut self, live: Live) -> usize {
        for _ in 0..self.n {
            let c = self.next;
            self.next = (self.next + 1) % self.n;
            if c != 0 && live.0 & (1 << c) == 0 {
                self.written(c);
                return c;
            }
        }
        panic!("vector pool exhausted");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{PrefillPolicy, MAX_SPLIT};

    #[test]
    fn output_scratch_follows_all_rows_and_hidden_references() {
        const VOCAB_PAD: usize = 201_024;
        for policy in [
            PrefillPolicy::Reference,
            PrefillPolicy::ReferenceWide,
            PrefillPolicy::Fast,
        ] {
            let width = policy.width();
            let split = if policy.is_fast() { 8 } else { MAX_SPLIT };
            let off = Arena::new(split, VOCAB_PAD, width, Guidance::Off);
            let hidden = Arena::new(split, VOCAB_PAD, width, Guidance::Hidden);
            assert_eq!(off.loopcd_reference, None);
            assert_eq!(hidden.loopcd_reference, Some(off.stride));
            assert_eq!(hidden.stride, off.stride + (2 * E) as u32);
            for arena in [off, hidden] {
                assert_eq!(arena.rows(0..width).end, arena.logits as usize);
                assert_eq!(arena.amax - arena.logits, VOCAB_PAD as u32);
                assert_eq!(
                    arena.allocation_words() - arena.amax as usize,
                    2 * ARGMAX_PARTS
                );
                assert!(arena.fout as usize + E <= arena.rows(0..1).end);
                let final_row = arena.rows(width - 1..width);
                assert!(final_row.start + arena.sel_log as usize + 48 * 2 * TOPK <= final_row.end);
                assert!(arena.logits as usize + width * TOPK <= arena.amax as usize);
            }
        }
    }

    #[test]
    fn small_vocabulary_still_leaves_room_for_the_fast_route_gather() {
        let width = PrefillPolicy::Fast.width();
        let arena = Arena::new(8, 129, width, Guidance::Off);
        assert_eq!(arena.amax as usize - arena.logits as usize, width * TOPK);
    }
}

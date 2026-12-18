use crate::KernelId;
use super::{Arena, Argument, Result, Step, Visit, E, LOOP_END};

#[repr(C)]
#[derive(Clone, Copy)]
struct HiddenArgs {
    offsets: [u32; 2],
    reference: u32,
    stride: u32,
    alpha: f32,
}
const _: () = assert!(std::mem::size_of::<HiddenArgs>() == 20);
// repr(C) contains only 32-bit scalars and has no padding.
unsafe impl Argument for HiddenArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
struct SteerL17Args {
    cur_off: u32,
    stride: u32,
    rows: u32,
    tok_base: u32,
    end_msg_id: u32,
    text_id: u32,
    dir_lo: u32,
    dir_hi: u32,
    meta_lo: u32,
    meta_hi: u32,
    prop_lo: u32,
    prop_hi: u32,
}
const _: () = assert!(std::mem::size_of::<SteerL17Args>() == 48);
// repr(C) contains only 32-bit scalars and has no padding.
unsafe impl Argument for SteerL17Args {}

impl Step<'_> {
    pub(super) fn loopcd_before(
        &mut self,
        visit: Visit,
        rows: usize,
        tok_base: usize,
        blocks: &[usize],
        cur: usize,
    ) -> Result<()> {
        if visit.layer == LOOP_END {
            self.loopcd_apply(KernelId::LoopcdHidden, rows, blocks, cur)?;
            if self.is_decode_or_verify() {
                if let Some((dir_ptr, end_msg_id, text_id)) = self.device.dev().l17_coda_dispatch_info() {
                    #[cfg(feature = "rocm")]
                    let [meta_lo, meta_hi] = self.whole_meta().unwrap_or([0, 0]);
                    #[cfg(not(feature = "rocm"))]
                    let [meta_lo, meta_hi] = [0u32, 0u32];
                    let [prop_lo, prop_hi] = self.verify_proposals_words();
                    let args = SteerL17Args {
                        cur_off: Arena::vec(cur),
                        stride: self.ar.stride,
                        rows: rows as u32,
                        tok_base: tok_base as u32,
                        end_msg_id,
                        text_id,
                        dir_lo: dir_ptr as u32,
                        dir_hi: (dir_ptr >> 32) as u32,
                        meta_lo,
                        meta_hi,
                        prop_lo,
                        prop_hi,
                    };
                    self.go_in(
                        KernelId::SteerL17Coda,
                        &args,
                        (E.div_ceil(256), rows, 1),
                        256,
                        self.ar.rows(0..rows),
                        0,
                    )?;
                }
            }
        }
        Ok(())
    }

    pub(super) fn loopcd_after(
        &mut self,
        visit: Visit,
        rows: usize,
        blocks: &[usize],
        cur: usize,
    ) -> Result<()> {
        if visit.slot == LOOP_END - 1 {
            self.loopcd_apply(KernelId::LoopcdReference, rows, blocks, cur)?;
        }
        Ok(())
    }

    fn loopcd_apply(
        &mut self,
        kernel: KernelId,
        rows: usize,
        blocks: &[usize],
        cur: usize,
    ) -> Result<()> {
        let Some(reference) = self.ar.loopcd_reference else {
            return Ok(());
        };
        // The bank is [embedding, prelude, midpoint]; cur is the pass endpoint.
        let [_, _, mid] = blocks else {
            panic!("unexpected pass-end bank: {blocks:?}")
        };
        let stride = self.ar.stride;
        let args = HiddenArgs {
            offsets: [Arena::vec(*mid), Arena::vec(cur)],
            reference,
            stride,
            alpha: self.device.dev().loopcd_alpha(),
        };
        // Wide rows start at the chunk's row offset; a single row is always arena row 0.
        let arenas = if rows == 1 { self.ar.rows(0..1) } else { self.act_rows(rows).0 };
        self.go_in(kernel, &args, (E.div_ceil(256), 2, rows), 256, arenas, 0)
    }
}

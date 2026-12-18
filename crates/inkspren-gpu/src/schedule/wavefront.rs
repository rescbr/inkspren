// 3-pass wavefront loop-fused prefill for Inkling 2 Mini on ROCm (`rocm-iq3`).
//
// Overlaps up to three consecutive prompt chunks through the shared physical core
// layers (`blk.6..17`) in contiguous slices of the wide activation arena:
//   Stream 0: C_{s-2} @ Pass 2 (slots 36..47)
//   Stream 1: C_{s-1} @ Pass 1 (slots 24..35)
//   Stream 2: C_s     @ Pass 0 (slots  6..17)
// Physical core weights (Q/Gate/R/Sink/K/V, O-proj, Router, and all 128 MoE experts)
// are read ONCE per wavefront step instead of 3x, while per-pass causal attention,
// short-conv states, loop controllers, LoopCD-Hidden reference taps, and DSpark
// draft taps remain 100% isolated per stream.

use super::packed_dense::Projection;
use super::{
    Arena, Argument, AttnPostParArgs, Blocks, KernelId, MoeBatchArgs, Result, Seg, Step, VecAlloc,
    Visit, live_states,
};
use inkspren_core::gguf::{T_Q5_K, T_Q6_K, T_Q8_0};
use crate::cache::DedicatedBuffer;
use crate::driver::DevicePtr;
use crate::experts::dispatch::ExpertRows;
use crate::model::{E, EXT, HD, LOOP_END, LOOP_START, NCH, NKV, N_PHYS};
use inkspren_core::traversal::Visit as TVisit;
use arrayvec::ArrayVec;
use std::ops::Range;

// Ring slot layout per token (consecutive E-vectors):
//   0: block0 (embedding residual)
//   1: prelude_cur (= block6, prelude exit)
//   2: msg0 (block12 from previous pass)
//   3: msg1 (cur from previous pass)
//   4: loopcd_ref[0] (Pass 0 block12, when LoopCD-Hidden is active)
//   5: loopcd_ref[1] (Pass 0 cur, when LoopCD-Hidden is active)
const RING_BASE_VECS: usize = 4;
const RING_LOOPCD_VECS: usize = 6;

#[repr(C)]
#[derive(Clone, Copy)]
struct RingXferArgs {
    ring_lo: u32,
    ring_hi: u32,
    ring_row_stride: u32,
    ring_vec_off: u32,
    arena_stride: u32,
    arena_vec_off: u32,
    rows: u32,
    mode: u32, // 0 = ring -> A, 1 = A -> ring, 2 = A[arena_vec_off] -> A[ring_vec_off + k*E]
    count: u32,
}
unsafe impl Argument for RingXferArgs {}
const _: () = assert!(size_of::<RingXferArgs>() == 36);

#[derive(Clone, Copy)]
struct ChunkDesc {
    start: usize,
    len: usize,
}

#[derive(Clone, Copy)]
struct StreamDesc {
    ring_slot: usize,
    pass: usize,
    start: usize,
    len: usize,
    row_off: usize,
}

fn core_slot(pass: usize, ip: usize) -> usize {
    if pass == 0 {
        ip
    } else {
        N_PHYS + (pass - 1) * (LOOP_END - LOOP_START) + (ip - LOOP_START)
    }
}

pub(crate) fn ring_words(wf_chunk: usize, has_loopcd: bool) -> usize {
    let vecs = if has_loopcd {
        RING_LOOPCD_VECS
    } else {
        RING_BASE_VECS
    };
    3 * wf_chunk * vecs * E
}

impl Step<'_> {
    fn ring_xfer(
        &mut self,
        ring_slot_addr: u64,
        ring_row_stride: u32,
        ring_vec_off: u32,
        arena_vec_off: u32,
        rows: usize,
        mode: u32,
        count: u32,
    ) -> Result<()> {
        let (arenas, arena_stride) = self.act_rows(rows);
        let args = RingXferArgs {
            ring_lo: ring_slot_addr as u32,
            ring_hi: (ring_slot_addr >> 32) as u32,
            ring_row_stride,
            ring_vec_off,
            arena_stride,
            arena_vec_off,
            rows: rows as u32,
            mode,
            count,
        };
        self.go_in(
            KernelId::RingXfer,
            &args,
            (E.div_ceil(256), count as usize, rows),
            256,
            arenas,
            0,
        )
    }

    fn wf_attention_prep(
        &mut self,
        cur: usize,
        blocks: &[usize],
        msg: Option<(usize, usize)>,
        tokens: usize,
    ) -> Result<()> {
        if msg.is_some() {
            let xin = self.attention_prep(cur, blocks, msg, tokens)?;
            debug_assert_eq!(xin, self.ar.cin);
            return Ok(());
        }
        // Pass 0: write normalized Q/K/V inputs directly into ar.cin[0..3] so
        // Pass 0/1/2 share identical input offsets for the fused QKV projection.
        let ip = self.weight;
        let l = &self.model.layers[ip];
        let ar = self.ar;
        let tstride = self.act_rows(tokens).1;
        let mut st = live_states(blocks);
        st.push(cur);
        let nq = if l.attn_res_query >= 0 { l.n_attn_q } else { 1 };
        let nn: ArrayVec<i32, 3> = if l.swa {
            ArrayVec::from_iter([l.attn_norm])
        } else {
            ArrayVec::from_iter([l.q_inp_norm, l.k_inp_norm, l.v_inp_norm])
        };
        let mut ja = self.mix_job(&st, l.attn_res_query, nq, &ar.cin[..nq as usize], &nn);
        ja.tstride = tstride;
        self.mix_rows_with(KernelId::Mix, &[ja], tokens)?;
        if l.swa {
            debug_assert_eq!(ar.cin[1], ar.cin[0] + E as u32);
            debug_assert_eq!(ar.cin[2], ar.cin[0] + (2 * E) as u32);
            self.ring_xfer(0, 0, ar.cin[1], ar.cin[0], tokens, 2, 2)?;
        }
        Ok(())
    }

    fn wf_ffn_prep(
        &mut self,
        blocks: &[usize],
        mid: usize,
        use_ctl: bool,
        tokens: usize,
    ) -> Result<()> {
        if use_ctl {
            let x_off = self.ffn_prep(blocks, mid, true, tokens)?;
            debug_assert_eq!(x_off, self.ar.finc);
            return Ok(());
        }
        // Pass 0: write normalized FFN input directly into ar.finc so Pass 0/1/2
        // share one contiguous input layout for the fused Router + MoE pass.
        let ip = self.weight;
        let l = &self.model.layers[ip];
        let ar = self.ar;
        let mut st = live_states(blocks);
        st.push(mid);
        let norms = [l.ffn_norm as i32];
        let mut jf = self.mix_job(&st, l.ffn_res_query as i32, 1, &[ar.finc], &norms);
        jf.tstride = self.act_rows(tokens).1;
        self.mix_rows(&[jf], tokens)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prefill_wavefront(
        &mut self,
        start_pos: usize,
        ids: &[u32],
        wf_chunk: usize,
        ring: &DedicatedBuffer<f32>,
        emit_last: bool,
        tapped: bool,
        cancel: Option<&dyn Fn() -> bool>,
    ) -> Result<()> {
        debug_assert!(wf_chunk >= 16 && ids.len() >= 2 * wf_chunk);
        self.reuse_experts = true;
        let has_loopcd = self.ar.loopcd_reference.is_some();
        let ring_vecs = if has_loopcd {
            RING_LOOPCD_VECS
        } else {
            RING_BASE_VECS
        };
        let ring_row_stride = (ring_vecs * E) as u32;
        let ring_slot_bytes = (wf_chunk * ring_vecs * E * size_of::<f32>()) as u64;
        let ring_base_addr = {
            let (ptr, _guard) = ring.buffer().device_ptr(&self.device.dev().stream);
            crate::driver::address(ptr)
        };
        let slot_addr = |slot: usize| ring_base_addr + slot as u64 * ring_slot_bytes;

        let mut chunks: Vec<ChunkDesc> = Vec::with_capacity(ids.len().div_ceil(wf_chunk));
        let mut off = 0;
        while off < ids.len() {
            let len = (ids.len() - off).min(wf_chunk);
            debug_assert!(len >= 16);
            chunks.push(ChunkDesc {
                start: start_pos + off,
                len,
            });
            off += len;
        }
        let m = chunks.len();
        let total_steps = m + 2;

        for step_idx in 0..total_steps {
            super::super::prefill::check_cancelled(cancel)?;

            // ── Stage 1: Prelude (layers 0..6) for chunk `step_idx` ────────────
            if step_idx < m {
                let c = chunks[step_idx];
                let rslot = step_idx % 3;
                let local_start = c.start - start_pos;
                let model = self.model;
                self.device.dev()
                    .stage_embedding(model, &ids[local_start..local_start + c.len])?;
                let positions: Range<usize> = c.start..c.start + c.len;
                self.row_offset = 0;
                self.visit = 0;
                self.draft_rows = 0;
                self.arena_index = 0;
                self.embed_batch(c.len)?;
                let mut va = VecAlloc::new();
                let mut blocks = Blocks::new();
                let mut cur = 0usize;
                for layer in 0..LOOP_START {
                    let visit = TVisit { layer, slot: layer };
                    if tapped && visit.slot == 5 {
                        self.draft_tap_at(0, Arena::vec(cur), c.len, rslot * wf_chunk)?;
                    }
                    cur = self.grouped_ffn_visit(
                        positions.clone(),
                        Some(positions.start),
                        visit,
                        cur,
                        &mut blocks,
                        None,
                        &mut va,
                        &[],
                        cancel,
                    )?;
                }
                debug_assert_eq!(blocks.len(), 1);
                let addr = slot_addr(rslot);
                // Save block0 -> ring vec 0, prelude_cur -> ring vec 1
                self.ring_xfer(addr, ring_row_stride, 0, Arena::vec(blocks[0]), c.len, 1, 1)?;
                self.ring_xfer(addr, ring_row_stride, E as u32, Arena::vec(cur), c.len, 1, 1)?;
            }

            // ── Stage 2: Fused 3-Pass Loop Core (blk.6..17 ONCE for up to 3 chunks) ──
            let mut streams: ArrayVec<StreamDesc, 3> = ArrayVec::new();
            let mut t_tot = 0usize;
            for pass in (0..3).rev() {
                if let Some(cidx) = step_idx.checked_sub(pass) {
                    if cidx < m {
                        let c = chunks[cidx];
                        streams.push(StreamDesc {
                            ring_slot: cidx % 3,
                            pass,
                            start: c.start,
                            len: c.len,
                            row_off: t_tot,
                        });
                        t_tot += c.len;
                    }
                }
            }
            if !streams.is_empty() {
                // Load each active stream's entry state into its arena slice:
                //   vec 0 = block0, vec 1 = prelude_cur, vec 2 = msg0, vec 3 = msg1
                for sd in &streams {
                    self.row_offset = sd.row_off;
                    let addr = slot_addr(sd.ring_slot);
                    self.ring_xfer(addr, ring_row_stride, 0, Arena::vec(0), sd.len, 0, 2)?;
                    if sd.pass > 0 {
                        self.ring_xfer(
                            addr,
                            ring_row_stride,
                            (2 * E) as u32,
                            Arena::vec(2),
                            sd.len,
                            0,
                            2,
                        )?;
                    }
                }

                let pinned = [0usize, 1, 2, 3];
                let mut va = VecAlloc { next: 4, ..VecAlloc::new() };
                let mut blocks = Blocks::new();
                blocks.push(0);
                let mut cur = 1usize;
                let ar = self.ar;
                let stride = ar.stride as usize;

                for ip in LOOP_START..LOOP_END {
                    self.bind_attention(ip)?;
                    self.visit = ip + 1;

                    // A. Per-stream draft taps & attention prep -> unified ar.cin[0..3]
                    for sd in &streams {
                        self.row_offset = sd.row_off;
                        let slot = core_slot(sd.pass, ip);
                        if tapped {
                            if slot == 29 {
                                self.draft_tap_at(1, Arena::vec(cur), sd.len, sd.ring_slot * wf_chunk)?;
                            } else if slot == 47 {
                                self.draft_tap_at(2, Arena::vec(cur), sd.len, sd.ring_slot * wf_chunk)?;
                            }
                        }
                        let msg = (sd.pass > 0).then_some((2, 3));
                        self.wf_attention_prep(cur, &blocks, msg, sd.len)?;
                    }

                    // B. ONE fused Q/Gate/R/Sink + K + V projection across all T_tot rows
                    self.row_offset = 0;
                    self.attention_projections(
                        t_tot,
                        t_tot,
                        Visit { layer: ip, slot: ip },
                        ar.cin,
                    )?;
                    self.prefill_checkpoint(cancel)?;

                    // C. Per-stream causal attention on independent KV/CS slots
                    for sd in &streams {
                        self.row_offset = sd.row_off;
                        let visit = Visit {
                            layer: ip,
                            slot: core_slot(sd.pass, ip),
                        };
                        let positions = sd.start..sd.start + sd.len;
                        let span_width = EXT;
                        for start in positions.clone().step_by(span_width) {
                            let end = (start + span_width).min(positions.end);
                            let remaining = positions.end - start;
                            self.attention_chunk(start..end, remaining, visit, false)?;
                        }
                        let (arenas, arena_stride) = self.act_rows(sd.len);
                        let base_off = (arenas.start + ar.attn_g as usize) as u32;
                        self.pre_attn_out_rows(visit, base_off, arena_stride, sd.len as u32)?;
                    }

                    // D. ONE fused L.wo projection across all T_tot rows
                    self.row_offset = 0;
                    let (mid, so_base) = self.attention_output_layout(
                        Visit { layer: ip, slot: ip },
                        cur,
                        &mut blocks,
                        &mut va,
                        &pinned,
                    );
                    let raw = Seg {
                        epi: 0,
                        out_off: ar.fout,
                        ..so_base
                    };
                    if raw.wtype == T_Q8_0 && t_tot >= 2 {
                        self.mv_q8_projection(&[raw], t_tot)?;
                    } else if matches!(
                        raw.wtype,
                        inkspren_core::gguf::T_Q4_K
                            | T_Q5_K
                            | T_Q6_K
                            | inkspren_core::gguf::T_IQ3_XXS
                            | inkspren_core::gguf::T_IQ4_XS
                            | inkspren_core::gguf::T_BF16
                    ) {
                        self.mv_qk_projection(&[raw], t_tot, Projection::Output)?;
                    } else {
                        self.mv_rows(&[raw], t_tot)?;
                    }

                    // E. Per-stream AttnPostPar (parallel 4-tap SConv + residual) & FFN prep -> unified ar.finc
                    for sd in &streams {
                        self.row_offset = sd.row_off;
                        let slot = core_slot(sd.pass, ip);
                        let cs_off = (slot * NCH * 3 + 2 * NKV * HD * 3) as u32;
                        let (arenas, arena_stride) = self.act_rows(sd.len);
                        let args = AttnPostParArgs {
                            in_off: ar.fout,
                            out_off: so_base.out_off,
                            res_off: so_base.res_off,
                            cs_off,
                            convw_off: so_base.convw_off,
                            arena_stride,
                            tokens: sd.len as u32,
                        };
                        self.go_in(
                            KernelId::AttnPostPar,
                            &args,
                            (E / 64, sd.len.div_ceil(8), 1),
                            64,
                            arenas.clone(),
                            0,
                        )?;
                        self.go_in(KernelId::AttnPostCs, &args, (E / 64, 1, 1), 64, arenas, 0)?;
                        self.wf_ffn_prep(&blocks, mid, sd.pass > 0, sd.len)?;
                    }

                    // F. ONE fused Router + 128-Expert MoE pass across all T_tot rows (3x less expert BW!)
                    self.row_offset = 0;
                    self.router_projection(ip, ar.finc, t_tot)?;
                    let (out, moe_base) = self.route_args(
                        Visit { layer: ip, slot: ip },
                        &blocks,
                        mid,
                        ar.finc,
                        &mut va,
                        &pinned,
                    );
                    self.router_topk(&moe_base, t_tot)?;
                    let experts = self.model.layers[ip]
                        .experts
                        .iq3()
                        .expect("wavefront prefill requires IQ3 experts");
                    let oldest = (t_tot - 1) * stride;
                    let model = self.model;
                    self.device.dev().iq3_experts(
                        model,
                        ip,
                        ip,
                        experts,
                        ExpertRows {
                            x: oldest + moe_base.x_off as usize,
                            routes: oldest + moe_base.sel_off as usize,
                            y: oldest + ar.part as usize,
                            stride: -(stride as i32),
                            tokens: t_tot,
                            sibling_independent: false,
                        },
                        None,
                        false,
                        false,
                        t_tot,
                    )?;

                    // G. Per-stream MoePostChunk (FFN post-conv + residual) on independent CS slots
                    for sd in &streams {
                        self.row_offset = sd.row_off;
                        let slot = core_slot(sd.pass, ip);
                        let mut moe = moe_base;
                        moe.cs_off = (slot * NCH * 3 + (2 * NKV * HD + E) * 3) as u32;
                        let args = MoeBatchArgs {
                            moe,
                            arena_base: (sd.len as u32 - 1) * ar.stride,
                            arena_stride: ar.stride,
                            token_count: sd.len as u32,
                            sum_off: ar.part,
                        };
                        self.post_expert_rows(&args)?;
                    }

                    cur = out;
                    self.prefill_checkpoint(cancel)?;
                }

                // Persist each stream's end-of-pass state (blocks[2], cur) into its ring slot
                debug_assert_eq!(blocks.len(), 3);
                let mid12 = blocks[2];
                for sd in &streams {
                    self.row_offset = sd.row_off;
                    let addr = slot_addr(sd.ring_slot);
                    self.ring_xfer(addr, ring_row_stride, (2 * E) as u32, Arena::vec(mid12), sd.len, 1, 1)?;
                    self.ring_xfer(addr, ring_row_stride, (3 * E) as u32, Arena::vec(cur), sd.len, 1, 1)?;
                    if sd.pass == 0 && has_loopcd {
                        self.ring_xfer(addr, ring_row_stride, (4 * E) as u32, Arena::vec(mid12), sd.len, 1, 1)?;
                        self.ring_xfer(addr, ring_row_stride, (5 * E) as u32, Arena::vec(cur), sd.len, 1, 1)?;
                    }
                }
            }

            // ── Stage 3: Coda (layers 18..24) for chunk `step_idx - 2` ─────────
            if step_idx >= 2 {
                let cidx = step_idx - 2;
                let c = chunks[cidx];
                let rslot = cidx % 3;
                let positions: Range<usize> = c.start..c.start + c.len;
                let is_final = cidx == m - 1;
                self.row_offset = 0;
                self.arena_index = 0;
                self.visit = 42;
                self.draft_rows = 0;

                // Load block0 -> 0, block6 -> 1, block12 -> 2, cur -> 3
                let addr = slot_addr(rslot);
                self.ring_xfer(addr, ring_row_stride, 0, Arena::vec(0), c.len, 0, 2)?;
                self.ring_xfer(addr, ring_row_stride, (2 * E) as u32, Arena::vec(2), c.len, 0, 2)?;

                let mut blocks = Blocks::new();
                blocks.push(0);
                blocks.push(1);
                blocks.push(2);
                let mut cur = 3usize;
                let mut va = VecAlloc { next: 4, ..VecAlloc::new() };

                if let Some(ref_off) = self.ar.loopcd_reference {
                    self.ring_xfer(addr, ring_row_stride, (4 * E) as u32, ref_off, c.len, 0, 2)?;
                    self.loopcd_before(
                        TVisit {
                            layer: LOOP_END,
                            slot: LOOP_END,
                        },
                        c.len,
                        0,
                        &blocks,
                        cur,
                    )?;
                }

                let first_readout = if tapped {
                    Some(positions.start)
                } else if is_final && emit_last {
                    Some(positions.end - 1)
                } else {
                    None
                };
                for layer in LOOP_END..N_PHYS {
                    let visit = TVisit { layer, slot: layer };
                    cur = self.grouped_ffn_visit(
                        positions.clone(),
                        first_readout,
                        visit,
                        cur,
                        &mut blocks,
                        None,
                        &mut va,
                        &[],
                        cancel,
                    )?;
                }

                if tapped {
                    blocks.push(cur);
                    self.mix_head(0..c.len, &blocks)?;
                    blocks.pop();
                    self.draft_tap_at(3, self.ar.fout, c.len, rslot * wf_chunk)?;
                    let local_start = c.start - start_pos;
                    self.device.dev().publish_draft_at(
                        c.start,
                        &ids[local_start..local_start + c.len],
                        rslot * wf_chunk,
                    )?;
                }

                if is_final && emit_last {
                    self.arena_index = 0;
                    self.output(positions.end - 1, cur, &mut blocks, true)?;
                }
            }
        }

        self.row_offset = 0;
        self.arena_index = 0;
        Ok(())
    }
}

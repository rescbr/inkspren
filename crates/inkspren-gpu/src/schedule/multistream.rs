use super::super::multistream::adapter::LoraSite;
use super::*;
use crate::device::multistream::{CtrlGf, Embed, Lora, Output};
use inkspren_core::multistream::imsa::LoraPass;
use inkspren_core::multistream::tick::{MAX_CHANNELS, TickPlan};

#[repr(C)]
#[derive(Clone, Copy)]
struct MsAttnArgs {
    attn: AttnArgs,
    key_write: u32,
    tick: u32,
    ticks_off: u32,
}
const _: () = assert!(size_of::<MsAttnArgs>() == 148);
// repr(C), contiguous 32-bit POD fields.
unsafe impl Argument for MsAttnArgs {}

pub(super) const MS_BATCH_CH: usize = 8;

#[repr(C)]
#[derive(Clone, Copy)]
struct MsAttnBatchArgs {
    attn: AttnArgs,
    arena_stride: u32,
    tick: u32,
    ticks_off: u32,
    count: u32,
    key_write: [u32; MS_BATCH_CH],
    cs_delta: [u32; MS_BATCH_CH],
    arena_idx: [u32; MS_BATCH_CH],
}
const _: () = assert!(size_of::<MsAttnBatchArgs>() == 248);
unsafe impl Argument for MsAttnBatchArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
struct MsKvPrepareChunkArgs {
    k_base: u32,
    v_base: u32,
    cs_off: u32,
    k_off: u32,
    v_off: u32,
    kdyn_off: i32,
    vdyn_off: i32,
    kconv_w: u32,
    vconv_w: u32,
    gate_off: u32,
    gstr: u32,
    istr: u32,
    arena_stride: u32,
    cs_ch_stride: u32,
    key_base: u32,
    counts: [u32; MS_BATCH_CH],
    rows: [[u8; 36]; MS_BATCH_CH],
    key_delta: [[u16; 36]; MS_BATCH_CH],
}
const _: () = assert!(size_of::<MsKvPrepareChunkArgs>() == 956);
unsafe impl Argument for MsKvPrepareChunkArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
struct MsAttnChunkArgs {
    attn: AttnArgs,
    arena_stride: u32,
    ticks_off: u32,
    total_rows: u32,
    base_past_keys: u32,
    base_first_pos: u32,
    base_tick: u32,
    tau: [f32; 36],
    d_past_keys: [u16; 36],
    d_first_pos: [u16; 36],
    d_tick: [u16; 36],
    partition: [u16; 36],
    row_tick: [u8; 240],
}
const _: () = assert!(size_of::<MsAttnChunkArgs>() == 832);
unsafe impl Argument for MsAttnChunkArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct MsPostChunkArgs {
    pub out_off: u32,
    pub res_off: i32,
    pub cs_off: u32,
    pub convw_off: u32,
    pub arena_stride: u32,
    pub cs_ch_stride: u32,
    pub sum_off: u32,
    pub counts: [u32; MS_BATCH_CH],
    pub rows: [[u8; 36]; MS_BATCH_CH],
}
const _: () = assert!(size_of::<MsPostChunkArgs>() == 348);
unsafe impl Argument for MsPostChunkArgs {}

impl Step<'_> {
    pub(super) fn ms_channel_cs(channel: usize) -> u32 {
        (channel * N_SLOT * NCH * 3) as u32
    }

    pub(super) fn ms_build_post_chunk_args(
        &self,
        rows: &[inkspren_core::multistream::tick::Row],
        out_off: u32,
        res_off: i32,
        cs_off: u32,
        convw_off: u32,
        sum_off: u32,
    ) -> MsPostChunkArgs {
        let mut counts = [0u32; MS_BATCH_CH];
        let mut row_tbl = [[0u8; 36]; MS_BATCH_CH];
        let total = rows.len();
        for (g, row) in rows.iter().enumerate() {
            let ch = row.channel;
            let slot = counts[ch] as usize;
            debug_assert!(slot < 36 && total - 1 - g < 256);
            row_tbl[ch][slot] = (total - 1 - g) as u8;
            counts[ch] += 1;
        }
        MsPostChunkArgs {
            out_off,
            res_off,
            cs_off,
            convw_off,
            arena_stride: self.ar.stride,
            cs_ch_stride: (N_SLOT * NCH * 3) as u32,
            sum_off,
            counts,
            rows: row_tbl,
        }
    }
}

pub(crate) struct Layer23CutRow {
    pub input_wo: Vec<f32>,
    pub raw_wo: Vec<f32>,
    pub attention_residual: Vec<f32>,
    pub bank: Vec<Vec<f32>>,
}

/// Intermediate backbone state captured at a clean traversal boundary (`CodaCut` before L18
/// after LoopCD: 4 vecs `[emb, prelude, mid_L12_extrap, end_L17_extrap]`; or `Loop2Cut` before
/// Loop Pass 2 L6: 6 vecs `[emb, prelude_cur, msg0, msg1, loopcd_ref0, loopcd_ref1]`).
pub(crate) struct StateCutRow {
    pub vecs: Vec<Vec<f32>>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum MsTickMode {
    None,
    Logits,
    PreHeadHidden,
    Layer23Cut,
    CodaCut,
    Loop2Cut,
}

impl<'a> Step<'a> {
    pub(crate) fn multistream_tick(
        &mut self,
        plan: &'a TickPlan,
        project: bool,
        strict_width: Option<usize>,
    ) -> Result<Vec<Vec<f32>>> {
        Ok(self
            .multistream_tick_mode(
                plan,
                if project { MsTickMode::Logits } else { MsTickMode::None },
                strict_width,
            )?
            .0)
    }

    pub(crate) fn multistream_tick_hidden(
        &mut self,
        plan: &'a TickPlan,
        strict_width: Option<usize>,
    ) -> Result<Vec<Vec<f32>>> {
        Ok(self
            .multistream_tick_mode(plan, MsTickMode::PreHeadHidden, strict_width)?
            .0)
    }

    pub(crate) fn multistream_tick_l23_cut(
        &mut self,
        plan: &'a TickPlan,
        strict_width: Option<usize>,
    ) -> Result<Vec<Layer23CutRow>> {
        Ok(self
            .multistream_tick_mode(plan, MsTickMode::Layer23Cut, strict_width)?
            .1)
    }

    pub(crate) fn multistream_tick_state_cut(
        &mut self,
        plan: &'a TickPlan,
        mode: MsTickMode,
        strict_width: Option<usize>,
    ) -> Result<Vec<StateCutRow>> {
        debug_assert!(matches!(mode, MsTickMode::CodaCut | MsTickMode::Loop2Cut));
        Ok(self.multistream_tick_mode(plan, mode, strict_width)?.2)
    }

    pub(crate) fn multistream_chunk_hidden(
        &mut self,
        plans: &[TickPlan],
        flat_rows: &'a [inkspren_core::multistream::tick::Row],
        strict_width: Option<usize>,
    ) -> Result<Vec<Vec<Vec<f32>>>> {
        Ok(self
            .multistream_chunk_mode(plans, flat_rows, MsTickMode::PreHeadHidden, strict_width)?
            .0)
    }

    pub(crate) fn multistream_chunk_l23_cut(
        &mut self,
        plans: &[TickPlan],
        flat_rows: &'a [inkspren_core::multistream::tick::Row],
        strict_width: Option<usize>,
    ) -> Result<Vec<Vec<Layer23CutRow>>> {
        Ok(self
            .multistream_chunk_mode(plans, flat_rows, MsTickMode::Layer23Cut, strict_width)?
            .1)
    }

    pub(crate) fn multistream_chunk_state_cut(
        &mut self,
        plans: &[TickPlan],
        flat_rows: &'a [inkspren_core::multistream::tick::Row],
        mode: MsTickMode,
        strict_width: Option<usize>,
    ) -> Result<Vec<Vec<StateCutRow>>> {
        debug_assert!(matches!(mode, MsTickMode::CodaCut | MsTickMode::Loop2Cut));
        Ok(self
            .multistream_chunk_mode(plans, flat_rows, mode, strict_width)?
            .2)
    }

    fn capture_state_cut_rows(
        &self,
        total_rows: usize,
        blocks: &[usize],
        cur: usize,
        msg: Option<(usize, usize)>,
        is_loop2: bool,
    ) -> Result<Vec<StateCutRow>> {
        let (arenas, stride) = self.act_rows(total_rows);
        let stride = stride as usize;
        let flat = self.device.dev_ref().ms_read_act(arenas.start, total_rows * stride)?;
        // The LoopCD reference (fixed arena offset, written at slot 17) is current only on the
        // shard owning that slot; the Loop2Cut capture runs on the other one.
        let reference_rows = self
            .device
            .other_owner(LOOP_END - 1)
            .map(|owner| owner.ms_read_act(arenas.start, total_rows * stride))
            .transpose()?;
        let reference = reference_rows.as_ref().unwrap_or(&flat);
        let mut out = Vec::with_capacity(total_rows);
        for g_idx in 0..total_rows {
            let row_slot = total_rows - 1 - g_idx;
            let rbase = row_slot * stride;
            let mut vecs: Vec<Vec<f32>> = Vec::with_capacity(if is_loop2 { 6 } else { 4 });
            for &b in blocks.iter() {
                let off = Arena::vec(b) as usize;
                vecs.push(flat[rbase + off..rbase + off + E].to_vec());
            }
            let cur_off = Arena::vec(cur) as usize;
            vecs.push(flat[rbase + cur_off..rbase + cur_off + E].to_vec());
            if is_loop2 {
                let (m0, m1) = msg.expect("Loop2Cut requires pass-1 message");
                let m0_off = Arena::vec(m0) as usize;
                let m1_off = Arena::vec(m1) as usize;
                vecs.push(flat[rbase + m0_off..rbase + m0_off + E].to_vec());
                vecs.push(flat[rbase + m1_off..rbase + m1_off + E].to_vec());
                if let Some(ref_off) = self.ar.loopcd_reference {
                    let ro = ref_off as usize;
                    vecs.push(reference[rbase + ro..rbase + ro + E].to_vec());
                    vecs.push(reference[rbase + ro + E..rbase + ro + 2 * E].to_vec());
                } else {
                    vecs.push(vec![0.0f32; E]);
                    vecs.push(vec![0.0f32; E]);
                }
            }
            out.push(StateCutRow { vecs });
        }
        Ok(out)
    }

    /// Multi-tick teacher-forced chunk prefill: runs all position-independent dense + MoE
    /// projections across `N = flat_rows.len()` rows (up to `B256` WMMA width!) in a single
    /// batch while stepping `MsAttn`, `AttnPostChunk`, and `MoePostBatch` in exact chronological
    /// tick order so KV masks and per-channel conv1d states remain bit-for-bit causal.
    #[allow(clippy::type_complexity)]
    fn multistream_chunk_mode(
        &mut self,
        plans: &[TickPlan],
        flat_rows: &'a [inkspren_core::multistream::tick::Row],
        mode: MsTickMode,
        strict_width: Option<usize>,
    ) -> Result<(Vec<Vec<Vec<f32>>>, Vec<Vec<Layer23CutRow>>, Vec<Vec<StateCutRow>>)> {
        let total_rows = flat_rows.len();
        if total_rows == 0 {
            return Ok((Vec::new(), Vec::new(), Vec::new()));
        }
        self.ms_rows = Some(flat_rows);
        self.ms_strict_width = strict_width;
        self.reuse_experts = true;
        let ids: Vec<u32> = flat_rows.iter().map(|r| r.token).collect();
        self.device.dev().stage_embedding(self.model, &ids)?;
        let has_imsa = self.device.dev().has_imsa();
        if has_imsa {
            for (g, row) in flat_rows.iter().enumerate() {
                self.arena_index = total_rows - 1 - g;
                let (ch_emb_off, delta_off) = {
                    let ad = self.device.dev().imsa_adapter().unwrap();
                    (
                        ad.spec.offsets.channel_embedding,
                        ad.spec.embed_delta(row.token),
                    )
                };
                let range = self.act_range();
                self.device.dev().ms_embed_imsa(
                    range,
                    &Embed {
                        emb_lo: g as u32 * self.model.tok_embd.row_bytes,
                        emb_hi: 0,
                        row_bytes: 0,
                        norm_off: self.model.tok_norm,
                        out_off: Arena::vec(0),
                        token: row.token,
                        channel: row.channel as u32,
                        ch_emb_off,
                        delta_off,
                        eps: self.model.eps,
                    },
                    self.model.tok_embd.ty == inkspren_core::gguf::T_IQ4_XS,
                )?;
            }
        } else {
            self.embed_batch(total_rows)?;
        }

        let mut l23_cuts_per_tick: Vec<Vec<Layer23CutRow>> = Vec::new();
        let mut state_cuts_per_tick: Vec<Vec<StateCutRow>> = Vec::new();
        let loop2_first_slot = N_PHYS + (LOOP_END - LOOP_START);
        let mut va = VecAlloc::new();
        let (cur, mut blocks) =
            inkspren_core::traversal::execute(|visit, cur, blocks, msg, pinned| -> Result<usize> {
                self.ms_visit = Some(visit);
                let skipped = match mode {
                    MsTickMode::Loop2Cut => visit.slot >= loop2_first_slot || visit.layer >= LOOP_END,
                    MsTickMode::CodaCut => visit.layer >= LOOP_END,
                    _ => false,
                };
                // Device boundary first: the cut captures below read the crossed-in vectors.
                if !skipped {
                    self.enter_shard(visit.layer, cur, blocks, pinned, &mut va, 0..total_rows)?;
                }
                if mode == MsTickMode::Loop2Cut {
                    if visit.slot == loop2_first_slot {
                        let captured = self.capture_state_cut_rows(total_rows, blocks, cur, msg, true)?;
                        let mut it = captured.into_iter();
                        for plan in plans {
                            state_cuts_per_tick.push(it.by_ref().take(plan.rows.len()).collect());
                        }
                    }
                    if skipped {
                        if visit.layer % BLOCK == 0 {
                            blocks.push(cur);
                        }
                        return Ok(cur);
                    }
                }
                self.loopcd_before(visit, total_rows, 0, blocks, cur)?;
                if mode == MsTickMode::CodaCut {
                    if visit.layer == LOOP_END {
                        let captured = self.capture_state_cut_rows(total_rows, blocks, cur, None, false)?;
                        let mut it = captured.into_iter();
                        for plan in plans {
                            state_cuts_per_tick.push(it.by_ref().take(plan.rows.len()).collect());
                        }
                    }
                    if skipped {
                        if visit.layer % BLOCK == 0 {
                            blocks.push(cur);
                        }
                        return Ok(cur);
                    }
                }
                self.bind_attention(visit.layer)?;
                let xin = self.attention_prep(cur, blocks, msg, total_rows)?;
                self.attention_projections(total_rows, total_rows, visit, xin)?;
                if has_imsa {
                    let ar = self.ar;
                    let pre_sites = [
                        (LoraSite::Wq, xin[0], ar.q, 3u32),
                        (LoraSite::Gate, xin[0], ar.gate, 3u32),
                        (LoraSite::Wr, xin[0], ar.rel, 1u32),
                        (LoraSite::Sink, xin[0], ar.sink, 1u32),
                        (LoraSite::Wk, xin[1], ar.k, 1u32),
                        (LoraSite::Wv, xin[2], ar.v, 1u32),
                    ];
                    let active_pre: Vec<_> = pre_sites
                        .iter()
                        .filter_map(|&(name, x, y, flags)| {
                            self.device.dev()
                                .imsa_adapter()
                                .and_then(|ad| {
                                    ad.spec
                                        .lora(visit, name)
                                        .map(|p| (p, ad.spec.raw.lora_alpha, x, y, flags))
                                })
                        })
                        .collect();
                    if !active_pre.is_empty() {
                        for g in 0..total_rows {
                            self.arena_index = total_rows - 1 - g;
                            for &(p, alpha, x, y, flags) in &active_pre {
                                self.ms_lora(p, alpha, x, y, ar.part, flags, true)?;
                            }
                        }
                    }
                }
                // Single-launch MsKvPrepareChunk (1 launch/pass) + single-launch MsAttnChunk
                // (1 launch/pass across all total_rows <= 240, replacing 32+ per-tick launches!).
                let (arenas, stride) = self.act_rows(total_rows);
                let base_attn = self.attention_args(plans[0].past_keys, visit);
                let key_base = plans[0].past_keys as u32;
                let base_past_keys = plans[0].past_keys as u32;
                let base_first_pos = if self.sliding { plans[0].window_start as u32 } else { 0 };
                let base_tick = plans[0].tick;

                let mut kv_counts = [0u32; MS_BATCH_CH];
                let mut kv_rows = [[0u8; 36]; MS_BATCH_CH];
                let mut kv_key_delta = [[u16::MAX; 36]; MS_BATCH_CH];
                let mut tau_tbl = [0.0f32; 36];
                let mut d_past_keys = [0u16; 36];
                let mut d_first_pos = [0u16; 36];
                let mut d_tick = [0u16; 36];
                let mut partition = [0u16; 36];
                let mut row_tick = [0u8; 240];
                let mut nsplits = Vec::with_capacity(total_rows);
                let mut max_nsplit = 1usize;

                let mut g = 0usize;
                for (t_idx, plan) in plans.iter().enumerate() {
                    let first = if self.sliding { plan.window_start } else { 0 };
                    let keys = plan.past_keys - first + 1;
                    let (kps, nsplit) = split_work(keys);
                    max_nsplit = max_nsplit.max(nsplit);
                    let t_attn = self.attention_args(plan.past_keys, visit);
                    tau_tbl[t_idx] = t_attn.tau;
                    d_past_keys[t_idx] = (plan.past_keys as u32 - base_past_keys) as u16;
                    d_first_pos[t_idx] = (first as u32 - base_first_pos) as u16;
                    d_tick[t_idx] = (plan.tick - base_tick) as u16;
                    debug_assert!(kps <= 0xFFF0 && nsplit <= 0xF);
                    partition[t_idx] = (kps as u16) | (nsplit as u16);
                    for row in &plan.rows {
                        let ch = row.channel;
                        let slot = kv_counts[ch] as usize;
                        debug_assert!(slot < 36 && total_rows - 1 - g < 256);
                        kv_rows[ch][slot] = (total_rows - 1 - g) as u8;
                        kv_key_delta[ch][slot] = match row.key {
                            Some(k) => (k as u32 - key_base) as u16,
                            None => u16::MAX,
                        };
                        kv_counts[ch] += 1;
                        row_tick[g] = t_idx as u8;
                        nsplits.push(nsplit as u32);
                        g += 1;
                    }
                }
                let kv_args = MsKvPrepareChunkArgs {
                    k_base: base_attn.k_base,
                    v_base: base_attn.v_base,
                    cs_off: base_attn.cs_off,
                    k_off: base_attn.k_off,
                    v_off: base_attn.v_off,
                    kdyn_off: base_attn.kdyn_off,
                    vdyn_off: base_attn.vdyn_off,
                    kconv_w: base_attn.kconv_w,
                    vconv_w: base_attn.vconv_w,
                    gate_off: base_attn.gate_off,
                    gstr: base_attn.gstr,
                    istr: base_attn.istr,
                    arena_stride: stride,
                    cs_ch_stride: (N_SLOT * NCH * 3) as u32,
                    key_base,
                    counts: kv_counts,
                    rows: kv_rows,
                    key_delta: kv_key_delta,
                };
                self.go_in(
                    KernelId::MsKvPrepareChunk,
                    &kv_args,
                    (NKV, MS_BATCH_CH, 1),
                    128,
                    arenas.clone(),
                    0,
                )?;
                let attn_args = MsAttnChunkArgs {
                    attn: base_attn,
                    arena_stride: stride,
                    ticks_off: 0,
                    total_rows: total_rows as u32,
                    base_past_keys,
                    base_first_pos,
                    base_tick,
                    tau: tau_tbl,
                    d_past_keys,
                    d_first_pos,
                    d_tick,
                    partition,
                    row_tick,
                };
                self.go_in(
                    KernelId::MsAttnChunk,
                    &attn_args,
                    (total_rows, max_nsplit, NKV),
                    128,
                    arenas.clone(),
                    0,
                )?;
                // Batched AttnCombineChunk across all total_rows (at most 2 launches instead of 240!).
                let mut start_g = 0usize;
                while start_g < total_rows {
                    const COMBINE_CAP: usize = 128;
                    let sub_len = (total_rows - start_g).min(COMBINE_CAP);
                    let mut cargs = CombineChunkArgs {
                        part_off: self.ar.part,
                        gate_off: self.ar.gate,
                        out_off: self.ar.attn_g,
                        arena_base: (total_rows - 1 - start_g) as u32 * stride,
                        arena_stride: stride,
                        nsplit: [0; COMBINE_CAP],
                    };
                    cargs.nsplit[..sub_len].copy_from_slice(&nsplits[start_g..start_g + sub_len]);
                    self.go_in(
                        KernelId::AttnCombineChunk,
                        &cargs,
                        (NH, sub_len, 1),
                        128,
                        arenas.clone(),
                        0,
                    )?;
                    start_g += sub_len;
                }
                self.visit += 1;
                let (mid, wo) = self.attention_output_layout(visit, cur, blocks, &mut va, pinned);
                let capture_l23 = mode == MsTickMode::Layer23Cut && visit.layer == 23;
                let proj = Seg { epi: 0, ..wo };
                if self.prefill.is_fast() && proj.wtype == T_Q8_0 && total_rows >= 2 {
                    self.mv_q8_projection(&[proj], total_rows)?;
                } else if matches!(
                    proj.wtype,
                    T_Q4_K | T_Q5_K | T_Q6_K | T_IQ3_XXS | T_IQ4_XS | T_BF16
                ) {
                    self.mv_qk_projection(&[proj], total_rows, Projection::Output)?;
                } else {
                    self.mv_rows(&[proj], total_rows)?;
                }
                if capture_l23 {
                    let (arenas, stride) = self.act_rows(total_rows);
                    let stride = stride as usize;
                    let flat = self.device.dev_ref().ms_read_act(arenas.start, total_rows * stride)?;
                    let in_off = proj.in_off as usize;
                    let out_off = proj.out_off as usize;
                    let res_off = wo.res_off as usize;
                    let mut g_idx = 0usize;
                    for plan in plans {
                        let mut tick_cuts = Vec::with_capacity(plan.rows.len());
                        for _ in &plan.rows {
                            let row_slot = total_rows - 1 - g_idx;
                            g_idx += 1;
                            let rbase = row_slot * stride;
                            let input_wo = flat[rbase + in_off..rbase + in_off + 3072].to_vec();
                            let raw_wo = flat[rbase + out_off..rbase + out_off + E].to_vec();
                            let attention_residual =
                                flat[rbase + res_off..rbase + res_off + E].to_vec();
                            let mut bank = Vec::with_capacity(blocks.len());
                            for &b in blocks.iter() {
                                let boff = Arena::vec(b) as usize;
                                bank.push(flat[rbase + boff..rbase + boff + E].to_vec());
                            }
                            tick_cuts.push(Layer23CutRow {
                                input_wo,
                                raw_wo,
                                attention_residual,
                                bank,
                            });
                        }
                        l23_cuts_per_tick.push(tick_cuts);
                    }
                    return Ok(mid);
                }
                let wo_lora = if has_imsa {
                    self.device.dev().imsa_adapter().and_then(|ad| {
                        ad.spec
                            .lora(visit, LoraSite::Wo)
                            .map(|p| (p, ad.spec.raw.lora_alpha))
                    })
                } else {
                    None
                };
                if let Some((p, alpha)) = wo_lora {
                    for g_idx in 0..total_rows {
                        self.arena_index = total_rows - 1 - g_idx;
                        self.ms_lora(p, alpha, proj.in_off, proj.out_off, self.ar.part, 1, true)?;
                    }
                }
                // Single channel-parallel AttnPostChunk launch across all 7 channels (replaces 240 launches with 1!).
                let post_args = self.ms_build_post_chunk_args(
                    flat_rows,
                    wo.out_off,
                    wo.res_off,
                    wo.cs_off,
                    wo.convw_off,
                    0,
                );
                self.go_in(
                    KernelId::MsAttnPostChunk,
                    &post_args,
                    (E / 256, MS_BATCH_CH, 1),
                    256,
                    arenas,
                    0,
                )?;
                let x = self.ffn_prep(blocks, mid, msg.is_some(), total_rows)?;
                self.router_projection(visit.layer, x, total_rows)?;
                let (out, ma) = self.route_args(visit, blocks, mid, x, &mut va, pinned);
                self.router_topk(&ma, total_rows)?;
                self.grouped_experts(visit.slot, Routed::Uniform(&ma), total_rows, total_rows)?;
                self.loopcd_after(visit, total_rows, blocks, out)?;
                Ok(out)
            })?;

        let mut hiddens_per_tick: Vec<Vec<Vec<f32>>> = Vec::new();
        if mode == MsTickMode::PreHeadHidden {
            blocks.push(cur);
            let ar = self.ar;
            self.weight = OUTPUT_SET;
            self.device.dev().bind(self.model, OUTPUT_SET)?;
            let mix = self.mix_job(
                &blocks,
                self.model.output_res_query as i32,
                1,
                &[ar.fout],
                &[self.model.output_norm as i32],
            );
            let (arenas, stride) = self.act_rows(total_rows);
            self.mix_in(KernelId::Mix, &[mix], total_rows, arenas.clone())?;
            let stride = stride as usize;
            let flat = self.device.dev_ref().ms_read_act(arenas.start, total_rows * stride)?;
            let fout = ar.fout as usize;
            let mut g_base = 0usize;
            for plan in plans {
                let n_out = plan.output_rows().len();
                let mut tick_h = Vec::with_capacity(n_out);
                for slot in 0..n_out {
                    let g_idx = g_base + plan.first_output + slot;
                    let row_slot = total_rows - 1 - g_idx;
                    let rbase = row_slot * stride + fout;
                    tick_h.push(flat[rbase..rbase + E].to_vec());
                }
                g_base += plan.rows.len();
                hiddens_per_tick.push(tick_h);
            }
        }
        self.device.dev().check_experts()?;
        self.mirror_signal_bus()?;
        Ok((hiddens_per_tick, l23_cuts_per_tick, state_cuts_per_tick))
    }

    #[allow(clippy::type_complexity)]
    fn multistream_tick_mode(
        &mut self,
        plan: &'a TickPlan,
        mode: MsTickMode,
        strict_width: Option<usize>,
    ) -> Result<(Vec<Vec<f32>>, Vec<Layer23CutRow>, Vec<StateCutRow>)> {
        let count = plan.rows.len();
        self.ms_rows = Some(&plan.rows);
        self.ms_strict_width = strict_width;
        self.reuse_experts = true;
        let ids: Vec<_> = plan.rows.iter().map(|row| row.token).collect();
        self.device.dev().stage_embedding(self.model, &ids)?;
        let has_imsa = self.device.dev().has_imsa();
        if has_imsa {
            for (i, row) in plan.rows.iter().enumerate() {
                self.arena_index = count - 1 - i;
                let (ch_emb_off, delta_off) = {
                    let ad = self.device.dev().imsa_adapter().unwrap();
                    (
                        ad.spec.offsets.channel_embedding,
                        ad.spec.embed_delta(row.token),
                    )
                };
                let range = self.act_range();
                self.device.dev().ms_embed_imsa(
                    range,
                    &Embed {
                        emb_lo: i as u32 * self.model.tok_embd.row_bytes,
                        emb_hi: 0,
                        row_bytes: 0,
                        norm_off: self.model.tok_norm,
                        out_off: Arena::vec(0),
                        token: row.token,
                        channel: row.channel as u32,
                        ch_emb_off,
                        delta_off,
                        eps: self.model.eps,
                    },
                    self.model.tok_embd.ty == inkspren_core::gguf::T_IQ4_XS,
                )?;
            }
        } else {
            self.embed_batch(count)?;
        }
        let mut l23_cuts: Vec<Layer23CutRow> = Vec::new();
        let mut state_cuts: Vec<StateCutRow> = Vec::new();
        let loop2_first_slot = N_PHYS + (LOOP_END - LOOP_START);
        let mut va = VecAlloc::new();
        let (cur, mut blocks) =
            inkspren_core::traversal::execute(|visit, cur, blocks, msg, pinned| -> Result<usize> {
                self.ms_visit = Some(visit);
                let skipped = match mode {
                    MsTickMode::Loop2Cut => visit.slot >= loop2_first_slot || visit.layer >= LOOP_END,
                    MsTickMode::CodaCut => visit.layer >= LOOP_END,
                    _ => false,
                };
                // Device boundary first: the cut captures below read the crossed-in vectors.
                if !skipped {
                    self.enter_shard(visit.layer, cur, blocks, pinned, &mut va, 0..count)?;
                }
                if mode == MsTickMode::Loop2Cut {
                    if visit.slot == loop2_first_slot {
                        state_cuts = self.capture_state_cut_rows(count, blocks, cur, msg, true)?;
                    }
                    if skipped {
                        if visit.layer % BLOCK == 0 {
                            blocks.push(cur);
                        }
                        return Ok(cur);
                    }
                }
                self.loopcd_before(visit, count, 0, blocks, cur)?;
                if mode == MsTickMode::CodaCut {
                    if visit.layer == LOOP_END {
                        state_cuts = self.capture_state_cut_rows(count, blocks, cur, None, false)?;
                    }
                    if skipped {
                        if visit.layer % BLOCK == 0 {
                            blocks.push(cur);
                        }
                        return Ok(cur);
                    }
                }
                self.bind_attention(visit.layer)?;
                let xin = self.attention_prep(cur, blocks, msg, count)?;
                self.attention_projections(count, count, visit, xin)?;
                for (i, row) in plan.rows.iter().enumerate() {
                    self.arena_index = count - 1 - i;
                    if has_imsa {
                        let ar = self.ar;
                        for (name, x, y, flags) in [
                            (LoraSite::Wq, xin[0], ar.q, 3),
                            (LoraSite::Gate, xin[0], ar.gate, 3),
                            (LoraSite::Wr, xin[0], ar.rel, 1),
                            (LoraSite::Sink, xin[0], ar.sink, 1),
                            (LoraSite::Wk, xin[1], ar.k, 1),
                            (LoraSite::Wv, xin[2], ar.v, 1),
                        ] {
                            let pair = self
                                .device
                                .dev_ref()
                                .imsa_adapter()
                                .and_then(|ad| ad.spec.lora(visit, name).map(|p| (p, ad.spec.raw.lora_alpha)));
                            if let Some((p, alpha)) = pair {
                                self.ms_lora(p, alpha, x, y, ar.part, flags, true)?;
                            }
                        }
                    }
                    let first = if self.sliding { plan.window_start } else { 0 };
                    let mut attn = self.attention_args(plan.past_keys, visit);
                    let keys = plan.past_keys - first + 1;
                    let (kps, nsplit) = split_work(keys);
                    attn.first_pos = first as u32;
                    attn.nkeys = keys as u32;
                    attn.kps = kps as u32;
                    attn.nsplit = nsplit as u32;
                    attn.ring = 0;
                    attn.cs_off += Self::ms_channel_cs(row.channel);
                    let args = MsAttnArgs {
                        attn,
                        key_write: row.key.map_or(u32::MAX, |key| key as u32),
                        tick: plan.tick,
                        ticks_off: 0,
                    };
                    self.go(KernelId::MsAttn, &args, (nsplit, NKV, 1), 128)?;
                    self.attention_combine(nsplit as u32)?;
                    let base_off = (self.act_range().start + self.ar.attn_g as usize) as u32;
                    self.device.dev().run_pre_attn_out_proj(
                        visit.layer,
                        visit.slot,
                        true,
                        base_off,
                        0,
                        1,
                    )?;
                }
                self.visit += 1;
                let (mid, wo) = self.attention_output_layout(visit, cur, blocks, &mut va, pinned);
                let capture_l23 = mode == MsTickMode::Layer23Cut && visit.layer == 23;
                // Batch `wo` across all `count` rows in ONE tiled projection instead of reading
                // the `wo` matrix `count` separate times from VRAM.
                let proj = Seg { epi: 0, ..wo };
                if self.prefill.is_fast() && proj.wtype == T_Q8_0 && count >= 2 {
                    self.mv_q8_projection(&[proj], count)?;
                } else if matches!(
                    proj.wtype,
                    T_Q4_K | T_Q5_K | T_Q6_K | T_IQ3_XXS | T_IQ4_XS | T_BF16
                ) {
                    self.mv_qk_projection(&[proj], count, Projection::Output)?;
                } else {
                    self.mv_rows(&[proj], count)?;
                }
                if capture_l23 {
                    // Single contiguous DtoH + single stream sync for all `count` rows
                    // (replaces 7 * count synchronous GPU stalls per tick).
                    let (arenas, stride) = self.act_rows(count);
                    let stride = stride as usize;
                    let flat = self.device.dev_ref().ms_read_act(arenas.start, count * stride)?;
                    let in_off = proj.in_off as usize;
                    let out_off = proj.out_off as usize;
                    let res_off = wo.res_off as usize;
                    for i in 0..count {
                        let row_slot = count - 1 - i;
                        let rbase = row_slot * stride;
                        let input_wo = flat[rbase + in_off..rbase + in_off + 3072].to_vec();
                        let raw_wo = flat[rbase + out_off..rbase + out_off + E].to_vec();
                        let attention_residual = flat[rbase + res_off..rbase + res_off + E].to_vec();
                        let mut bank = Vec::with_capacity(blocks.len());
                        for &b in blocks.iter() {
                            let boff = Arena::vec(b) as usize;
                            bank.push(flat[rbase + boff..rbase + boff + E].to_vec());
                        }
                        l23_cuts.push(Layer23CutRow {
                            input_wo,
                            raw_wo,
                            attention_residual,
                            bank,
                        });
                    }
                    // Layer 23's KV cache was already written by MsAttn above; GPU 0 runs
                    // Layer-23 post-conv + MoE FFN + final depth-mix differentiably!
                    return Ok(mid);
                }
                let wo_lora = if has_imsa {
                    self.device.dev()
                        .imsa_adapter()
                        .and_then(|ad| ad.spec.lora(visit, LoraSite::Wo).map(|p| (p, ad.spec.raw.lora_alpha)))
                } else {
                    None
                };
                for (i, row) in plan.rows.iter().enumerate() {
                    self.arena_index = count - 1 - i;
                    let mut out = wo;
                    out.cs_off += Self::ms_channel_cs(row.channel);
                    if let Some((p, alpha)) = wo_lora {
                        self.ms_lora(p, alpha, proj.in_off, proj.out_off, self.ar.part, 1, true)?;
                    }
                    self.go(
                        KernelId::AttnPostChunk,
                        &AttnPostArgs {
                            out_off: out.out_off,
                            res_off: out.res_off,
                            cs_off: out.cs_off,
                            convw_off: out.convw_off,
                            arena_stride: 0,
                            tokens: 1,
                        },
                        (E / 256, 1, 1),
                        256,
                    )?;
                }
                let x = self.ffn_prep(blocks, mid, msg.is_some(), count)?;
                self.router_projection(visit.layer, x, count)?;
                let (out, ma) = self.route_args(visit, blocks, mid, x, &mut va, pinned);
                self.router_topk(&ma, count)?;
                let routed = [ma; MAX_CHANNELS];
                self.grouped_experts(visit.slot, Routed::Rows(&routed), count, count)?;
                self.loopcd_after(visit, count, blocks, out)?;
                Ok(out)
            })?;
        let mut logits = Vec::with_capacity(plan.output_rows().len());
        match mode {
            MsTickMode::None | MsTickMode::Layer23Cut | MsTickMode::CodaCut | MsTickMode::Loop2Cut => {}
            MsTickMode::Logits => {
                blocks.push(cur);
                for (slot, output) in plan.output_rows().iter().enumerate() {
                    let row = count - 1 - plan.first_output - slot;
                    let head = if has_imsa {
                        self.ms_project_head(row, output.channel, slot, &blocks)?
                    } else {
                        self.project_head(row, &blocks)?;
                        self.device.dev().read_logits(self.ar, self.model.n_vocab)?
                    };
                    logits.push(head);
                }
            }
            MsTickMode::PreHeadHidden => {
                blocks.push(cur);
                let ar = self.ar;
                self.weight = OUTPUT_SET;
                self.device.dev().bind(self.model, OUTPUT_SET)?;
                let n_out = plan.output_rows().len();
                for slot in 0..n_out {
                    let row = count - 1 - plan.first_output - slot;
                    let region = ar.rows(row..row + 1);
                    let mix = self.mix_job(
                        &blocks,
                        self.model.output_res_query as i32,
                        1,
                        &[ar.fout],
                        &[self.model.output_norm as i32],
                    );
                    self.mix_in(KernelId::Mix, &[mix], 1, region)?;
                }
                if n_out > 0 {
                    // Single contiguous DtoH + single sync for all output rows.
                    let (arenas, stride) = self.act_rows(count);
                    let stride = stride as usize;
                    let flat = self.device.dev_ref().ms_read_act(arenas.start, count * stride)?;
                    let fout = ar.fout as usize;
                    for slot in 0..n_out {
                        let row = count - 1 - plan.first_output - slot;
                        let rbase = row * stride + fout;
                        logits.push(flat[rbase..rbase + E].to_vec());
                    }
                }
            }
        }
        let already_synced = matches!(
            mode,
            MsTickMode::Layer23Cut | MsTickMode::CodaCut | MsTickMode::Loop2Cut | MsTickMode::PreHeadHidden
        );
        if mode == MsTickMode::Logits || plan.tick % 32 == 0 {
            self.device.dev().check_experts()?;
        }
        if !already_synced {
            self.device.dev().stream.synchronize()?;
        }
        self.mirror_signal_bus()?;
        Ok((logits, l23_cuts, state_cuts))
    }

    #[allow(clippy::too_many_arguments)]
    fn ms_lora(
        &mut self,
        p: LoraPass,
        lora_alpha: f32,
        x: u32,
        y: u32,
        tmp: u32,
        flags: u32,
        b: bool,
    ) -> Result<()> {
        let args = Lora {
            a_off: p.a_off,
            b_off: p.b_off,
            in_dim: p.in_dim,
            out_dim: p.out_dim,
            rank: p.rank,
            x_off: x,
            y_off: y,
            tmp_off: tmp,
            flags,
            scale: lora_alpha / p.rank as f32,
        };
        let range = self.act_range();
        self.device.dev().ms_lora_imsa(range, &args, b)
    }

    pub(super) fn ms_controllers(&mut self, jobs: &[CtrlJob], first: usize, tokens: usize) -> Result<()> {
        let visit = self.ms_visit.unwrap();
        let ar = self.ar;
        self.ctrl_down(jobs, first, tokens)?;
        for i in 0..tokens {
            self.arena_index = i;
            for job in jobs {
                let controller = (job.ctr - 8) as u8;
                let down = self.device.dev().imsa_adapter().and_then(|ad| {
                    ad.spec
                        .lora(visit, LoraSite::Ctrl(controller, 0))
                        .map(|p| (p, ad.spec.raw.lora_alpha))
                });
                if let Some((p, alpha)) = down {
                    self.ms_lora(
                        p,
                        alpha,
                        ar.cat[(job.ctr - 8) as usize],
                        job.out_off,
                        ar.part,
                        3,
                        true,
                    )?;
                }
                let gf = self.device.dev().imsa_adapter().and_then(|ad| {
                    let g = ad.spec.lora(visit, LoraSite::Ctrl(controller, 1))?;
                    let f = ad.spec.lora(visit, LoraSite::Ctrl(controller, 2))?;
                    Some((g, f, ad.spec.raw.lora_alpha))
                });
                let (gain_b_off, forget_b_off, rank) = if let Some((g, f, alpha)) = gf {
                    self.ms_lora(g, alpha, job.out_off, 0, ar.part, 1, false)?;
                    self.ms_lora(f, alpha, job.out_off, 0, ar.part + 64, 1, false)?;
                    (g.b_off, f.b_off, g.rank)
                } else {
                    (0, 0, 0)
                };
                let args = CtrlGf {
                    gain_w: job.gain_off,
                    forget_w: job.forget_off,
                    gh_off: job.out_off,
                    tmp_gain_off: ar.part,
                    tmp_forget_off: ar.part + 64,
                    gain_b_off,
                    forget_b_off,
                    rank,
                    u_off: job.u_off,
                    m_off: job.m_off,
                    raw_off: job.res_out,
                };
                let range = self.act_range();
                self.device.dev().ms_ctrl_gf_imsa(range, &args)?;
                // Identity depth mix gives the existing 2304-wide RMSNorm.
                let mut norm = self.mix_job(&[], -1, 1, &[job.res_out], &[job.norm_w]);
                norm.n_s = 1;
                norm.s_off[0] = job.res_out;
                norm.eps = 1e-6;
                self.mix_rows(&[norm], 1)?;
            }
        }
        self.arena_index = 0;
        Ok(())
    }

    fn ms_project_head(
        &mut self,
        row: usize,
        channel: usize,
        output_slot: usize,
        states: &[usize],
    ) -> Result<Vec<f32>> {
        let ar = self.ar;
        let region = ar.rows(row..row + 1);
        self.weight = OUTPUT_SET;
        self.device.dev().bind(self.model, OUTPUT_SET)?;
        let mix = self.mix_job(
            states,
            self.model.output_res_query as i32,
            1,
            &[ar.fout],
            &[self.model.output_norm as i32],
        );
        self.mix_in(KernelId::Mix, &[mix], 1, region.clone())?;
        let out_args = {
            let ad = self.device.dev().imsa_adapter().unwrap();
            Output {
                fin_off: ar.fout,
                out_half_off: ar.finc,
                channel: channel as u32,
                output_slot: output_slot as u32,
                out_ch_emb_off: ad.spec.offsets.output_channel_embedding,
                head_rank: ad.spec.raw.out_head_rank,
                head_w1_off: ad.spec.offsets.head_w1,
                head_b1_off: ad.spec.offsets.head_b1,
                head_w2_off: ad.spec.offsets.head_w2,
            }
        };
        self.device.dev()
            .ms_prepare_output_imsa(region.clone(), &out_args)?;
        self.mv_in(
            &[Self::seg(
                &self.model.output,
                region.start as u32 + ar.finc,
                ar.logits,
            )],
            1,
            0..ar.allocation_words(),
            0,
        )?;
        let mut logits = self.device.dev().read_logits(ar, self.model.n_vocab)?;
        let hidden = self.device.dev().ms_hidden(region.start + ar.fout as usize)?;
        if let Some(ad) = self.device.dev().imsa_adapter() {
            ad.spec.patch_logits(&hidden, &mut logits);
        }
        Ok(logits)
    }
}

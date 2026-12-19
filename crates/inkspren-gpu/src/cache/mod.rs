use super::device::Device;
pub(crate) mod backing;
mod device_page;
pub(crate) use device_page::{fence_for_drop, DedicatedBuffer, DenseKv};
pub(crate) mod paged_attention;
#[cfg(feature = "serve")]
pub(crate) mod paged_prefix;
pub(crate) mod pager;
pub(crate) mod placement;
use super::model::{RuntimeModel, EXT, HD, NKV, N_SLOT};
use super::Result;
use crate::driver::Stream;
use inkspren_core::traversal::physical_layer;
pub(super) use placement::Headroom;
use placement::{DensePlan, KvShape};
use std::sync::Arc;

const HEAD_ROWS: usize = 2 * NKV;
const MIN_CAP: usize = 64;
const EXACT_CTX: usize = 65_536;

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(super) enum Encoding {
    #[default]
    Fp16,
    Kv8,
}

impl Encoding {
    pub(super) const fn vector_words(self) -> usize {
        match self {
            Self::Fp16 => HD,
            Self::Kv8 => HD / 2,
        }
    }

    pub(super) const fn row_words(self) -> usize {
        HEAD_ROWS * self.vector_words()
    }

    pub(super) const fn is_kv8(self) -> bool {
        matches!(self, Self::Kv8)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Layout {
    Elastic,
    Exact64k,
}

impl Layout {
    pub fn select(context_cap: Option<usize>, private_prefix: bool) -> Self {
        if context_cap == Some(EXACT_CTX) && !private_prefix {
            Self::Exact64k
        } else {
            Self::Elastic
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct PrefixLayout {
    pub(super) encoding: Encoding,
    slots: [(usize, usize); N_SLOT],
}

#[derive(Clone, Copy)]
pub(super) struct PrefixPlane {
    pub(super) heads: usize,
    pub(super) pitch: usize,
    pub(super) width: usize,
}

impl PrefixPlane {
    pub(super) fn words(self) -> usize {
        self.heads * self.width
    }

    pub(super) fn ranges(self) -> impl Iterator<Item = std::ops::Range<usize>> {
        (0..self.heads).map(move |head| head * self.pitch..head * self.pitch + self.width)
    }
}

pub(super) struct Geometry {
    encoding: Encoding,
    cap: [usize; 2],
    #[cfg(all(test, feature = "serve"))]
    pub growth: Vec<serde_json::Value>,
    #[cfg(all(test, feature = "serve"))]
    pub growth_d2d: u64,
    count: [usize; 2],
    slots: [(usize, usize); N_SLOT],
}

impl Geometry {
    pub fn new(model: &RuntimeModel, encoding: Encoding) -> Self {
        Self::for_layers(encoding, |layer| model.layers[layer].swa)
    }

    fn for_layers(encoding: Encoding, mut is_swa: impl FnMut(usize) -> bool) -> Self {
        let mut count = [0, 0];
        let slots = std::array::from_fn(|slot| {
            let kind = usize::from(!is_swa(physical_layer(slot)));
            let index = count[kind];
            count[kind] += 1;
            (kind, index)
        });
        Self {
            encoding,
            cap: [MIN_CAP; 2],
            #[cfg(all(test, feature = "serve"))]
            growth: Vec::new(),
            #[cfg(all(test, feature = "serve"))]
            growth_d2d: 0,
            count,
            slots,
        }
    }

    pub(super) fn encoding(&self) -> Encoding {
        self.encoding
    }

    pub fn slot(&self, index: usize) -> (u32, u32, u32) {
        let (kind, slot) = self.slots[index];
        let cap = self.cap[kind];
        let plane = NKV * self.encoding.vector_words() * cap;
        (
            (2 * slot * plane) as u32,
            ((2 * slot + 1) * plane) as u32,
            cap as u32,
        )
    }

    fn capacities(n: usize) -> [usize; 2] {
        [n.min(EXT), n]
    }

    fn elements(&self, cap: [usize; 2]) -> [usize; 2] {
        std::array::from_fn(|kind| self.count[kind] * self.encoding.row_words() * cap[kind])
    }

    pub(super) fn prefix_layout(&self) -> PrefixLayout {
        PrefixLayout {
            slots: self.slots,
            encoding: self.encoding,
        }
    }

    pub(super) fn prefix_planes(&self, pos: usize, dense_rows: usize) -> [PrefixPlane; 2] {
        let rows = [pos.min(EXT), dense_rows];
        std::array::from_fn(|i| PrefixPlane {
            heads: self.count[i] * HEAD_ROWS,
            pitch: self.cap[i] * self.encoding.vector_words(),
            width: rows[i] * self.encoding.vector_words(),
        })
    }

    /// Visits a pipeline split's shard 1 owns, as `(bank, index in bank, visit slot)`: the
    /// rows of a snapshot image that only shard 1's replica holds.
    #[cfg(feature = "serve")]
    pub(super) fn replica_rows(&self) -> impl Iterator<Item = (usize, usize, usize)> + '_ {
        (0..N_SLOT).filter_map(move |slot| {
            (inkspren_core::traversal::shard_of(physical_layer(slot)) == 1)
                .then_some((self.slots[slot].0, self.slots[slot].1, slot))
        })
    }

    #[cfg(test)]
    pub(super) fn has_prefix_room(&self, pos: usize) -> bool {
        let rows = Self::capacities(pos);
        // A wrapped SWA prefix needs its entire physical ring. For a prefix
        // shorter than the ring, the live rows begin at zero at either pitch.
        rows[0] <= self.cap[0] && rows[1] <= self.cap[1]
    }

    #[cfg(feature = "serve")]
    pub(super) fn full_cap(&self) -> usize {
        self.cap[1]
    }

    #[cfg(feature = "serve")]
    /// A live sequence for a prompt of `extent` rows; `full` is the initial capacity of the
    /// full-attention bank (the sliding bank covers the whole extent up to `EXT`).
    pub(super) fn sequence_with_full(&self, extent: usize, full: usize) -> Self {
        Self {
            encoding: self.encoding,
            cap: [extent.min(EXT), full.max(MIN_CAP)],
            count: self.count,
            slots: self.slots,
            #[cfg(test)]
            growth: Vec::new(),
            #[cfg(test)]
            growth_d2d: 0,
        }
    }

    pub(super) fn initial_sequence(&self, extent: usize) -> Self {
        self.sequence_with_full(extent, MIN_CAP)
    }

    #[cfg(all(feature = "serve", all(feature = "rocm", feature = "iq3")))]
    pub(super) fn private_tail_geometry(&self, tail_rows: usize) -> Self {
        Self {
            encoding: self.encoding,
            cap: Self::capacities(tail_rows),
            count: self.count,
            slots: self.slots,
            #[cfg(test)]
            growth: Vec::new(),
            #[cfg(test)]
            growth_d2d: 0,
        }
    }

    #[cfg(feature = "serve")]
    pub(super) fn sequence_charge(&self, required: usize, max_ctx: usize) -> usize {
        let capacity = (required + required / 16)
            .next_multiple_of(MIN_CAP)
            .min(max_ctx);
        let dense = self
            .elements(Self::capacities(capacity.max(MIN_CAP)))
            .iter()
            .sum::<usize>()
            * size_of::<u16>();
        // Token growth can double once. Reserve one partially filled tile per
        // full-attention visit, plus the two persistently pinned stages and commit buffer.
        let tile_bytes = self.encoding.row_words() * pager::TILE_ROWS * size_of::<u16>();
        dense + (2 * capacity + 2) * size_of::<i32>() + (self.count[1] + 3) * tile_bytes
    }

    pub fn allocation(&self) -> [usize; 2] {
        self.elements(self.cap)
    }

    pub fn capacities_now(&self) -> [usize; 2] {
        self.cap
    }

    pub fn is_full(&self, slot: usize) -> bool {
        self.slots[slot].0 == 1
    }

    pub fn reserve_dense(
        &mut self,
        required: usize,
        max_ctx: usize,
        device: &mut Device,
        cap: Option<usize>,
        reserve: usize,
        report: bool,
    ) -> Result<bool> {
        if self.cap[1] >= required && self.cap[0] >= required.min(EXT) {
            return Ok(true);
        }
        let preferred = required
            .checked_add(required / 16)
            .and_then(|n| n.checked_next_multiple_of(MIN_CAP))
            .ok_or(crate::CacheError::CapacityOverflow)?
            .min(max_ctx);
        let cap_rows = cap.map_or(max_ctx, |bytes| {
            bytes / (self.count[1] * self.encoding.row_words() * size_of::<u16>())
        });
        let shape = KvShape {
            heads: NKV,
            head_width: self.encoding.vector_words(),
            dtype_bytes: size_of::<u16>(),
            window_visits: self.count[0],
            full_visits: self.count[1],
            window_rows: EXT,
        };
        let mut headroom = device.cache_headroom(reserve)?;
        #[cfg(all(test, feature = "serve"))]
        let old = self.allocation();
        let plan = |headroom| {
            if required > cap_rows {
                Ok(DensePlan::Spill(placement::DenseLimit::Memory))
            } else {
                shape.plan_dense(self.cap, required, preferred.min(cap_rows), headroom)
            }
        };
        let mut selected = plan(headroom)?;
        let reclaim = device.hot_pair_bytes();
        if reclaim != 0 && plan(headroom.with_reclaim(reclaim))? != selected {
            device.release_hot_pairs()?;
            headroom = device.cache_headroom(reserve)?;
            selected = plan(headroom)?;
        }
        if report {
            let hip_fits = matches!(selected, DensePlan::Resize { .. });
            let plane_bytes = self.elements(self.cap).iter().sum::<usize>() * size_of::<u16>();
            let requested_caps = [self.cap[0].max(required.min(EXT)), self.cap[1].max(required)];
            let requested_elements = self.elements(requested_caps);
            let requested_add = requested_elements.iter().enumerate().filter(|&(i, _)| requested_caps[i] != self.cap[i]).map(|(_, n)| n * size_of::<u16>()).sum::<usize>();
            eprintln!("[ikv-dense] request={required} current_swa={} current_full={} preferred_full={preferred} requested_replacement_bytes={requested_add} minimum_peak_kv_bytes={} hip_free={} pci_free={} runtime_reserved_bytes={} allocation_attempted={hip_fits} plan={selected:?}", self.cap[0], self.cap[1], plane_bytes+requested_add, headroom.hip_free, headroom.pci_free, headroom.reserve_bytes);
        }
        let (result, _target, _extra, _outcome) = match selected {
            DensePlan::Keep => return Ok(true),
            DensePlan::Spill(reason) => (
                false,
                self.cap,
                0,
                if required > cap_rows {
                    "test_cap"
                } else {
                    match reason {
                        placement::DenseLimit::Addressing => "dense_addressing",
                        placement::DenseLimit::Memory => "device_pressure",
                    }
                },
            ),
            DensePlan::Resize {
                capacities,
                additional_bytes,
            } => {
                let ok = self.resize(device, capacities)?;
                if !ok && device.hot_pair_bytes() != 0 {
                    device.release_hot_pairs()?;
                    return self.reserve_dense(required, max_ctx, device, cap, reserve, report);
                }
                (
                    ok,
                    capacities,
                    additional_bytes,
                    if ok { "resized" } else { "hip_oom" },
                )
            }
        };
        if report {
            eprintln!("[ikv-dense] outcome={_outcome} covered={result} actual_swa={} actual_full={} allocation_succeeded={}", self.cap[0], self.cap[1], result && _outcome=="resized");
        }
        #[cfg(all(test, feature = "serve"))]
        if self.growth.len() < 512 {
            self.growth.push(serde_json::json!({
                "at_position":required,"old_full_bytes":old[1]*2,
                "new_full_bytes":self.elements(_target)[1]*2,
                "overlap_peak_bytes":old.iter().sum::<usize>()*2+_extra,
                "free_device_bytes":headroom.hip_free.min(headroom.pci_free),"outcome":_outcome
            }));
        }
        Ok(result)
    }

    #[cfg(feature = "rocm")]
    pub(super) fn recent_candidate(
        &self, device: &Device, first: usize, pos: usize, cap: usize, pager_bytes: usize,
    ) -> Result<DenseKv> {
        assert!(first <= pos && pos <= self.cap[1] && pos - first <= cap);
        let words = self.elements([self.cap[0], cap])[1];
        device.check_required_kv(pager_bytes, words * size_of::<u16>())?;
        let stream = &device.stream;
        let mut recent = DenseKv::allocate(stream, words)?
            .ok_or(crate::CacheError::AllocationFailed { buffer: "recent KV ring" })?;
        let vw = self.encoding.vector_words();
        let old_stride = self.cap[1] * vw;
        let stride = cap * vw;
        for head in 0..self.count[1] * HEAD_ROWS {
            let mut at = first;
            while at < pos {
                let ring = at % cap;
                let end = pos.min(at + cap - ring);
                let src = head * old_stride + at * vw;
                let dst = head * stride + ring * vw;
                let n = (end - at) * vw;
                stream.memcpy_dtod(
                    &device.full.buffer().slice(src..src + n),
                    &mut recent.buffer_mut().slice_mut(dst..dst + n),
                )?;
                at = end;
            }
        }
        Ok(recent)
    }

    #[cfg(feature = "rocm")]
    pub(super) fn install_recent(&mut self, device: &mut Device, recent: DenseKv, cap: usize) {
        device.invalidate_decode_graphs();
        device.full = recent;
        self.cap[1] = cap;
    }

    pub fn reserve_swa(&mut self, required: usize, device: &mut Device) -> Result<()> {
        let needed = required.min(EXT);
        if needed <= self.cap[0] {
            return Ok(());
        }
        // Pre-allocate the bounded SWA ring (`EXT` rows) once so paged/KV4 decode
        // does not reallocate `device.swa` and invalidate captured HIP graphs per step.
        if self.resize(device, [EXT, self.cap[1]])? {
            return Ok(());
        }
        if device.hot_pair_bytes() != 0 {
            device.release_hot_pairs()?;
            if self.resize(device, [EXT, self.cap[1]])? {
                return Ok(());
            }
        }
        if needed < EXT && self.resize(device, [needed, self.cap[1]])? {
            return Ok(());
        }
        Err(crate::CacheError::AllocationFailed { buffer: "live SWA ring" }.into())
    }

    #[cfg(feature = "serve")]
    pub(super) fn release_dense(&mut self, device: &mut Device) -> Result<usize> {
        if self.cap == [0, 0] {
            return Ok(0);
        }
        let before = device.swa.buffer().num_bytes() + device.full.buffer().num_bytes();
        if !self.resize(device, [0, 0])? {
            return Err(crate::CacheError::AllocationFailed { buffer: "idle KV ABI sentinels" }.into());
        }
        Ok(before - device.swa.buffer().num_bytes() - device.full.buffer().num_bytes())
    }

    // Multistream key indices count non-silent rows, not ticks. Use non-ring
    // dense storage for both banks; the schedule bounds SWA by the key's tick.
    #[cfg(any(feature = "rocm", feature = "cuda"))]
    pub(super) fn reserve_multistream(&mut self, required: usize, cap: usize, device: &mut Device) -> Result<()> {
        if self.cap[1] < required {
            let target = required.next_multiple_of(MIN_CAP).min(cap);
            if !self.resize(device, [target; 2])? {
                return Err(crate::CacheError::AllocationFailed { buffer: "multistream FP16 KV" }.into());
            }
        }
        Ok(())
    }

    pub(super) fn resize(&mut self, device: &mut Device, new: [usize; 2]) -> Result<bool> {
        let stream = &device.stream;
        let words = self.encoding.vector_words();
        let (true, swa) = resize_plane(
            stream,
            &device.swa,
            self.cap[0],
            new[0],
            self.count[0],
            words,
        )?
        else {
            return Ok(false);
        };
        let (true, full) = resize_plane(
            stream,
            &device.full,
            self.cap[1],
            new[1],
            self.count[1],
            words,
        )?
        else {
            return Ok(false);
        };
        #[cfg(all(test, feature = "serve"))]
        {
            let old = self.allocation();
            self.growth_d2d += (usize::from(swa.is_some() && new[0] > 0) * old[0]
                + usize::from(full.is_some() && new[1] > 0) * old[1])
                as u64
                * 2;
        }
        stream.synchronize()?;
        device.invalidate_decode_graphs();
        if let Some(swa) = swa {
            device.swa = swa;
        }
        if let Some(full) = full {
            device.full = full;
        }
        self.cap = new;
        Ok(true)
    }

    /// Replays on a replica `device` the growth `from -> to` that shard 0 already made: the
    /// same planes and layout, seeded from the replica's own old rows.
    pub(super) fn resize_replica(
        &mut self,
        device: &mut Device,
        from: [usize; 2],
        to: [usize; 2],
    ) -> Result<bool> {
        let current = self.cap;
        self.cap = from;
        let grown = self.resize(device, to);
        if !matches!(grown, Ok(true)) {
            self.cap = current;
        }
        grown
    }
}

fn resize_plane(
    stream: &Arc<Stream>,
    old: &DenseKv,
    from: usize,
    to: usize,
    slots: usize,
    vector_words: usize,
) -> Result<(bool, Option<DenseKv>)> {
    if from == to {
        return Ok((true, None));
    }
    let heads = slots * HEAD_ROWS;
    // Keep a non-null kernel operand even when no dense rows are addressable.
    let words = (heads * to * vector_words).max(1);
    let Some(mut new) = DenseKv::allocate(stream, words)? else {
        return Ok((false, None));
    };
    if from == 0 || to == 0 {
        return Ok((true, Some(new)));
    }
    let old = old.buffer();
    let dst = new.buffer_mut();
    for row in 0..heads {
        let begin = row * to * vector_words;
        let slice = old.slice(row * from * vector_words..(row + 1) * from * vector_words);
        stream.memcpy_dtod(&slice, &mut dst.slice_mut(begin..begin + slice.len()))?;
    }
    Ok((true, Some(new)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "serve")]
    #[test]
    fn sequence_admission_charges_encoded_dense_and_page_payload() {
        let raw = Geometry::for_layers(Encoding::Fp16, |i| i % 2 == 0);
        let kv8 = Geometry::for_layers(Encoding::Kv8, |i| i % 2 == 0);
        let extent = 1803;
        let (raw_live, kv8_live) = (raw.initial_sequence(extent), kv8.initial_sequence(extent));
        assert_eq!(kv8_live.prefix_layout(), kv8.prefix_layout());
        assert_ne!(raw_live.prefix_layout(), kv8_live.prefix_layout());
        assert_eq!(raw_live.capacities_now(), [EXT, MIN_CAP]);
        assert_eq!(raw_live.allocation(), kv8_live.allocation().map(|n| 2 * n));
        let capacity = 1920;
        let tape = (2 * capacity + 2) * size_of::<i32>();
        let dense = (kv8.count[0] * EXT + kv8.count[1] * capacity) * 2048;
        let page_allowance = (kv8.count[1] + 3) * (2 << 20);
        assert_eq!(
            kv8.sequence_charge(extent, 4096),
            dense + tape + page_allowance
        );
        assert_eq!(
            raw.sequence_charge(extent, 4096),
            2 * (dense + page_allowance) + tape
        );
    }

    #[cfg(all(feature = "serve", all(feature = "rocm", feature = "iq3")))]
    #[test]
    fn fork_tail_allocates_only_private_rows_and_preserves_visit_order() {
        let master = Geometry::for_layers(Encoding::Fp16, |i| i % 2 == 0);
        for rows in [1, 53, EXT, EXT + 31] {
            let tail = master.private_tail_geometry(rows);
            let widths = [rows.min(EXT), rows];
            assert_eq!(tail.prefix_layout(), master.prefix_layout());
            assert_eq!(
                tail.allocation(),
                std::array::from_fn(|i| master.count[i] * HEAD_ROWS * HD * widths[i])
            );
            let mut next = [0, 0];
            for visit in 0..N_SLOT {
                let family = usize::from(master.is_full(visit));
                let plane = widths[family] * NKV * HD;
                assert_eq!(
                    tail.slot(visit),
                    (
                        next[family] as u32,
                        (next[family] + plane) as u32,
                        widths[family] as u32
                    )
                );
                next[family] += 2 * plane;
            }
            assert_eq!(next, tail.allocation());
        }
    }

    #[test]
    fn packed_layout_accounts_for_k_v_scale_bits_and_live_rows() {
        let mut raw = Geometry::for_layers(Encoding::Fp16, |i| i % 2 == 0);
        let mut packed = Geometry::for_layers(Encoding::Kv8, |i| i % 2 == 0);
        raw.cap = [EXT, 2049];
        packed.cap = raw.cap;
        assert_ne!(raw.prefix_layout(), packed.prefix_layout());
        for kind in 0..2 {
            assert_eq!(raw.allocation()[kind], 2 * packed.allocation()[kind]);
        }
        for slot in 0..N_SLOT {
            let (k, v, cap) = raw.slot(slot);
            assert_eq!(packed.slot(slot), (k / 2, v / 2, cap));
        }
        let [swa, full] = packed.prefix_planes(2047, 2003);
        assert_eq!(swa.width, EXT * 64);
        assert_eq!(full.width, 2003 * 64);
        assert_eq!(full.pitch, 2049 * 64);
        assert_eq!(Encoding::Kv8.row_words() * 2, 2048);
    }

    #[test]
    fn only_explicit_ordinary_64k_selects_the_reference_wide_layout() {
        assert_eq!(Layout::select(None, false), Layout::Elastic);
        assert_eq!(Layout::select(Some(EXACT_CTX), false), Layout::Exact64k);
        assert_eq!(Layout::select(Some(EXACT_CTX), true), Layout::Elastic);
        for ctx in [MIN_CAP, EXT, EXACT_CTX - 1, EXACT_CTX + 1, 131_072] {
            assert_eq!(Layout::select(Some(ctx), false), Layout::Elastic);
        }
    }

    #[test]
    fn prompt_ceiling_and_profile_do_not_preallocate_full_history() {
        let g = Geometry::for_layers(Encoding::Fp16, |layer| layer % 2 == 0);
        assert_eq!(g.capacities_now(), [64, 64]);
        assert_eq!(
            g.allocation(),
            [g.count[0], g.count[1]].map(|n| n * HEAD_ROWS * HD * 64)
        );
    }

    #[test]
    fn compact_prefix_restrides_grown_full_heads_without_rotating_wrapped_swa() {
        let mut cache = Geometry::for_layers(Encoding::Fp16, |layer| layer % 2 == 0);
        let pos = EXT + 512;
        assert!(!cache.has_prefix_room(pos));
        cache.cap = [EXT, 1_600];
        assert!(cache.has_prefix_room(pos));
        let [swa, old_full] = cache.prefix_planes(pos, pos);
        let layout = cache.prefix_layout();
        cache.cap[1] = 2_112;
        let [wrapped, full] = cache.prefix_planes(pos, pos);
        assert_eq!(cache.prefix_layout(), layout);
        let [same_ring, dense_origin] = cache.prefix_planes(pos, 601);
        assert_eq!(same_ring.width, old_full.width.min(EXT * HD));
        assert_eq!(same_ring.words(), wrapped.words());
        assert_eq!(dense_origin.pitch, full.pitch);
        assert_eq!(dense_origin.width, 601 * HD);
        assert_eq!(
            dense_origin.words() + dense_origin.heads * (pos - 601) * HD,
            full.words()
        );
        assert_eq!(
            swa.ranges().collect::<Vec<_>>(),
            wrapped.ranges().collect::<Vec<_>>()
        );
        assert_eq!(wrapped.width, EXT * HD);
        assert_eq!(wrapped.pitch, wrapped.width);
        assert_eq!(old_full.words(), full.words());
        assert_eq!(full.ranges().nth(1), Some(2_112 * HD..(2_112 + pos) * HD));
        assert_ne!(old_full.ranges().nth(1), full.ranges().nth(1));
    }

    #[test]
    fn unwrapped_swa_packs_only_written_rows_at_either_pitch() {
        let mut cache = Geometry::for_layers(Encoding::Fp16, |layer| layer % 2 == 0);
        let pos = 512;
        cache.cap = [576, 576];
        assert!(cache.has_prefix_room(pos));
        let [first, _] = cache.prefix_planes(pos, pos);
        cache.cap = [EXT, 1_088];
        let [grown, _] = cache.prefix_planes(pos, pos);
        assert_eq!(first.words(), grown.words());
        assert_eq!(grown.width, pos * HD);
        assert_ne!(first.ranges().nth(1), grown.ranges().nth(1));
    }

    #[test]
    fn full_slots_grow_past_the_sliding_window() {
        assert_eq!(Geometry::capacities(1), [1, 1]);
        assert_eq!(Geometry::capacities(EXT), [EXT, EXT]);
        assert_eq!(Geometry::capacities(EXT + 1), [EXT, EXT + 1]);
    }
}

#[cfg(all(test, feature = "serve"))]
mod growth_tests {
    use super::{resize_plane, DenseKv, Result, HD, HEAD_ROWS, MIN_CAP};
    use crate::driver::{Buffer, Function, LaunchConfig, PushKernelArg, Stream};
    use std::sync::Arc;

    const WIDTH: usize = 16;
    const COMMITTED: usize = 592;
    const CAP: usize = 640;
    const VISITS: [usize; 2] = [40, 8];
    const HEADS: [usize; 2] = [VISITS[0] * HEAD_ROWS, VISITS[1] * HEAD_ROWS];

    fn produce(
        stream: &Stream,
        fill: &Function,
        buffer: &mut Buffer<u16>,
        plane: usize,
        cap: usize,
        start: usize,
    ) -> Result<()> {
        let (plane_id, cap, start, rows) = (plane as u32, cap as u32, start as u32, WIDTH as u32);
        let mut launch = stream.launch_builder(fill);
        launch
            .arg(buffer)
            .arg(&plane_id)
            .arg(&cap)
            .arg(&start)
            .arg(&rows);
        // The grid covers precisely the committed chunk and allocated stripe count.
        unsafe {
            launch.launch(LaunchConfig {
                grid_dim: ((rows * HD as u32).div_ceil(256), HEADS[plane] as u32, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })?;
        }
        Ok(())
    }

    fn replay(
        stream: &Arc<Stream>,
        fill: &Function,
        elastic: bool,
    ) -> Result<([Vec<u16>; 2], Vec<usize>)> {
        let initial = if elastic { MIN_CAP } else { CAP };
        let mut planes = [
            DenseKv::allocate(stream, HEADS[0] * initial * HD)?
                .ok_or(crate::CacheError::AllocationFailed { buffer: "initial SWA plane" })?,
            DenseKv::allocate(stream, HEADS[1] * initial * HD)?
                .ok_or(crate::CacheError::AllocationFailed { buffer: "initial full plane" })?,
        ];
        let mut cap = initial;
        let mut capacities = vec![initial];
        for start in (0..COMMITTED).step_by(WIDTH) {
            if start + WIDTH > cap {
                let next = cap + MIN_CAP;
                let (true, Some(swa)) = resize_plane(stream, &planes[0], cap, next, VISITS[0], HD)?
                else {
                    return Err(crate::CacheError::PlaneGrowthFailed { plane: "SWA" }.into());
                };
                let (true, Some(full)) = resize_plane(stream, &planes[1], cap, next, VISITS[1], HD)?
                else {
                    return Err(crate::CacheError::PlaneGrowthFailed { plane: "full" }.into());
                };
                stream.synchronize()?;
                planes = [swa, full];
                cap = next;
                capacities.push(cap);
            }
            for (plane, owner) in planes.iter_mut().enumerate() {
                produce(stream, fill, owner.buffer_mut(), plane, cap, start)?;
            }
        }
        assert_eq!(cap, CAP);
        let swa = stream.clone_dtoh(planes[0].buffer())?;
        let full = stream.clone_dtoh(planes[1].buffer())?;
        stream.synchronize()?;
        Ok(([swa, full], capacities))
    }

    fn compare(plane: usize, grown: &[u16], direct: &[u16]) {
        assert_eq!(grown.len(), HEADS[plane] * CAP * HD);
        assert_eq!(direct.len(), grown.len());
        for (index, (&grown, &direct)) in grown.iter().zip(direct).enumerate() {
            let (head, row, channel) = (index / (CAP * HD), index / HD % CAP, index % HD);
            let expected = if row < COMMITTED {
                (1 + (4099 * plane + 769 * head + 131 * row + 193 * channel) % 65535) as u16
            } else {
                0
            };
            assert!(grown == expected && direct == expected,
                "plane {plane}, head {head}, row {row}, channel {channel}: expected {expected}, grown {grown}, direct {direct}");
        }
    }

    #[test]
    #[ignore = "requires named exclusive gfx1201 handoff; no model is loaded"]
    fn synthetic_live_growth() -> Result<()> {
        let ctx = crate::driver::new_context(crate::driver::device_ordinal()?)?;
        crate::driver::validate_device(&ctx)?;
        let stream = ctx.new_stream()?;
        let source = r#"extern "C" __global__ void k_growth_pattern(unsigned short *dst, unsigned plane, unsigned cap,
                                                  unsigned start, unsigned rows) {
        const unsigned cell = blockIdx.x * blockDim.x + threadIdx.x;
        if (cell >= rows * 128) return;
        const unsigned head = blockIdx.y;
        const unsigned row = start + cell / 128;
        const unsigned channel = cell % 128;
        const unsigned pattern = 1 + (plane * 4099 + head * 769 + row * 131 + channel * 193) % 65535;
        dst[(head * cap + row) * 128 + channel] = static_cast<unsigned short>(pattern);
    }"#;
        let module = crate::driver::compile_module(&ctx, source)?;
        let fill = module.load_function("k_growth_pattern")?;
        let (grown, growth) = replay(&stream, &fill, true)?;
        let (direct, fixed) = replay(&stream, &fill, false)?;
        assert_eq!(growth, [64, 128, 192, 256, 320, 384, 448, 512, 576, 640]);
        assert_eq!(fixed, [640]);
        for plane in 0..2 {
            compare(plane, &grown[plane], &direct[plane]);
        }
        println!(
            "dense KV growth exact: {} live and {} unwritten u16 words per arm",
            HEADS.iter().sum::<usize>() * COMMITTED * HD,
            HEADS.iter().sum::<usize>() * (CAP - COMMITTED) * HD
        );
        Ok(())
    }
}

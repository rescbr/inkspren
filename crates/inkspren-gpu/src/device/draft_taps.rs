use super::Device;
use crate::{
    driver::{Buffer, DevicePtr, DevicePtrMut, Stream},
    model::E,
    Result,
};
use std::sync::Arc;

pub(crate) const TAP_ROW_WORDS: usize = 4 * E;

/// Implementations enqueue the complete read on the producer's stream before
/// returning. The lease is reused there by the next chunk or B1 step.
pub(crate) type Consume =
    dyn FnMut(&Arc<Stream>, usize, &[u32], &Buffer<u16>) -> Result<()> + Send;

pub(crate) struct DraftTaps {
    rows: Buffer<u16>,
    next: usize,
    consume: Box<Consume>,
}

impl DraftTaps {
    pub(crate) fn new(stream: &Arc<Stream>, capacity: usize, start: usize, consume: Box<Consume>) -> Result<Self> {
        let words = capacity.checked_mul(TAP_ROW_WORDS).filter(|&n| n > 0)
            .ok_or(crate::DraftError::InvalidTapCapacity)?;
        let rows = stream.alloc_zeros(words)?;
        Ok(Self { rows, next: start, consume })
    }

    pub(crate) fn capacity(&self) -> usize {
        self.rows.len() / TAP_ROW_WORDS
    }
}

impl Device {
    // Experimental attachment seam for a same-stream native drafter. `start`
    // may be nonzero only when the consumer already owns that exact history.
    #[allow(dead_code)]
    pub(crate) fn attach_draft_taps(
        &mut self,
        capacity: usize,
        start: usize,
        consume: Box<Consume>,
    ) -> Result<()> {
        let taps = DraftTaps::new(&self.stream, capacity, start, consume)?;
        self.remove_draft_taps()?;
        self.draft_taps = Some(taps);
        Ok(())
    }

    #[allow(dead_code)]
    pub(crate) fn remove_draft_taps(&mut self) -> Result<()> {
        if self.draft_taps.is_some() {
            self.stream.synchronize()?;
            if let Some(graph) = self.prefill_graph_mut() {
                graph.invalidate();
            }
            self.whole_decode.graphs[2..].fill_with(|| None);
            for index in [2, 3, 6, 7] {
                self.whole_decode.split_graphs[index] = None;
            }
            #[cfg(all(feature = "rocm", feature = "iq3"))]
            if let Some(v) = &mut self.whole_decode.verify {
                v.clear_graphs();
            }
            self.draft_taps = None;
        }
        Ok(())
    }

    // Rewind the retained frontier to zero after a producer reset, keeping the
    // lease and its consumer. `next` is host-side bookkeeping only: tap
    // kernels always write lease rows [0..chunk) on this stream and the
    // consumer reads them there before `next` advances. Captured graphs bake
    // the unchanged lease address, so no graph is invalidated here.
    #[allow(dead_code)]
    pub(crate) fn align_draft_taps(&mut self, pos: usize) -> Result<()> {
        if let Some(tap) = &mut self.draft_taps {
            self.stream.synchronize()?;
            tap.next = pos;
        }
        Ok(())
    }

    pub(crate) fn draft_capacity(&self) -> Option<usize> {
        let base = self.draft_taps.as_ref()?.capacity();
        Some(
            self.wide
                .as_ref()
                .and_then(|w| w.draft_taps.as_ref())
                .map_or(base, |b| b.buffer().len() / TAP_ROW_WORDS),
        )
    }

    pub(crate) fn check_draft_frontier(&self, start: usize) -> Result<()> {
        if self.draft_taps.as_ref().is_some_and(|t| t.next != start) {
            return Err(crate::DraftError::MissingAcceptedHistory.into());
        }
        Ok(())
    }

    pub(crate) fn draft_taps_address_at(&self, row_offset: usize, rows: usize) -> [u32; 2] {
        let tap = self.draft_taps.as_ref().unwrap();
        let buf = self
            .wide
            .as_ref()
            .and_then(|w| w.draft_taps.as_ref())
            .map_or(&tap.rows, |b| b.buffer());
        assert!(rows > 0 && row_offset + rows <= buf.len() / TAP_ROW_WORDS);
        let base = crate::driver::address(buf.device_ptr(&self.stream).0);
        let address = base + (row_offset * TAP_ROW_WORDS * size_of::<u16>()) as u64;
        [address as u32, (address >> 32) as u32]
    }

    /// Lease rows `0..rows`, tap `tap` only, of this device's tap buffer as a split crossing
    /// group `(address, words per row, rows, stride)`: bf16 rows of `4 * E`, so `E / 2` words
    /// per tap and `2 * E` per row. `None` without taps or when `rows` exceed the lease.
    #[cfg(all(feature = "rocm", feature = "iq3"))]
    pub(crate) fn tap_group(&self, rows: u32, tap: u8, row_offset: usize) -> Option<crate::schedule::split::Group> {
        let lease = self.draft_taps.as_ref()?;
        let buf = self.wide.as_ref().and_then(|w| w.draft_taps.as_ref()).map_or(&lease.rows, |b| b.buffer());
        (rows > 0 && row_offset + rows as usize <= buf.len() / TAP_ROW_WORDS).then(|| {
            let base = crate::driver::address(buf.device_ptr(&self.stream).0)
                + ((row_offset * TAP_ROW_WORDS + tap as usize * E) * size_of::<u16>()) as u64;
            (base, (E / 2) as u32, rows, (2 * E) as u32)
        })
    }

    pub(crate) fn publish_draft(&mut self, start: usize, ids: &[u32]) -> Result<()> {
        self.publish_draft_at(start, ids, 0)
    }

    pub(crate) fn publish_draft_at(
        &mut self,
        start: usize,
        ids: &[u32],
        row_offset: usize,
    ) -> Result<()> {
        self.check_draft_frontier(start)?;
        if let Some(tap) = &mut self.draft_taps {
            let buf = self
                .wide
                .as_mut()
                .and_then(|w| w.draft_taps.as_mut())
                .map_or(&mut tap.rows, |b| b.buffer_mut());
            if row_offset != 0 {
                let words = ids.len() * TAP_ROW_WORDS;
                let src_start = row_offset * TAP_ROW_WORDS;
                assert!(src_start >= words && src_start + words <= buf.len());
                // Disjoint device-to-device copy via raw pointers on the same stream.
                let (ptr, _guard) = buf.device_ptr_mut(&self.stream);
                let dst = crate::driver::address(ptr) as *mut std::ffi::c_void;
                let src = (crate::driver::address(ptr) + (src_start * size_of::<u16>()) as u64)
                    as *const std::ffi::c_void;
                let status = unsafe {
                    rocmrc::hip::sys::hipMemcpyAsync(
                        dst,
                        src,
                        words * size_of::<u16>(),
                        rocmrc::hip::sys::hipMemcpyKind::hipMemcpyDeviceToDevice,
                        self.stream.hip_stream(),
                    )
                };
                if status != rocmrc::hip::sys::hipError_t::hipSuccess {
                    return Err(crate::driver::Error(status).into());
                }
            }
            (tap.consume)(&self.stream, start, ids, buf)?;
            tap.next += ids.len();
        }
        Ok(())
    }
}

use crate::cache::{
    backing::PageBacking,
    pager::{TILE_ROWS, V8_WORDS},
    Encoding,
};
use crate::device::{PrefixShape, PrefixState};
use crate::model::N_SLOT;
use crate::{Engine, Result};
use std::{io, ops::Range};

pub(crate) struct CheckpointShape {
    pub(crate) dense: PrefixShape,
    packed_pages: [u32; N_SLOT],
    has_wht: bool,
}

/// Host-only checkpoint. Tail offsets follow the sequence encoding. Sealed
/// V8 tiles retain their original bytes at the front of the FP16 tile envelope.
pub(crate) struct Checkpoint {
    dense: PrefixState,
    pages: Box<[u16]>,
    #[cfg(feature = "rocm")]
    wht: Option<crate::cache::pager::wht::WhtSnapshot>,
}

impl Checkpoint {
    pub(crate) fn bytes(&self) -> usize {
        #[cfg(feature = "rocm")]
        let wht_bytes = self.wht.as_ref().map_or(0, |w| w.bytes());
        #[cfg(not(feature = "rocm"))]
        let wht_bytes = 0;
        self.dense.bytes() + size_of_val(&*self.pages) + wht_bytes
    }

    pub(crate) fn write_parked(&self, out: &mut PageBacking) -> io::Result<()> {
        #[cfg(feature = "rocm")]
        if self.wht.is_some() {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "WHT sparse KV4 checkpoints park in RAM only",
            ));
        }
        self.dense.write_parked(out)?;
        out.append(&self.pages)?;
        Ok(())
    }
}

pub(crate) enum Restore<'a> {
    Ram(&'a Checkpoint),
    Disk(&'a PageBacking),
}

#[derive(Debug, Eq, PartialEq)]
pub(crate) enum Restored {
    Ready,
    NoRoom,
    Incompatible,
    Unreadable,
    Cancelled,
}

fn tail_range(visit: usize, rows: usize, encoding: Encoding) -> Range<usize> {
    let words = rows * encoding.row_words();
    visit * words..(visit + 1) * words
}

impl Engine {
    pub(crate) fn can_capture_checkpoint(&self) -> bool {
        if self.device.implants.prefill_mutates_signal_state() {
            return false;
        }
        #[cfg(feature = "rocm")]
        {
            true
        }
        #[cfg(not(feature = "rocm"))]
        {
            self.pager.as_ref().is_none_or(|pager| pager.wht.is_none())
        }
    }

    pub(crate) fn checkpoint_size(&self, pos: usize) -> usize {
        #[cfg(feature = "rocm")]
        if let Some(pool) = self.pager.as_ref().and_then(|p| p.wht.as_ref()) {
            let dense_rows = self.snapshot_dense_rows(pos).unwrap_or(0);
            let shape = self.device.prefix_shape_at(&self.cache, pos, dense_rows);
            return self.device.prefix_state_bytes_at(&self.cache, shape) + pool.snapshot_bytes();
        }
        // Every full visit saves the same logical rows regardless of placement.
        self.device.prefix_state_bytes(&self.cache, pos)
    }

    pub(crate) fn capture_checkpoint(
        &self,
        pos: usize,
        cancelled: &impl Fn() -> bool,
    ) -> Result<Option<(CheckpointShape, Checkpoint)>> {
        if !self.can_capture_checkpoint() {
            return Ok(None);
        }
        #[cfg(feature = "rocm")]
        if let Some(pool) = self.pager.as_ref().and_then(|p| p.wht.as_ref()) {
            let Some(dense_rows) = self.snapshot_dense_rows(pos) else {
                return Ok(None);
            };
            let shape = self.device.prefix_shape_at(&self.cache, pos, dense_rows);
            let wht = pool.capture_snapshot(&self.device)?;
            if cancelled() {
                return Ok(None);
            }
            let dense = self.device.capture_prefix_at(&self.cache, shape)?;
            if cancelled() {
                return Ok(None);
            }
            return Ok(Some((
                CheckpointShape {
                    dense: shape,
                    packed_pages: [0; N_SLOT],
                    has_wht: true,
                },
                Checkpoint {
                    dense,
                    pages: Box::new([]),
                    wht: Some(wht),
                },
            )));
        }
        let mut shape = self.device.prefix_shape(&self.cache, pos);
        if let Some(pager) = &self.pager {
            shape.dense_rows = pager.resident_rows;
        }
        let rows = shape.pos - shape.dense_rows;
        let encoding = self.cache.encoding();
        let visits = (0..N_SLOT).filter(|&s| self.cache.is_full(s));
        let mut pages =
            vec![0; tail_range(visits.clone().count(), rows, encoding).start].into_boxed_slice();
        let mut packed_pages = [0; N_SLOT];
        if let Some(pager) = &self.pager {
            for (visit, slot) in visits.enumerate() {
                packed_pages[slot] = pager.packed_pages(slot) as u32;
                pager.check_start(slot, pos)?;
                if !pager.export_rows(
                    &self.device,
                    slot,
                    &mut pages[tail_range(visit, rows, encoding)],
                    cancelled,
                )? {
                    return Ok(None);
                }
            }
        }
        if cancelled() {
            return Ok(None);
        }
        let mut dense = self.device.capture_prefix_at(&self.cache, shape)?;
        // A split holds each visit's rows on its own shard: fold shard 1's half in.
        if let Some(second) = self.split.as_ref() {
            let replica = second.device.capture_prefix_at(&self.cache, shape)?;
            dense.merge_replica(&replica, &self.cache);
        }
        if cancelled() {
            return Ok(None);
        }
        Ok(Some((
            CheckpointShape {
                dense: shape,
                packed_pages,
                has_wht: false,
            },
            Checkpoint {
                dense,
                pages,
                #[cfg(feature = "rocm")]
                wht: None,
            },
        )))
    }

    pub(crate) fn checkpoint_compatible(&self, checkpoint: &CheckpointShape) -> bool {
        let policy = self.pager_policy;
        let shape = &checkpoint.dense;
        if checkpoint.has_wht {
            #[cfg(feature = "rocm")]
            return !self.device.implants.prefill_mutates_signal_state()
                && shape.encoding() == self.cache.encoding()
                && shape.pos <= self.position_limit()
                && !policy.contiguous_only;
            #[cfg(not(feature = "rocm"))]
            return false;
        }
        !self.device.implants.prefill_mutates_signal_state()
            && shape.encoding() == self.cache.encoding()
            && (!policy.contiguous_only || shape.pos == shape.dense_rows)
            && policy
                .contiguous_cap
                .is_none_or(|cap| shape.dense_rows <= cap)
            && (policy.v8_on_spill || checkpoint.packed_pages.iter().all(|&n| n == 0))
    }

    pub(crate) fn restore_checkpoint(
        &mut self,
        checkpoint: &CheckpointShape,
        source: Restore<'_>,
        cancelled: &impl Fn() -> bool,
    ) -> Result<Restored> {
        assert!(self.pager.is_none());
        let shape = &checkpoint.dense;
        if !self.checkpoint_compatible(checkpoint) {
            return Ok(Restored::Incompatible);
        }
        #[cfg(feature = "rocm")]
        if checkpoint.has_wht {
            let Restore::Ram(state) = source else {
                return Ok(Restored::Unreadable);
            };
            let Some(wht_snap) = &state.wht else {
                return Ok(Restored::Incompatible);
            };
            if cancelled() {
                return Ok(Restored::Cancelled);
            }
            use crate::cache::pager::wht::{Pool, Selection, RECENT_ROWS};
            let pos = shape.pos;
            let encoding = self.cache.encoding();
            self.device.stream.synchronize()?;
            self.reserve_token_tape(pos)?;
            self.cache.reserve_swa(pos, &mut self.device)?;
            self.device.release_hot_pairs()?;
            self.device.load_paged(encoding, false)?;
            self.device.load_wht()?;
            if wht_snap.has_recent {
                let [swa, full] = self.cache.capacities_now();
                if full != RECENT_ROWS {
                    let target_swa = swa.max(pos.min(crate::model::EXT));
                    if !self.cache.resize(&mut self.device, [target_swa, RECENT_ROWS])? {
                        return Ok(Restored::NoRoom);
                    }
                }
            }
            let full_count = (0..N_SLOT).filter(|&s| self.cache.is_full(s)).count();
            let mut pager = crate::cache::pager::Pager::new(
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
            if wht_snap.has_recent {
                pool.enable_recent(&self.device, overhead + pool.allocation())?;
            }
            if cancelled() {
                return Ok(Restored::Cancelled);
            }
            self.device.restore_prefix_state(&self.cache, &state.dense)?;
            pool.restore_snapshot(&self.device, overhead, wht_snap)?;
            pager.wht = Some(pool);
            self.pager = Some(pager);
            return Ok(Restored::Ready);
        }
        let encoding = self.cache.encoding();
        let rows = shape.pos - shape.dense_rows;
        // Restore a dense image even if the request's total extent won't fit.
        // For a page-bearing image reserve only the original logical origin;
        // normal pager placement owns all history after that boundary.
        self.reserve(shape.dense_rows)?;
        if shape.dense_rows > self.cache.full_cap() {
            return Ok(Restored::NoRoom);
        }
        self.cache.reserve_swa(shape.pos, &mut self.device)?;
        self.reserve_token_tape(shape.pos)?;
        if !self.device.prefix_shape_fits(&self.cache, shape) {
            return Ok(Restored::Incompatible);
        }
        if cancelled() {
            return Ok(Restored::Cancelled);
        }
        let visits = (0..N_SLOT).filter(|&s| self.cache.is_full(s)).count();
        let total = self.checkpoint_size(shape.pos);
        let page_bytes = tail_range(visits, rows, encoding).start * size_of::<u16>();
        let dense_bytes = total - page_bytes;
        // Each shard takes the same image: only its own visits' rows are ever read.
        let replica = |engine: &mut Self| -> Result<bool> {
            match engine.split.as_mut() {
                None => Ok(true),
                Some(split) => match source {
                    Restore::Ram(state) => {
                        split.device.restore_prefix_state(&engine.cache, &state.dense)?;
                        Ok(true)
                    }
                    Restore::Disk(file) => {
                        split.device.restore_parked_prefix(&engine.cache, shape, file, cancelled)
                    }
                },
            }
        };
        match source {
            Restore::Ram(state) => self
                .device
                .restore_prefix_state(&self.cache, &state.dense)?,
            Restore::Disk(file) => {
                if file.len_bytes() != total as u64
                    || !self
                        .device
                        .restore_parked_prefix(&self.cache, shape, file, cancelled)?
                    || !replica(self)?
                {
                    return Ok(if cancelled() {
                        Restored::Cancelled
                    } else {
                        Restored::Unreadable
                    });
                }
            }
        }
        if rows == 0 {
            return Ok(Restored::Ready);
        }
        let mut pager = self.start_pager(shape.dense_rows)?;
        let mut scratch = match source {
            Restore::Ram(_) => Vec::new(),
            Restore::Disk(_) => vec![0; rows.min(TILE_ROWS) * encoding.row_words()],
        };
        for (visit, slot) in (0..N_SLOT).filter(|&s| self.cache.is_full(s)).enumerate() {
            let words = tail_range(visit, rows, encoding);
            for (index, offset) in (0..rows).step_by(TILE_ROWS).enumerate() {
                if cancelled() {
                    return Ok(Restored::Cancelled);
                }
                let packed = index < checkpoint.packed_pages[slot] as usize;
                let count = if packed {
                    V8_WORDS
                } else {
                    (rows - offset).min(TILE_ROWS) * encoding.row_words()
                };
                let start = words.start + offset * encoding.row_words();
                let tile = match source {
                    Restore::Ram(state) => &state.pages[start..start + count],
                    Restore::Disk(file) => {
                        let scratch = &mut scratch[..count];
                        if file
                            .read((dense_bytes + start * size_of::<u16>()) as u64, scratch)
                            .is_err()
                        {
                            return Ok(Restored::Unreadable);
                        }
                        scratch
                    }
                };
                let position = shape.dense_rows + offset;
                if packed {
                    if !pager.import_v8(&self.device, slot, position, tile)? {
                        drop(pager);
                        self.reset()?;
                        return Ok(Restored::NoRoom);
                    }
                } else {
                    pager.import_rows(&self.device, slot, position, tile)?;
                }
            }
            pager.check_start(slot, shape.pos)?;
        }
        if self.pager_policy.v8_on_spill {
            pager.enable_v8();
        }
        self.pager = Some(pager);
        Ok(Restored::Ready)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn visit_tail_ranges_never_include_padding_or_dense_rows() {
        let rows = TILE_ROWS + 17;
        for encoding in [Encoding::Fp16, Encoding::Kv8] {
            for visit in 0..8 {
                let range = tail_range(visit, rows, encoding);
                assert_eq!(range.len(), rows * encoding.row_words());
                assert_eq!(range.end, tail_range(visit + 1, rows, encoding).start);
                assert_eq!(tail_range(visit, 0, encoding), 0..0);
            }
        }
    }
}

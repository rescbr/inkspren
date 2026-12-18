use crate::{
    cache::DedicatedBuffer,
    model::{RuntimeModel, EMBED_SET},
    Result,
};
use crate::driver::{Buffer, HostBuffer, HostPrefix, Stream};
use std::sync::Arc;

enum Tile {
    Ordinary(Buffer<u8>),
    Dedicated(DedicatedBuffer<u8>),
}

pub(crate) struct EmbeddingStage {
    scalar: HostBuffer<u8>,
    batch: HostBuffer<u8>,
    /// Round-robin batch buffers for schedulers that enqueue several chunks before their
    /// uploads run (empty: only `batch`, which waits for its previous upload on reuse).
    ring: Vec<HostBuffer<u8>>,
    ring_next: usize,
    /// Scalar (decode step) slots besides the first: staggered decode keeps several steps in
    /// flight, each with its own pinned upload buffer and tile row (`slot * row_bytes`).
    scalar_ring: Vec<HostBuffer<u8>>,
    scalar_next: usize,
    tile: Tile,
}

impl EmbeddingStage {
    pub(crate) fn new(stream: &Arc<Stream>, batch_bytes: usize, row_bytes: usize) -> Result<Self> {
        Self::with_tile(stream, batch_bytes, row_bytes, || {
            Ok(Tile::Ordinary(stream.alloc_zeros(batch_bytes)?))
        })
    }

    pub(crate) fn dedicated(
        stream: &Arc<Stream>,
        batch_bytes: usize,
        row_bytes: usize,
        tile: DedicatedBuffer<u8>,
    ) -> Result<Self> {
        Self::with_tile(stream, batch_bytes, row_bytes, || Ok(Tile::Dedicated(tile)))
    }

    fn with_tile(
        stream: &Arc<Stream>,
        batch_bytes: usize,
        row_bytes: usize,
        tile: impl FnOnce() -> Result<Tile>,
    ) -> Result<Self> {
        let pinned = |bytes| -> Result<_> {
            let mut buffer =
                unsafe { crate::driver::alloc_pinned::<u8>(stream.context(), bytes)? };
            // A short chunk fills only the prefix of its pinned allocation.
            unsafe { buffer.as_mut_ptr()?.write_bytes(0, bytes) };
            Ok(buffer)
        };
        Ok(Self {
            scalar: pinned(row_bytes.next_multiple_of(4)
                + if cfg!(all(feature = "rocm", feature = "iq3")) { 32 } else { 0 })?,
            batch: pinned(batch_bytes)?,
            ring: Vec::new(),
            ring_next: 0,
            scalar_ring: Vec::new(),
            scalar_next: 0,
            tile: tile()?,
        })
    }

    pub(crate) fn tile(&self) -> &Buffer<u8> {
        match &self.tile {
            Tile::Ordinary(tile) => tile,
            Tile::Dedicated(tile) => tile.buffer(),
        }
    }

    /// Uploads cycle through `stages` - 1 extra pinned batch buffers besides `batch`.
    pub(crate) fn set_ring(&mut self, stream: &Arc<Stream>, stages: usize) -> Result<()> {
        if self.ring.len() != stages.saturating_sub(1) {
            self.ring.clear();
            for _ in 1..stages {
                let mut buffer = unsafe { crate::driver::alloc_pinned::<u8>(stream.context(), self.batch.len())? };
                unsafe { buffer.as_mut_ptr()?.write_bytes(0, self.batch.len()) };
                self.ring.push(buffer);
            }
        }
        Ok(())
    }

    /// Uploads of single decode steps cycle through `slots` tile rows (pinned buffers too);
    /// `upload_step` returns the address of the row it used, and `last_slot` its index.
    pub(crate) fn set_scalar_ring(&mut self, stream: &Arc<Stream>, slots: usize, row_bytes: usize) -> Result<()> {
        if self.scalar_ring.len() != slots.saturating_sub(1) {
            self.scalar_ring.clear();
            let bytes = self.scalar.len();
            for _ in 1..slots {
                let mut buffer = unsafe { crate::driver::alloc_pinned::<u8>(stream.context(), bytes)? };
                unsafe { buffer.as_mut_ptr()?.write_bytes(0, bytes) };
                self.scalar_ring.push(buffer);
            }
        }
        let tile_bytes = match &self.tile {
            Tile::Ordinary(tile) => tile.len(),
            Tile::Dedicated(tile) => tile.buffer().len(),
        };
        if slots * Self::step_stride(row_bytes, 8) > tile_bytes {
            return Err(crate::ScheduleError::UnsupportedOption {
                option: "INKSPREN_STAGGERED_DECODE",
                requirement: "the embedding stage has too few rows for that many steps in flight",
            }
            .into());
        }
        Ok(())
    }

    /// Tile offset of scalar slot `slot` whose step carries `meta_words` metadata words.
    pub(crate) fn step_offset(slot: usize, row_bytes: usize, meta_words: usize) -> usize {
        slot * Self::step_stride(row_bytes, meta_words)
    }

    /// Tile bytes per scalar slot: the row and the step metadata trailing it.
    pub(crate) fn step_stride(row_bytes: usize, meta_words: usize) -> usize {
        row_bytes + meta_words * 4
    }

    /// Tile row the last single-step upload used.
    pub(crate) fn last_slot(&self) -> usize {
        self.scalar_next
    }

    pub(crate) fn retire(self) -> Result<()> {
        if let Tile::Dedicated(tile) = self.tile {
            tile.retire()?;
        }
        Ok(())
    }

    pub(crate) fn upload(
        &mut self,
        stream: &Arc<Stream>,
        model: &RuntimeModel,
        ids: &[u32],
    ) -> Result<()> {
        self.upload_inner(stream, model, ids, &[]).map(|_| ())
    }

    #[cfg(all(feature = "rocm", feature = "iq3"))]
    pub(crate) fn upload_step(
        &mut self,
        stream: &Arc<Stream>,
        model: &RuntimeModel,
        token: u32,
        meta: [u32; 8],
    ) -> Result<[u32; 2]> {
        use crate::driver::DevicePtr;
        let offset = self.upload_inner(stream, model, &[token], &meta)? as u64;
        let address = crate::driver::address(self.tile().device_ptr(stream).0) + offset;
        Ok([address as u32, (address >> 32) as u32])
    }

    fn upload_inner(
        &mut self,
        stream: &Arc<Stream>,
        model: &RuntimeModel,
        ids: &[u32],
        meta: &[u32],
    ) -> Result<usize> {
        let stride = model.tok_embd.row_bytes as usize;
        let table = model.weights[EMBED_SET].packed_span(
            &model.g,
            model.tok_embd.off as usize,
            model.tok_embd.rows as usize * stride,
        );
        let mut slot = 0;
        let host = if ids.len() == 1 && !meta.is_empty() && !self.scalar_ring.is_empty() {
            slot = (self.scalar_next + 1) % (self.scalar_ring.len() + 1);
            self.scalar_next = slot;
            if slot == 0 {
                &mut self.scalar
            } else {
                &mut self.scalar_ring[slot - 1]
            }
        } else if ids.len() == 1 {
            &mut self.scalar
        } else if self.ring.is_empty() {
            &mut self.batch
        } else {
            self.ring_next = (self.ring_next + 1) % self.ring.len();
            &mut self.ring[self.ring_next]
        };
        let host_bytes = host.as_mut_slice()?;
        gather(table, stride, ids, host_bytes);
        let bytes = ids.len() * stride;
        let meta_offset = bytes.next_multiple_of(4);
        let upload_bytes = if meta.is_empty() {
            bytes
        } else {
            assert_eq!(ids.len(), 1);
            let end = meta_offset + std::mem::size_of_val(meta);
            for (slot, word) in host_bytes[meta_offset..end].chunks_exact_mut(4).zip(meta) {
                slot.copy_from_slice(&word.to_le_bytes());
            }
            end
        };
        let tile = match &mut self.tile {
            Tile::Ordinary(tile) => tile,
            Tile::Dedicated(tile) => tile.buffer_mut(),
        };
        // Only the gathered rows travel; no kernel reads the tile past this chunk.
        // A step's metadata trails its row, so stepped rows are `step_row_bytes` apart:
        // the next row's upload must not overwrite this step's metadata (staggered decode).
        let offset = slot * Self::step_stride(stride, meta.len());
        stream.memcpy_htod(&HostPrefix(host, upload_bytes), &mut tile.slice_mut(offset..))?;
        Ok(offset + meta_offset)
    }
}

fn gather(table: &[u8], stride: usize, ids: &[u32], dst: &mut [u8]) {
    for (&id, row) in ids
        .iter()
        .zip(dst[..ids.len() * stride].chunks_exact_mut(stride))
    {
        let first = id as usize * stride;
        row.copy_from_slice(&table[first..first + stride]);
    }
}

#[cfg(test)]
mod tests {
    use super::gather;

    #[test]
    fn gathers_first_last_and_repeated_packed_rows_without_touching_tail() {
        let table = [0, 128, 255, 1, 129, 254, 2, 130, 253];
        let mut tile = [7; 12];
        gather(&table, 3, &[2, 0, 2], &mut tile);
        assert_eq!(tile, [2, 130, 253, 0, 128, 255, 2, 130, 253, 7, 7, 7]);
        gather(&table, 3, &[1], &mut tile[..3]);
        assert_eq!(&tile[..6], &[1, 129, 254, 0, 128, 255]);
    }
}

use super::{Device, RuntimeModel, WeightStorage};
use crate::{decode_graph::DecodeGraph, Result};

#[cfg(all(feature = "rocm", feature = "iq3"))]
use crate::schedule::verify_graph::{VerifyKey, WIDTH as VERIFY_MAX_WIDTH};

#[cfg(all(feature = "rocm", feature = "iq3"))]
pub(crate) const VERIFY_GRAPH_SLOTS: usize = VERIFY_MAX_WIDTH - 1;

#[cfg(all(feature = "rocm", feature = "iq3"))]
#[derive(Clone, Copy)]
pub(crate) struct PagedCut {
    pub slot: usize,
    pub layer: usize,
    pub weight: usize,
    pub remaining: usize,
    pub xin: [u32; 3],
}

#[cfg(all(feature = "rocm", feature = "iq3"))]
pub(crate) struct PagedVerifyGraph {
    pub segments: Vec<DecodeGraph>,
    pub cuts: Vec<PagedCut>,
}

#[cfg(all(feature = "rocm", feature = "iq3"))]
pub(crate) struct VerifyBuffers {
    // Drop executables before they can lose any of their operands.
    // Indexed by `width - 2` for widths `2..=VERIFY_MAX_WIDTH`.
    pub graphs: [Option<(VerifyKey, DecodeGraph)>; VERIFY_GRAPH_SLOTS],
    pub paged_graphs: [Option<(VerifyKey, PagedVerifyGraph)>; VERIFY_GRAPH_SLOTS],
    /// Pipeline split: the same dense trial as segment graphs, one per shard alternating.
    pub split_graphs: [Option<(VerifyKey, SegmentGraph)>; VERIFY_GRAPH_SLOTS],
    pub table: std::sync::Arc<crate::driver::Buffer<u8>>,
    pub proposals: crate::driver::Buffer<u32>,
    pub metadata: crate::driver::Buffer<u32>,
    pub receipt: crate::driver::Buffer<u32>,
    pub builds: u64,
    pub replays: u64,
}

#[cfg(all(feature = "rocm", feature = "iq3"))]
impl VerifyBuffers {
    pub(crate) fn has_graphs(&self) -> bool {
        self.graphs.iter().any(Option::is_some)
            || self.paged_graphs.iter().any(Option::is_some)
            || self.split_graphs.iter().any(Option::is_some)
    }

    pub(crate) fn clear_graphs(&mut self) {
        self.graphs = std::array::from_fn(|_| None);
        self.paged_graphs = std::array::from_fn(|_| None);
        self.split_graphs = std::array::from_fn(|_| None);
    }
}

#[cfg(all(feature = "serve", all(feature = "rocm", feature = "iq3")))]
impl VerifyBuffers {
    pub(crate) const DEVICE_BYTES: usize =
        (VERIFY_MAX_WIDTH + 8 * VERIFY_MAX_WIDTH + crate::schedule::verify_graph::RECEIPT_WORDS) * size_of::<u32>();

    pub(crate) fn for_sequence(&self, stream: &std::sync::Arc<crate::driver::Stream>) -> Result<Self> {
        Ok(Self {
            graphs: std::array::from_fn(|_| None),
            paged_graphs: std::array::from_fn(|_| None),
            split_graphs: std::array::from_fn(|_| None),
            table: self.table.clone(),
            proposals: stream.alloc_zeros(VERIFY_MAX_WIDTH)?,
            metadata: stream.alloc_zeros(8 * VERIFY_MAX_WIDTH)?,
            receipt: stream.alloc_zeros(crate::schedule::verify_graph::RECEIPT_WORDS)?,
            builds: 0,
            replays: 0,
        })
    }
}

pub(crate) struct WholeDecode {
    pub(crate) graphs: [Option<DecodeGraph>; 4],
    /// Pipeline split: per variant (same index as `graphs`) one graph per segment, captured on
    /// its own shard's stream and stitched by the host with the crossing protocol.
    /// Graphs 4.. belong to embedding tile rows 1.. (`split_slot`): staggered decode keeps
    /// one row per step in flight (at most four).
    pub(crate) split_graphs: [Option<SegmentGraph>; 4 * STAGGER_MEMBERS],
    pub(crate) enabled: bool,
    pub(crate) builds: u64,
    pub(crate) replays: u64,
    #[cfg(all(feature = "rocm", feature = "iq3"))]
    pub(crate) verify: Option<VerifyBuffers>,
}

impl Default for WholeDecode {
    fn default() -> Self {
        Self {
            graphs: std::array::from_fn(|_| None),
            split_graphs: Default::default(),
            enabled: false,
            builds: 0,
            replays: 0,
            #[cfg(all(feature = "rocm", feature = "iq3"))]
            verify: None,
        }
    }
}

impl Device {
    pub(crate) fn can_capture_whole_decode(&self) -> bool {
        self.whole_decode.enabled
            && self.wide.is_none()
            && !self.policy_armed()
            && !self.implants.has_persona()
            && match &self.weights {
                WeightStorage::Iq3 { backend, spill: None, .. } => {
                    backend.mode().uses_native(true, 1)
                }
                WeightStorage::Q4(cache) => cache
                    .resident
                    .iter()
                    .enumerate()
                    .all(|(i, s)| i == crate::model::EMBED_SET || s.is_some()),
                _ => false,
            }
    }

    /// The eager verifier also supports cold banks: routing, uploads and the
    /// expert kernels execute in order at each visit on the same stream.
    #[cfg(all(feature = "rocm", feature = "iq3"))]
    pub(crate) fn can_verify_native(&self) -> bool {
        self.wide.is_none()
            && match &self.weights {
                WeightStorage::Iq3 { backend, sets, .. } => {
                    matches!(backend.as_ref(), super::Iq3Backend::Native(_))
                        && sets[crate::model::OUTPUT_SET].is_some()
                }
                WeightStorage::Q4(cache) => cache
                    .resident
                    .iter()
                    .enumerate()
                    .all(|(i, s)| i == crate::model::EMBED_SET || s.is_some()),
            }
    }

    pub(crate) fn upload_whole_decode(
        &mut self,
        model: &RuntimeModel,
        token: u32,
        meta: [u32; 8],
    ) -> Result<[u32; 2]> {
        self.embedding.upload_step(&self.stream, model, token, meta)
    }

    /// Tile row of this shard's embedding stage that the last decode-step upload used.
    pub(crate) fn stage_slot(&self) -> usize {
        self.embedding.last_slot()
    }

    /// Decode-step uploads of this shard cycle through `slots` tile rows, one per step in
    /// flight (staggered decode); graphs are captured per row.
    #[cfg(feature = "serve")]
    pub(crate) fn set_scalar_ring(&mut self, slots: usize, row_bytes: usize) -> Result<()> {
        self.embedding.set_scalar_ring(&self.stream, slots, row_bytes)
    }

    pub(crate) fn clear_whole_decode(&mut self) -> Result<()> {
        let has_graph = self.whole_decode.has_graphs();
        if has_graph {
            self.stream.synchronize()?;
            self.whole_decode.drop_graphs();
        }
        Ok(())
    }

    // Invalidate possibly-stale captured verify graphs: their packs bake the
    // journal row0 pointer of the Verify that captured them.
    #[cfg(all(feature = "rocm", feature = "iq3"))]
    pub(crate) fn drop_verify_graph(&mut self) -> Result<()> {
        if self
            .whole_decode
            .verify
            .as_ref()
            .is_some_and(VerifyBuffers::has_graphs)
        {
            self.stream.synchronize()?;
            if let Some(v) = &mut self.whole_decode.verify {
                v.clear_graphs();
            }
        }
        Ok(())
    }

    // Capture instantiate failed before any launch: drain captured state and
    // fall back to the eager body until the device can capture again.
    #[cfg(all(feature = "rocm", feature = "iq3"))]
    pub(crate) fn drain_whole_decode(&mut self) -> Result<()> {
        self.stream.synchronize()?;
        self.whole_decode.drop_graphs();
        self.whole_decode.enabled = false;
        Ok(())
    }

    // Drain in-flight verify replays and readbacks, then drop the executable
    // and its buffers. Call before dropping the Undo journal whose row0
    // pointer the captured graph baked in.
    #[cfg(all(feature = "rocm", feature = "iq3"))]
    pub(crate) fn release_verify(&mut self) -> Result<()> {
        if self.whole_decode.verify.is_some() {
            self.stream.synchronize()?;
            self.whole_decode.verify = None;
        }
        Ok(())
    }
}

/// Most decode steps a split serve staggers (`INKSPREN_STAGGERED_DECODE`): one embedding tile
/// row and staging slot per step in flight, and a graph per whole-step variant per row.
pub(crate) const STAGGER_MEMBERS: usize = 8;

/// Slot of the stitched graph of whole-step variant `index` (at most 4) captured on embedding
/// tile row `stage` (0 unless steps are staggered).
pub(crate) const fn split_slot(index: usize, stage: usize) -> usize {
    index + 4 * stage
}

impl WholeDecode {
    pub(crate) fn has_graphs(&self) -> bool {
        let graphs = self.graphs.iter().any(Option::is_some)
            || self.split_graphs.iter().any(Option::is_some);
        #[cfg(all(feature = "rocm", feature = "iq3"))]
        let graphs = graphs || self.verify.as_ref().is_some_and(VerifyBuffers::has_graphs);
        graphs
    }

    /// Drops every captured whole-step graph (single and segmented); the caller drained the stream.
    pub(crate) fn drop_graphs(&mut self) {
        self.graphs = std::array::from_fn(|_| None);
        self.split_graphs = std::array::from_fn(|_| None);
        #[cfg(all(feature = "rocm", feature = "iq3"))]
        if let Some(v) = &mut self.verify {
            v.clear_graphs();
        }
    }
}

/// One captured forward of the pipeline split: a graph per segment (alternating shards,
/// shard 0 first) and the crossing before each segment but the first.
pub(crate) struct SegmentGraph {
    pub segments: Vec<DecodeGraph>,
    pub cuts: Vec<crate::schedule::split::Crossing>,
}

impl SegmentGraph {
    /// Launches every segment in order on its shard's stream, each after the crossing that
    /// feeds it. Host enqueues only.
    pub(crate) fn replay(
        &self,
        mut cross: impl FnMut(&crate::schedule::split::Crossing) -> Result<()>,
    ) -> Result<()> {
        let timed = std::env::var_os("INKSPREN_TRACE_SEGMENTS").is_some();
        let mut marks = std::time::Instant::now();
        let log = |what: &str, marks: &mut std::time::Instant| {
            if timed {
                eprintln!("[segment] {what} us={:.0}", marks.elapsed().as_secs_f64() * 1e6);
                *marks = std::time::Instant::now();
            }
        };
        for (cut, segment) in self.cuts.iter().zip(self.segments.iter()) {
            segment.launch()?;
            if timed {
                segment.finish();
                log(&format!("segment shard {}", segment.shard()), &mut marks);
            }
            cross(cut)?;
            if timed {
                self.segments[0].finish();
                segment.finish();
                log(&format!("crossing ->{}", cut.to), &mut marks);
            }
        }
        let last = self.segments.last().expect("a captured split forward has segments");
        last.launch()?;
        if timed {
            self.segments[0].finish();
            last.finish();
            log(&format!("segment shard {}", last.shard()), &mut marks);
        }
        Ok(())
    }
}

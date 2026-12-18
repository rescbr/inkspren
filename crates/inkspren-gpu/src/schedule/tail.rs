use super::{Step, Visit, TENSOR_QUERY_TILE};
use inkspren_core::traversal::N_PHYS;
use std::ops::Range;

impl Step<'_> {
    pub(super) fn final_tail_start(
        &self,
        visit: Visit,
        positions: &Range<usize>,
        first_readout: Option<usize>,
    ) -> usize {
        // IQ3 routing must still see every row to preserve expert arithmetic.
        if !self.model.uses_packed_iq() && self.final_dense_fast(visit, positions.end) {
            first_query(positions, first_readout)
        } else {
            positions.start
        }
    }

    pub(super) fn native_final_post_rows(
        &self,
        visit: Visit,
        positions: &Range<usize>,
        first_readout: Option<usize>,
    ) -> Option<usize> {
        (self.final_dense_fast(visit, positions.end) && self.device.dev_ref().uses_native_iq3_prefill())
            .then(|| positions.end - first_post(positions, first_readout))
    }

    fn final_dense_fast(&self, visit: Visit, end: usize) -> bool {
        #[cfg(all(feature = "rocm", feature = "iq3"))]
        if self.verifier_prefix != [0; 3] {
            return false;
        }
        self.prefill.is_fast()
            && visit.layer == N_PHYS - 1
            && visit.slot == N_PHYS - 1
            && !self.model.layers[visit.layer].swa
            && self.pager.is_none()
            && end <= self.cache.slot(visit.slot).2 as usize
    }
}

fn first_output(positions: &Range<usize>, first_readout: Option<usize>) -> usize {
    first_readout
        .unwrap_or(positions.end - 1)
        .clamp(positions.start, positions.end - 1)
}

fn first_post(positions: &Range<usize>, first_readout: Option<usize>) -> usize {
    // Each final FFN result reads three earlier expert sums. The full group
    // computes those sums before the suffix convolution reads them.
    first_output(positions, first_readout)
        .saturating_sub(3)
        .max(positions.start)
}

fn first_query(positions: &Range<usize>, first_readout: Option<usize>) -> usize {
    // Three raw taps precede each branch output. The FFN reads the attention
    // output, so six predecessor rows make any requested final row exact.
    // Preserve both the projection tile geometry and the query tensor choice.
    let needed = (first_output(positions, first_readout) - positions.start).saturating_sub(6);
    let max_skip = positions.len().saturating_sub(TENSOR_QUERY_TILE);
    positions.start + needed.min(max_skip) / TENSOR_QUERY_TILE * TENSOR_QUERY_TILE
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn intermediate_heads_widen_the_suffix_for_both_convolutions() {
        assert_eq!(first_query(&(0..256), None), 240);
        assert_eq!(first_query(&(0..256), Some(253)), 240);
        assert_eq!(first_query(&(0..256), Some(237)), 224);
        assert_eq!(first_query(&(0..256), Some(5)), 0);
        assert_eq!(first_query(&(256..261), Some(237)), 256);
        assert_eq!(first_query(&(256..261), None), 256);
    }

    #[test]
    fn final_post_suffix_reconstructs_requested_rows_and_all_taps() {
        let replay = |rows: Range<usize>, mut taps: [f32; 3]| {
            let out = rows
                .map(|pos| {
                    let y = (pos % 37) as f32 - 12.5;
                    let conv = 0.21 * taps[0] - 0.32 * taps[1] + 0.43 * taps[2] + 0.54 * y;
                    taps = [taps[1], taps[2], y];
                    ((y + conv) * 0.4472136 + pos as f32).to_bits()
                })
                .collect::<Vec<_>>();
            (out, taps.map(f32::to_bits))
        };
        assert_eq!(first_post(&(0..256), None), 252);
        assert_eq!(first_post(&(0..256), Some(237)), 234);
        assert_eq!(first_post(&(256..261), Some(237)), 256);
        let initial = [17.25, -5.5, 3.75];
        for positions in [0..256, 256..261, 7835..7886, 8100..8102, 8356..8357] {
            let (full, full_taps) = replay(positions.clone(), initial);
            for first in [
                None,
                Some(positions.start.saturating_sub(1)),
                Some((positions.end - 2).max(positions.start)),
                Some(positions.end + 1),
            ] {
                let readout = first_output(&positions, first);
                let cut = first_post(&positions, first);
                let (tail, tail_taps) = replay(cut..positions.end, initial);
                assert_eq!(full_taps, tail_taps);
                assert_eq!(full[readout - positions.start..], tail[readout - cut..]);
            }
        }
    }

    #[test]
    fn ragged_and_retained_spans_keep_the_original_tensor_partition() {
        const SPAN: usize = crate::schedule::prefill::ATTENTION_PREFILL_WIDTH;
        let origin = 7835;
        for rows in 1..=256 {
            let positions = origin..origin + rows;
            for first in [None, Some(origin - 1), Some(origin + rows / 2)] {
                let start = first_query(&positions, first);
                assert!((start - origin).is_multiple_of(TENSOR_QUERY_TILE));
                let requested = first.unwrap_or(positions.end - 1).max(origin);
                assert!(start <= requested.saturating_sub(6).max(origin));
                for old in (origin..positions.end).step_by(SPAN) {
                    let end = (old + SPAN).min(positions.end);
                    let keep = old.max(start);
                    if keep < end && keep != old {
                        assert!(end - keep >= TENSOR_QUERY_TILE);
                        assert!((keep - old).is_multiple_of(TENSOR_QUERY_TILE));
                    }
                }
            }
        }
    }
}

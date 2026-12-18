use crate::KernelId;
use super::{Range, Seg, Step};
use inkspren_core::gguf::{T_IQ3_XXS, T_IQ4_XS, T_Q4_K, T_Q5_K, T_Q6_K};
use crate::Result;

#[derive(Clone, Copy)]
pub(super) enum Projection {
    Input,
    Output,
}

fn eligible(s: &Seg) -> bool {
    let block_bytes = match s.wtype {
        T_IQ3_XXS => 98,
        T_IQ4_XS => 136,
        T_Q4_K => 144,
        T_Q5_K => 176,
        T_Q6_K => 210,
        _ => return false,
    };
    s.epi == 0
        && s.in_off.is_multiple_of(4)
        && s.w_lo.is_multiple_of(2)
        && s.nrows.is_multiple_of(64)
        && s.k.is_multiple_of(256)
        && s.row_bytes == s.k / 256 * block_bytes
}

fn covered_rows(tokens: usize, stride: u32) -> usize {
    if tokens >= 32 && stride.is_multiple_of(4) {
        tokens / 16 * 16
    } else {
        0
    }
}

impl Step<'_> {
    pub(super) fn mv_qk_projection(
        &mut self,
        segs: &[Seg],
        tokens: usize,
        kind: Projection,
    ) -> Result<()> {
        let (arenas, stride) = self.act_rows(tokens);
        let covered = covered_rows(tokens, stride);
        if covered == 0
            || self.ms_strict_width.is_some()
            || self.generation
            || !self.prefill.is_fast()
            || !self.device.dev().packed_dense()
        {
            return self.mv_qk_vector(segs, tokens, arenas, stride, kind);
        }
        let matrix;
        let segs = if segs.iter().all(eligible) {
            segs
        } else {
            let (packed, vector): (Vec<_>, Vec<_>) = segs.iter().copied().partition(eligible);
            self.mv_qk_vector(&vector, tokens, arenas.clone(), stride, kind)?;
            if packed.is_empty() {
                return Ok(());
            }
            matrix = packed;
            &matrix
        };
        // Arena rows run newest-first; the vector tail starts at the first uncovered address.
        let split = arenas.start + covered * stride as usize;
        self.mv_matrix_in(KernelId::MvQkWmma, segs, covered, arenas.start..split, stride)?;
        if covered != tokens {
            self.mv_qk_vector(segs, tokens - covered, split..arenas.end, stride, kind)?;
        }
        Ok(())
    }

    fn mv_qk_vector(
        &mut self,
        segs: &[Seg],
        tokens: usize,
        arenas: Range<usize>,
        stride: u32,
        kind: Projection,
    ) -> Result<()> {
        let _ = kind;
        if tokens >= 2 {
            self.mv_projection_tile_in::<4>(
                KernelId::MvQkProj,
                segs,
                tokens,
                0,
                arenas,
                stride,
            )
        } else {
            self.mv_in(segs, tokens, arenas, stride)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_matrix_needs_aligned_complete_tiles() {
        let q6 = Seg {
            wtype: T_Q6_K,
            nrows: 1024,
            k: 2304,
            row_bytes: 9 * 210,
            in_off: 4,
            ..Default::default()
        };
        assert!(eligible(&q6));
        assert!(eligible(&Seg {
            wtype: T_Q5_K,
            row_bytes: 9 * 176,
            ..q6
        }));
        for invalid in [
            Seg {
                wtype: inkspren_core::gguf::T_Q4_K,
                ..q6
            },
            Seg { nrows: 1023, ..q6 },
            Seg { k: 2305, ..q6 },
            Seg {
                row_bytes: q6.row_bytes + 2,
                ..q6
            },
            Seg { w_lo: 1, ..q6 },
            Seg { in_off: 1, ..q6 },
            Seg { epi: 1, ..q6 },
        ] {
            assert!(!eligible(&invalid));
        }
        for (tokens, covered) in [
            (1, 0),
            (22, 0),
            (31, 0),
            (32, 32),
            (33, 32),
            (51, 48),
            (255, 240),
            (256, 256),
        ] {
            assert_eq!(covered_rows(tokens, 4), covered);
            assert_eq!(covered_rows(tokens, 5), 0);
        }
    }
}

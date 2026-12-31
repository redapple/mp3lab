//! Table entries to lines, 8 at a time: AVX2.

use super::decoder::Decoder;
use std::arch::x86_64::*;

/// Not needed here, see `dequant.rs`.
pub struct Pair43;
impl Pair43 {
    pub fn new() -> Pair43 { Pair43 }
}

impl Decoder<'_> {
    hot! {
    /// Table entries of stream `id` to lines of lane `l`; returns the end of the lines that may
    /// not be 0.
    pub(super) fn dequant(&mut self, id: usize, l: usize) -> usize {
        let s = &self.streams[id];
        if s.bad {
            self.lines[l].fill(0.0);
            return 0;
        }
        self.fill_gains(id, 2 * s.nb_pairs as usize + 4 * s.nb_quads as usize);
        let s = &self.streams[id];
        let dst = &mut self.lines[l];
        let g = self.gains.as_ptr();
        let o = dst.as_mut_ptr();
        // SAFETY: up to 7 pairs past the end of a region are read and written, and `pairs`,
        // `tails`, `gains` and `lines` all have room for them. Values index `pow43` with at most
        // 15 + 8191.
        unsafe {
            let sign = |v: __m256i, n: i32| {
                let v = _mm256_sllv_epi32(v, _mm256_set1_epi32(n));
                _mm256_castsi256_ps(_mm256_and_si256(v, _mm256_set1_epi32(i32::MIN)))
            };
            let m15 = _mm256_set1_epi32(15);
            let one = _mm256_set1_epi32(1);
            let lo = _mm256_loadu_ps(self.pow43.as_ptr());
            let hi = _mm256_loadu_ps(self.pow43.as_ptr().add(8));
            let small = |i: __m256i| {
                _mm256_blendv_ps(
                    _mm256_permutevar8x32_ps(lo, i),
                    _mm256_permutevar8x32_ps(hi, i),
                    _mm256_castsi256_ps(_mm256_slli_epi32(i, 28)),
                )
            };
            let mut end = 0;
            for r in 0..3 {
                let start = end;
                end += s.regions[r] as usize;
                if s.table[r] == 0 {
                    dst[2 * start..2 * end].fill(0.0);
                    continue;
                }
                let lin = s.linbits[r] as i32;
                let vlin = _mm256_set1_epi32(lin);
                let mask = _mm256_set1_epi32((1 << lin) - 1);
                let mut i = start;
                while i < end {
                    let v = _mm256_cvtepu16_epi32(_mm_loadu_si128(s.pairs.as_ptr().add(i).cast()));
                    let mut x = _mm256_and_si256(_mm256_srli_epi32(v, 6), m15);
                    let mut y = _mm256_and_si256(_mm256_srli_epi32(v, 10), m15);
                    let (fx, fy);
                    if lin > 0 {
                        // from the last bit: sign of y, its linbits, sign of x, its linbits
                        let mut t = _mm256_loadu_si256(s.tails.as_ptr().add(i).cast());
                        let (nx, ny) = (_mm256_min_epi32(x, one), _mm256_min_epi32(y, one));
                        let (bx, by) = (_mm256_cmpeq_epi32(x, m15), _mm256_cmpeq_epi32(y, m15));
                        let sy = _mm256_and_si256(t, ny);
                        t = _mm256_srlv_epi32(t, ny);
                        y = _mm256_add_epi32(y, _mm256_and_si256(_mm256_and_si256(t, mask), by));
                        t = _mm256_srlv_epi32(t, _mm256_and_si256(by, vlin));
                        let sx = _mm256_and_si256(t, nx);
                        t = _mm256_srlv_epi32(t, nx);
                        x = _mm256_add_epi32(x, _mm256_and_si256(_mm256_and_si256(t, mask), bx));
                        fx = _mm256_xor_ps(_mm256_i32gather_ps::<4>(self.pow43.as_ptr(), x), sign(sx, 31));
                        fy = _mm256_xor_ps(_mm256_i32gather_ps::<4>(self.pow43.as_ptr(), y), sign(sy, 31));
                    } else {
                        fx = _mm256_xor_ps(small(x), sign(v, 17));
                        fy = _mm256_xor_ps(small(y), sign(v, 16));
                    }
                    let (a, b) = (_mm256_unpacklo_ps(fx, fy), _mm256_unpackhi_ps(fx, fy));
                    let (p, q) = (_mm256_permute2f128_ps(a, b, 0x20), _mm256_permute2f128_ps(a, b, 0x31));
                    _mm256_storeu_ps(o.add(2 * i), _mm256_mul_ps(p, _mm256_loadu_ps(g.add(2 * i))));
                    _mm256_storeu_ps(o.add(2 * i + 8), _mm256_mul_ps(q, _mm256_loadu_ps(g.add(2 * i + 8))));
                    i += 8;
                }
            }
            let mut at = 2 * end;
            let mag = _mm256_setr_epi32(25, 24, 23, 22, 25, 24, 23, 22);
            let sgn = _mm256_setr_epi32(21, 20, 19, 18, 21, 20, 19, 18);
            for q in (0..s.nb_quads as usize).step_by(2) {
                let e = |k: usize| _mm_set1_epi32(*s.quads.as_ptr().add(q + k) as i32);
                let v = _mm256_setr_m128i(e(0), e(1));
                let m = _mm256_castsi256_ps(_mm256_srai_epi32(_mm256_sllv_epi32(v, mag), 31));
                let f = _mm256_xor_ps(_mm256_loadu_ps(g.add(at)), sign(_mm256_sllv_epi32(v, sgn), 0));
                _mm256_storeu_ps(o.add(at), _mm256_and_ps(f, m));
                at += 8;
            }
            let end = 2 * end + 4 * s.nb_quads as usize;
            dst[end..].fill(0.0);
            end.min(576)
        }
    }
    }
}

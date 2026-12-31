//! Table entries to lines, 4 at a time: SSE2 and NEON.

use super::decoder::Decoder;
use super::simd;

/// By the 10 upper bits of a pair's table entry (two values below 16 and their signs), the two
/// lines before the gain.
pub struct Pair43(Box<[[f32; 2]; 1024]>);
impl Pair43 {
    pub fn new() -> Pair43 {
        Pair43(Box::new(std::array::from_fn(|i| {
            let line = |v: usize, sign: usize| (v as f64).powf(4.0 / 3.0) as f32 * if sign == 1 { -1.0 } else { 1.0 };
            [line(i & 15, i >> 8 & 1), line(i >> 4 & 15, i >> 9)]
        })))
    }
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
        // SAFETY: up to 3 pairs past the end of a region are read and written, and `pairs`, `tails`,
        // `gains` and `lines` have room for them. A table entry shifted by 6 indexes `pair43`, and
        // no value is above 15 + 8191, the last of `pow43`.
        unsafe {
            let mut end = 0;
            for r in 0..3 {
                let start = end;
                end += s.regions[r] as usize;
                if s.table[r] == 0 {
                    dst[2 * start..2 * end].fill(0.0);
                    continue;
                }
                let lin = s.linbits[r] as u32;
                if lin == 0 {
                    // both values and their signs from one entry, 2 pairs at a time
                    let pair = |i: usize| {
                        &*self.pair43.0.as_ptr().add(*s.pairs.as_ptr().add(i) as usize >> 6)
                    };
                    let mut i = start;
                    while i < end {
                        let v = simd::two_pairs(pair(i), pair(i + 1));
                        simd::store(o.add(2 * i), simd::mul(v, simd::load(g.add(2 * i))));
                        i += 2;
                    }
                    continue;
                }
                #[cfg(target_arch = "aarch64")]
                for i in (start..end).step_by(4) {
                    let v = simd::four_pairs(s.pairs.as_ptr().add(i), s.tails.as_ptr().add(i), lin, self.pow43.as_ptr());
                    for (k, v) in v.into_iter().enumerate() {
                        let at = 2 * i + 4 * k;
                        simd::store(o.add(at), simd::mul(v, simd::load(g.add(at))));
                    }
                }
                // one by one: SSE2 has no shifts by a different amount in each lane
                #[cfg(not(target_arch = "aarch64"))]
                for i in start..end {
                    let v = s.pairs[i] as u32;
                    let (mut x, mut y) = (v >> 6 & 15, v >> 10 & 15);
                    // from the last bit: sign of y, its linbits, sign of x, its linbits
                    let mut t = s.tails[i];
                    let (nx, ny) = (x.min(1), y.min(1));
                    let sy = t & ny;
                    t >>= ny;
                    if y == 15 {
                        y += t & ((1 << lin) - 1);
                        t >>= lin;
                    }
                    let sx = t & nx;
                    t >>= nx;
                    if x == 15 {
                        x += t & ((1 << lin) - 1);
                    }
                    let signed = |v: f32, sign: u32| f32::from_bits(v.to_bits() ^ sign << 31);
                    dst[2 * i] = signed(self.pow43[x as usize], sx) * *g.add(2 * i);
                    dst[2 * i + 1] = signed(self.pow43[y as usize], sy) * *g.add(2 * i + 1);
                }
            }
            let mut at = 2 * end;
            for q in 0..s.nb_quads as usize {
                simd::store(o.add(at), simd::quad(s.quads[q], simd::load(g.add(at))));
                at += 4;
            }
            dst[at..].fill(0.0);
            at.min(576)
        }
    }
    }
}

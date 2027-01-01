//! Noise shaping by frequency: one step per scale factor band, straight from the levels of the
//! bands, without a search.
//!
//! The idea is that of LC3's spectral noise shaping: take the logarithm of the band levels, smooth
//! it, add a tilt, scale it down, and let the noise follow. To that is added pre-echo control: a
//! band's level rises by a limited amount from one granule to the next.
//!
//! Less noise for tonal bands, where few lines stand out, made no difference and was left out.

use crate::tables::{BAND_LONG, PRETAB, SLEN};
use std::arch::x86_64::*;
use std::array::from_fn;

pub const BANDS: usize = 22;
/// A value for each band, and 2 that are not used: 3 vectors.
#[repr(C, align(32))]
#[derive(Clone, Copy)]
pub struct Bands<T>(pub [T; 24]);
/// Where the value of each line is among those of the bands: for 8 lines at a time, the first band,
/// and the others counted from it.
pub struct Spread { base: [u32; 72], index: [Bands8; 72] }
#[repr(C, align(32))]
#[derive(Clone, Copy)]
struct Bands8([u32; 8]);
/// A float for each band, with room to read 8 from the last one.
#[repr(C, align(32))]
#[derive(Clone, Copy)]
pub struct PerBand(pub [f32; 32]);

impl Spread {
    fn new(edge: &[usize; BANDS + 1]) -> Spread {
        let band = |line: usize| edge.iter().rposition(|&e| e <= line).unwrap() as u32;
        let base = from_fn(|i| band(8 * i));
        Spread { base, index: from_fn(|i| Bands8(from_fn(|j| band(8 * i + j) - base[i]))) }
    }
    /// The values for the 8 lines from 8 * i, for several sets at once.
    ///
    /// # Safety
    /// `i` must be below 72.
    #[inline(always)]
    pub unsafe fn get<const N: usize>(&self, i: usize, v: [&PerBand; N]) -> [__m256; N] {
        unsafe {
            let base = *self.base.get_unchecked(i) as usize;
            let index = _mm256_load_si256(self.index.as_ptr().add(i).cast());
            v.map(|v| _mm256_permutevar8x32_ps(_mm256_loadu_ps(v.0.as_ptr().add(base)), index))
        }
    }
}

/// How the steps follow the levels. Tuned with the 2f model and Zimtohrli, not by ear.
#[derive(Clone, Copy, Debug)]
pub struct Tuning {
    /// how much the step follows the level of the granule
    pub follow: f32,
    /// how much it follows the level of the band within the granule
    pub shape: f32,
    /// doublings of the step from the first band to the last
    pub tilt: f32,
    /// weight of each neighbour in the smoothing
    pub smooth: f32,
    /// bands count as no lower than this, in doublings, below the granule's level
    pub floor: f32,
    /// largest rise of a band's level between granules, in doublings
    pub attack: f32,
}

impl Tuning {
    pub const DEFAULT: Tuning = Tuning { follow: 1.0, shape: 0.65, tilt: 2.0, smooth: 0.25, floor: 5.5, attack: 0.5 };
}

pub struct Shaper {
    rate: usize,
    pub lines: Spread,
    /// -log2 of the width of each band
    narrow: Bands<f32>,
    tilt: Bands<f32>,
    pub tuning: Tuning,
    /// by bits for each factor below and from band 11: the scalefac_compress with the fewest bits
    compress: [[u8; 4]; 5],
    /// levels of the granule before, for each channel: of the bands, of all
    before: [(Bands<f32>, f32); 2],
}

/// What is asked for a granule and channel: a global_gain for each band, not rounded, and log2
/// of no less than the largest |x|^(3/4) in each band.
#[derive(Clone, Copy)]
pub struct Wanted { pub gain: Bands<f32>, pub peak: Bands<f32> }

/// Scale factors, as in the file.
#[derive(Clone, Copy)]
pub struct Factors {
    pub gain: i32,
    pub sf: [u8; 24],
    pub compress: u8,
    pub pre: bool,
    pub scale: bool,
}

impl Factors {
    /// global_gain, with `more` added, less what the factor of each band takes off.
    #[inline(always)]
    pub fn gains(&self, more: i32) -> Bands<i32> {
        let (top, pre, shift) = ((self.gain + more).min(255), -(self.pre as i32), 1 + self.scale as i32);
        let mut g = Bands([0; 24]);
        for b in 0..24 { g.0[b] = top - ((self.sf[b] as i32 + (PRE.0[b] & pre)) << shift); }
        g
    }
}

/// The preflag's addition to the scale factors.
static PRE: Bands<i32> = {
    let mut p = Bands([0; 24]);
    let mut b = 0;
    while b < 22 { p.0[b] = PRETAB[1][b] as i32; b += 1; }
    p
};

/// log2, within 0.01: the exponent, and a parabola for the fraction.
#[inline(always)]
fn log2(x: f32) -> f32 {
    let i = x.to_bits();
    let m = f32::from_bits(i & 0x7fffff | 0x3f800000);
    ((i >> 23) as i32 - 127) as f32 + (m - 1.0) * (1.3465 - 0.3465 * (m - 1.0))
}

impl Shaper {
    pub fn new(rate: usize, tuning: Tuning) -> Shaper {
        let compress = from_fn(|a| from_fn(|b| (0..16u8)
            .filter(|&c| SLEN[0][c as usize] as usize >= a && SLEN[1][c as usize] as usize >= b)
            .min_by_key(|&c| 11 * SLEN[0][c as usize] as u32 + 10 * SLEN[1][c as usize] as u32).unwrap_or(15)));
        Shaper {
            rate, lines: Spread::new(&EDGE[rate]), compress, tuning,
            narrow: Bands(from_fn(|b| if b < BANDS { -(BAND_LONG[rate][b] as f32).log2() } else { 0.0 })),
            tilt: Bands(from_fn(|b| 4.0 * tuning.tilt * (b as f32 / 21.0 - 0.5))),
            before: [(Bands([-10.0; 24]), -10.0); 2],
        }
    }

    /// `gain`: the global_gain for a band of a flat granule of middling level, `reference`.
    #[inline(never)]
    pub fn want(&mut self, x34: &[f32; 576], channel: usize, gain: f32, reference: f32) -> Wanted {
        let mut sum = Bands([1e-9f32; 24]);
        // SAFETY: built for AVX2; the edges are within 576.
        unsafe {
            match self.rate {
                0 => sums::<0>(x34, &mut sum),
                1 => sums::<1>(x34, &mut sum),
                _ => sums::<2>(x34, &mut sum),
            }
        }
        let t = self.tuning;
        let (before, all) = &mut self.before[channel];
        let mean = log2(sum.0.iter().sum::<f32>() / 576.0) * (1.0 / 0.75);
        let granule = mean.min(*all + t.attack);
        *all = mean;
        let low = granule - t.floor;
        let mut padded = [0f32; 26];
        let mut peak = Bands([0f32; 24]);
        for b in 0..24 {
            peak.0[b] = log2(sum.0[b]);
            let l = (peak.0[b] + self.narrow.0[b]) * (1.0 / 0.75);
            padded[b + 1] = l.min(before.0[b] + t.attack).max(low);
            before.0[b] = l;
        }
        padded[0] = padded[1];
        padded[BANDS + 1] = padded[BANDS];
        let base = gain + 4.0 * (t.follow * (granule - reference) - t.shape * granule);
        let (middle, side) = (4.0 * t.shape * (1.0 - 2.0 * t.smooth), 4.0 * t.shape * t.smooth);
        let mut out = Bands([0f32; 24]);
        for b in 0..24 {
            out.0[b] = base + self.tilt.0[b] + middle * padded[b + 1] + side * (padded[b] + padded[b + 2]);
        }
        Wanted { gain: out, peak }
    }

    /// The nearest scale factors and global_gain.
    #[inline(never)]
    pub fn factors(&self, w: &Wanted, finest: i32) -> Factors {
        // Scale factors only make steps smaller, so the largest step sets the gain. Bands that
        // would be all 0 need no step of their own.
        let finest = finest as f32;
        let mut want = Bands([0f32; 24]); // 0 where there is no need
        for b in 0..24 {
            // 1 - ROUND is the smallest value that does not become 0
            let empty = w.peak.0[b] - 0.1875 * (w.gain.0[b] - 210.0) < -0.75;
            want.0[b] = if empty | (b >= 21) { 0.0 } else { w.gain.0[b].max(finest) };
        }
        let mut top = finest;
        for b in 0..24 { top = if want.0[b] > top { want.0[b] } else { top }; }
        // SAFETY: both are between 0 and a few thousand.
        let whole = |v: f32| unsafe { v.to_int_unchecked::<i32>() };
        let gain = whole(top).min(255);
        let mut f = Factors { gain, sf: [0; 24], compress: 0, pre: false, scale: false };
        let high = gain as f32 * 0.5 + 0.5;
        let mut less = Bands([0i32; 24]);
        let mut short = 0;
        for b in 0..24 {
            less.0[b] = if want.0[b] > 0.0 { whole((high - want.0[b] * 0.5).max(0.0)) } else { 0 };
            short |= (less.0[b] < PRE.0[b]) as i32;
        }
        f.pre = short == 0;
        let pre = if f.pre { -1 } else { 0 };
        let tops = |less: &mut Bands<i32>, scale: i32| {
            let (mut a, mut c) = (0, 0);
            for b in 0..24 {
                let v = (((less.0[b] + scale) >> scale) - (PRE.0[b] & pre)).max(0);
                less.0[b] = v;
                a = a.max(if b < 11 { v } else { 0 });
                c = c.max(if b < 11 { 0 } else { v });
            }
            (a, c)
        };
        let all = less;
        let (mut a, mut c) = tops(&mut less, 0);
        if a > 15 || c > 7 {
            f.scale = true;
            less = all;
            tops(&mut less, 1);
            for b in 0..24 { less.0[b] = less.0[b].min(if b < 11 { 15 } else { 7 }); }
            a = a.min(15);
            c = c.min(7);
            (a, c) = (less.0[..11].iter().fold(0, |m, &v| m.max(v)).min(a), less.0[11..].iter().fold(0, |m, &v| m.max(v)).min(c));
        }
        for b in 0..24 { f.sf[b] = less.0[b] as u8; }
        let bits = |v: i32| (32 - v.leading_zeros()) as usize;
        f.compress = self.compress[bits(a)][bits(c)];
        f
    }
}

/// 1 / step^(3/4) for the global_gain of each band. Good to 1e-4, which only matters to lines that
/// close to a rounding boundary.
pub fn inverse34(gain: &Bands<i32>) -> PerBand {
    let mut r = PerBand([0.0; 32]);
    for b in 0..24 { r.0[b] = exp2((210 - gain.0[b]) as f32 * 0.1875); }
    r
}

/// 1 / step
pub fn inverse(gain: &Bands<f32>) -> PerBand {
    let mut r = PerBand([0.0; 32]);
    for b in 0..24 { r.0[b] = exp2((210.0 - gain.0[b]) * 0.25); }
    r
}

/// 2^x, within 1e-4, for x from -100 to 100.
#[inline(always)]
fn exp2(x: f32) -> f32 {
    // SAFETY: within an i32.
    let i = unsafe { (x + 127.0).to_int_unchecked::<i32>() };
    let f = x + 127.0 - i as f32;
    f32::from_bits((i << 23) as u32) * (1.0 + f * (0.695_976_1 + f * (0.224_940_4 + f * 0.079_083_5)))
}

/// First line of each band, by sampling rate.
const EDGE: [[usize; BANDS + 1]; 3] = {
    let mut e = [[0; BANDS + 1]; 3];
    let mut i = 0;
    while i < 3 * BANDS {
        let (r, b) = (i / BANDS, i % BANDS);
        e[r][b + 1] = e[r][b] + BAND_LONG[r][b] as usize;
        i += 1;
    }
    e
};

/// The sum of each band, without loops: the widths are known when compiling.
#[inline(never)]
unsafe fn sums<const R: usize>(x34: &[f32; 576], sum: &mut Bands<f32>) {
    macro_rules! each { ($($b:literal)*) => { $( sum.0[$b] += unsafe { band_sum::<R, $b>(x34) }; )* } }
    each!(0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21);
}

#[inline(always)]
unsafe fn band_sum<const R: usize, const B: usize>(x: &[f32; 576]) -> f32 {
    unsafe {
        let (from, width) = (const { EDGE[R][B] }, const { EDGE[R][B + 1] - EDGE[R][B] });
        let p = x.as_ptr().add(from);
        // the last 2, 4 or 6 lines, then the rest by 8
        let mut low = _mm_setzero_ps();
        let mut done = 0;
        if width & 4 != 0 { low = _mm_loadu_ps(p); done = 4; }
        if width & 2 != 0 { low = _mm_add_ps(low, _mm_castpd_ps(_mm_load_sd(p.add(done).cast()))); done += 2; }
        if width >= 8 {
            let mut s = _mm256_loadu_ps(p.add(done));
            done += 8;
            while done < width {
                s = _mm256_add_ps(s, _mm256_loadu_ps(p.add(done)));
                done += 8;
            }
            low = _mm_add_ps(low, _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps::<1>(s)));
        }
        let s = _mm_add_ps(low, _mm_movehl_ps(low, low));
        _mm_cvtss_f32(_mm_add_ss(s, _mm_movehdup_ps(s)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn approximations() {
        for i in -8000..8000 {
            let x = i as f32 / 100.0;
            assert!((exp2(x) / x.exp2() - 1.0).abs() < 2e-4, "{x}");
            assert!((log2(x.exp2()) - x).abs() < 0.01, "{x}");
        }
        let x: [f32; 576] = from_fn(|i| (i * i % 97) as f32);
        for r in 0..3 {
            let mut s = Bands([0.0; 24]);
            unsafe { match r { 0 => sums::<0>(&x, &mut s), 1 => sums::<1>(&x, &mut s), _ => sums::<2>(&x, &mut s) } };
            for b in 0..BANDS { assert_eq!(s.0[b], x[EDGE[r][b]..EDGE[r][b + 1]].iter().sum::<f32>()); }
        }
    }
}

//! Everything after dequantisation. Each SIMD lane is one granule of one channel:
//! 4 consecutive granules of 2 channels, or 8 of a mono file. Data is transposed once on the way
//! in and once on the way out; antialiasing, IMDCT, DCT-32 and window are plain vertical code.
//! What a granule needs from the one before is a lane shift, with a carry from the last group.

use std::arch::x86_64::*;
use std::f64::consts::PI;

pub type V = __m256;
pub const LANES: usize = 8;

#[inline(always)]
fn add(a: V, b: V) -> V { unsafe { _mm256_add_ps(a, b) } }
#[inline(always)]
fn sub(a: V, b: V) -> V { unsafe { _mm256_sub_ps(a, b) } }
#[inline(always)]
fn mul(a: V, b: V) -> V { unsafe { _mm256_mul_ps(a, b) } }
/// a * b + c
#[inline(always)]
fn fma(a: V, b: V, c: V) -> V { unsafe { _mm256_fmadd_ps(a, b, c) } }
/// c - a * b
#[inline(always)]
fn fnma(a: V, b: V, c: V) -> V { unsafe { _mm256_fnmadd_ps(a, b, c) } }
#[inline(always)]
fn set(x: f32) -> V { unsafe { _mm256_set1_ps(x) } }
#[inline(always)]
fn zero() -> V { unsafe { _mm256_setzero_ps() } }
#[inline(always)]
fn neg(a: V) -> V { unsafe { _mm256_xor_ps(a, _mm256_set1_ps(-0.0)) } }
fn lanes(f: impl Fn(usize) -> f32) -> V {
    let a: [f32; 8] = std::array::from_fn(f);
    unsafe { _mm256_loadu_ps(a.as_ptr()) }
}

/// Moves every lane to the next granule; the first ones come from the last group.
#[inline(always)]
fn shift<const CH: usize>(cur: V, prev: V) -> V {
    unsafe {
        let t = _mm256_castps_si256(_mm256_permute2f128_ps(prev, cur, 0x21));
        let c = _mm256_castps_si256(cur);
        _mm256_castsi256_ps(if CH == 2 { _mm256_alignr_epi8(c, t, 8) } else { _mm256_alignr_epi8(c, t, 12) })
    }
}

#[inline(always)]
fn transpose(r: [V; 8]) -> [V; 8] {
    unsafe {
        let a0 = _mm256_unpacklo_ps(r[0], r[1]);
        let a1 = _mm256_unpackhi_ps(r[0], r[1]);
        let a2 = _mm256_unpacklo_ps(r[2], r[3]);
        let a3 = _mm256_unpackhi_ps(r[2], r[3]);
        let a4 = _mm256_unpacklo_ps(r[4], r[5]);
        let a5 = _mm256_unpackhi_ps(r[4], r[5]);
        let a6 = _mm256_unpacklo_ps(r[6], r[7]);
        let a7 = _mm256_unpackhi_ps(r[6], r[7]);
        let b0 = _mm256_shuffle_ps(a0, a2, 0x44);
        let b1 = _mm256_shuffle_ps(a0, a2, 0xee);
        let b2 = _mm256_shuffle_ps(a1, a3, 0x44);
        let b3 = _mm256_shuffle_ps(a1, a3, 0xee);
        let b4 = _mm256_shuffle_ps(a4, a6, 0x44);
        let b5 = _mm256_shuffle_ps(a4, a6, 0xee);
        let b6 = _mm256_shuffle_ps(a5, a7, 0x44);
        let b7 = _mm256_shuffle_ps(a5, a7, 0xee);
        [
            _mm256_permute2f128_ps(b0, b4, 0x20),
            _mm256_permute2f128_ps(b1, b5, 0x20),
            _mm256_permute2f128_ps(b2, b6, 0x20),
            _mm256_permute2f128_ps(b3, b7, 0x20),
            _mm256_permute2f128_ps(b0, b4, 0x31),
            _mm256_permute2f128_ps(b1, b5, 0x31),
            _mm256_permute2f128_ps(b2, b6, 0x31),
            _mm256_permute2f128_ps(b3, b7, 0x31),
        ]
    }
}

/// Transform type of one granule.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct Block {
    pub kind: u8, // 0 long, 1 start, 2 short, 3 stop
    pub mixed: bool,
}

struct Consts {
    /// IMDCT windows with the output signs folded in, by block type (2: normal, for the long
    /// part of mixed blocks), first and second half.
    win: [[f32; 36]; 4],
    /// 12-point IMDCT, for n = 0..3: cos((2n + 1) pi / 24) and sin, then times (-1)^n
    short: [[f32; 4]; 3],
    win12: [f32; 12], // signs folded in
    cs: [f32; 8],
    ca: [f32; 8],
    cos: [f32; 9], // cos((2n + 1) pi / 72)
    sin: [f32; 9],
    cos_alt: [f32; 9], // times (-1)^n
    sin_alt: [f32; 9],
    fir: [[[f32; 2]; 8]; 17], // D[64j + i], D[64j + 32 + i]
}

fn consts() -> Consts {
    let sin36 = |i: usize| (PI / 36.0 * (i as f64 + 0.5)).sin();
    let sin12 = |i: usize| (PI / 12.0 * (i as f64 + 0.5)).sin();
    let win = |kind: usize, i: usize| match (kind, i) {
        (1, 18..24) | (3, 12..18) => 1.0,
        (1, 24..30) => sin12(i - 18),
        (3, 6..12) => sin12(i - 6),
        (1, 30..) | (3, ..6) => 0.0,
        _ => sin36(i),
    };
    let th = |n: usize| (2 * n + 1) as f64 * PI / 72.0;
    let alt = |n: usize| if n & 1 == 1 { -1.0 } else { 1.0 };
    let c = [-0.6f64, -0.535, -0.33, -0.185, -0.095, -0.041, -0.0142, -0.0037];
    let d = |n: usize| {
        let w = crate::tables::WINDOW;
        let v = if n <= 256 { w[n] } else if n % 64 != 0 { -w[512 - n] } else { w[512 - n] };
        v as f32 / 65536.0
    };
    Consts {
        win: std::array::from_fn(|k| std::array::from_fn(|i| (if i < 9 { win(k, i) } else { -win(k, i) }) as f32)),
        short: std::array::from_fn(|n| {
            let (s, c) = ((2 * n + 1) as f64 * PI / 24.0).sin_cos();
            [c, s, alt(n) * c, alt(n) * s].map(|x| x as f32)
        }),
        win12: std::array::from_fn(|i| (if i < 3 { sin12(i) } else { -sin12(i) }) as f32),
        cs: c.map(|c| (1.0 / (1.0 + c * c).sqrt()) as f32),
        ca: c.map(|c| (c / (1.0 + c * c).sqrt()) as f32),
        cos: std::array::from_fn(|n| th(n).cos() as f32),
        sin: std::array::from_fn(|n| th(n).sin() as f32),
        cos_alt: std::array::from_fn(|n| (alt(n) * th(n).cos()) as f32),
        sin_alt: std::array::from_fn(|n| (alt(n) * th(n).sin()) as f32),
        fir: std::array::from_fn(|i| std::array::from_fn(|j| [d(64 * j + i), d(64 * j + 32 + i)])),
    }
}

/// y[n] = sum of x[k] cos(pi k (2n + 1) / 18)
#[inline(always)]
fn dct3_9(x: [V; 9]) -> [V; 9] {
    // cos(m * 10 degrees)
    let (c1, c2, c4) = (set(0.984_807_75), set(0.939_692_6), set(0.766_044_44));
    let (c5, c7, c8) = (set(0.642_787_6), set(0.342_020_14), set(0.173_648_18));
    let (c3, h) = (set(0.866_025_4), set(0.5));
    let t = fma(h, x[6], x[0]);
    let e0 = fma(c8, x[8], fma(c4, x[4], fma(c2, x[2], t)));
    let e2 = fma(c4, x[8], fnma(c2, x[4], fnma(c8, x[2], t)));
    let e3 = fnma(c2, x[8], fma(c8, x[4], fnma(c4, x[2], t)));
    let s = sub(x[0], x[6]);
    let q = sub(add(x[4], x[8]), x[2]);
    let e1 = fnma(h, q, s);
    let e4 = add(s, q);
    let t = mul(c3, x[3]);
    let o0 = fma(c7, x[7], fma(c5, x[5], fma(c1, x[1], t)));
    let o1 = mul(c3, sub(sub(x[1], x[5]), x[7]));
    let o2 = fma(c1, x[7], fnma(c7, x[5], sub_from(mul(c5, x[1]), t)));
    let o3 = fnma(c5, x[7], fma(c1, x[5], sub_from(mul(c7, x[1]), t)));
    [add(e0, o0), add(e1, o1), add(e2, o2), add(e3, o3), e4, sub(e3, o3), sub(e2, o2), sub(e1, o1), sub(e0, o0)]
}
/// y[n] = sum of x[k] cos(pi k (2n + 1) / 6)
#[inline(always)]
fn dct3_3(x: [V; 3]) -> [V; 3] {
    let t = fma(set(0.5), x[2], x[0]);
    let u = mul(set(0.866_025_4), x[1]);
    [add(t, u), sub(x[0], x[2]), sub(t, u)]
}

#[inline(always)]
fn sub_from(a: V, b: V) -> V { sub(a, b) }

macro_rules! dct2 {
    ($name:ident, $half:ident, $n:literal, $h:literal, $k:expr) => {
        /// y[m] = sum of x[k] cos(m (2k + 1) pi / 2N), by Lee's recursion
        #[inline(always)]
        fn $name(x: [V; $n]) -> [V; $n] {
            const K: [f32; $h] = $k;
            let mut a = [zero(); $h];
            let mut b = [zero(); $h];
            for i in 0..$h {
                a[i] = add(x[i], x[$n - 1 - i]);
                b[i] = mul(sub(x[i], x[$n - 1 - i]), set(K[i]));
            }
            let a = $half(a);
            let b = $half(b);
            let mut y = [zero(); $n];
            for i in 0..$h {
                y[2 * i] = a[i];
                y[2 * i + 1] = if i + 1 < $h { add(b[i], b[i + 1]) } else { b[i] };
            }
            y
        }
    };
}
#[inline(always)]
fn dct2_1(x: [V; 1]) -> [V; 1] { x }
// 1 / (2 cos((2i + 1) pi / 2N))
dct2!(dct2_2, dct2_1, 2, 1, [0.707_106_77]);
dct2!(dct2_4, dct2_2, 4, 2, [0.541_196_1, 1.306_563]);
dct2!(dct2_8, dct2_4, 8, 4, [0.509_795_6, 0.601_344_9, 0.899_976_2, 2.562_915_6]);
dct2!(dct2_16, dct2_8, 16, 8,
    [0.502_419_3, 0.522_498_6, 0.566_944_06, 0.646_821_8, 0.788_154_66, 1.060_677_7, 1.722_447_1, 5.101_148_6]);
dct2!(dct2_32, dct2_16, 32, 16,
    [0.500_603, 0.505_470_97, 0.515_447_3, 0.531_042_6, 0.553_103_9, 0.582_935, 0.622_504_1, 0.674_808_3,
     0.744_536_26, 0.839_349_6, 0.972_568_2, 1.169_439_9, 1.484_164_6, 2.057_781, 3.407_608_5, 10.190_008]);

// Aligned to a page so that addresses that share their low 12 bits, which slow loads down,
// do not depend on where the allocator puts this.
#[repr(C, align(4096))]
pub struct Synth {
    c: Consts,
    x: [V; 576],          // by line
    sub: [[V; 18]; 32],   // subband samples: [subband][time]
    ovl: [[V; 18]; 32],   // second halves of the last group, unshifted
    z: [[[V; 33]; 32]; 2], // DCT output: [index][time], 15 old slots first
    out: [V; 576],
    flip: usize,
    ovl_sb: usize, // subbands of ovl that may not be 0
    blocks: [Block; LANES],
    win: [[V; 36]; 2], // for the 2 subbands that mixed blocks treat apart, and the others
    cs: [[V; 8]; 2],
    ca: [[V; 8]; 2],
    short: [V; 2], // lane masks
    any_short: bool,
    sub2: [[V; 18]; 32], // the second set of `run`
    ovl2: [[V; 18]; 32],
}

/// Lines of up to 8 more granules, to be added to the first ones.
pub type Second = ([*const f32; LANES], [Block; LANES]);

impl Synth {
    pub fn new() -> Box<Synth> {
        // SAFETY: all fields are valid when zeroed; the constants are set right after.
        let mut s: Box<Synth> = unsafe { Box::new_zeroed().assume_init() };
        s.c = consts();
        s.set_blocks([Block::default(); LANES]);
        s
    }

    pub fn reset(&mut self) {
        self.ovl = [[zero(); 18]; 32];
        self.z = [[[zero(); 33]; 32]; 2];
        self.ovl_sb = 0;
    }

    fn set_blocks(&mut self, b: [Block; LANES]) {
        self.blocks = b;
        for part in 0..2 {
            // part 0: the 2 lowest subbands, the first boundary for antialiasing
            let long = |l: usize| b[l].kind != 2 || (part == 0 && b[l].mixed);
            let kind = |l: usize| if part == 0 && b[l].mixed { 0 } else { b[l].kind as usize };
            for i in 0..36 {
                self.win[part][i] = lanes(|l| self.c.win[kind(l)][i]);
            }
            for j in 0..8 {
                self.cs[part][j] = lanes(|l| if long(l) { self.c.cs[j] } else { 1.0 });
                self.ca[part][j] = lanes(|l| if long(l) { self.c.ca[j] } else { 0.0 });
            }
            self.short[part] = lanes(|l| if long(l) { 0.0 } else { f32::from_bits(!0) });
        }
        self.any_short = b.iter().any(|b| b.kind == 2);
    }

    /// `transform`, with the stack at a fixed place in its page. Spilled registers whose address
    /// shares its low 12 bits with data in `self` make the CPU see false dependencies: without
    /// this, some runs are 10 to 40% slower, depending on where the stack happens to be.
    ///
    /// # Safety
    /// As for `transform`.
    #[inline(never)]
    pub unsafe fn run<const CH: usize, const HALF: bool>(
        &mut self, xr: [*const f32; LANES], blocks: [Block; LANES], second: Option<Second>, nonzero: usize,
        pcm: [*mut f32; LANES],
    ) {
        #[repr(align(4096))]
        struct Page(#[allow(dead_code)] std::mem::MaybeUninit<[u8; 64]>);
        let page = Page(std::mem::MaybeUninit::uninit());
        std::hint::black_box(&page);
        unsafe { self.transform::<CH, HALF>(xr, blocks, second, nonzero, pcm) };
        std::hint::black_box(&page);
    }

    /// Lines in, samples out, for 8 granules. `CH` is 1 or 2: with 2, even lanes are the left
    /// channel. No line at `nonzero` or above may be other than 0. `second` allows a granule to
    /// be the sum of two with different transforms.
    ///
    /// `HALF` drops the 16 upper subbands and gives every other sample, 288 in all. Lines from
    /// 306 on are not read.
    ///
    /// # Safety
    /// Each `xr` must be readable for 576 floats, and each `pcm` writable for 576, or 288 for
    /// `HALF`.
    #[inline(never)]
    unsafe fn transform<const CH: usize, const HALF: bool>(
        &mut self, xr: [*const f32; LANES], blocks: [Block; LANES], second: Option<Second>, nonzero: usize,
        pcm: [*mut f32; LANES],
    ) {
        // antialiasing reaches one subband further, up and down
        let sb = (nonzero.div_ceil(18) + 1).min(if HALF { 17 } else { 32 });
        if let Some((xr, blocks)) = second {
            // The overlap that came in goes with the first set; this one starts from none.
            self.ovl2 = self.ovl;
            let ovl_sb = self.ovl_sb;
            self.ovl = [[zero(); 18]; 32];
            self.ovl_sb = 0;
            // SAFETY: as for the caller.
            unsafe { self.lines_to_subbands::<CH, HALF>(xr, blocks, sb) };
            self.sub2 = self.sub;
            std::mem::swap(&mut self.ovl, &mut self.ovl2);
            self.ovl_sb = ovl_sb;
        }
        // SAFETY: as for the caller.
        unsafe { self.lines_to_subbands::<CH, HALF>(xr, blocks, sb) };
        if second.is_some() {
            for b in 0..32 {
                for t in 0..18 {
                    self.sub[b][t] = add(self.sub[b][t], self.sub2[b][t]);
                    self.ovl[b][t] = add(self.ovl[b][t], self.ovl2[b][t]);
                }
            }
        }
        self.dct::<HALF>();
        self.window::<CH, HALF>();
        let n = if HALF { 288 } else { 576 };
        unsafe {
            for i in (0..n).step_by(8) {
                let r = transpose(*self.out[i..].as_ptr().cast::<[V; 8]>());
                for l in 0..LANES {
                    _mm256_storeu_ps(pcm[l].add(i), r[l]);
                }
            }
        }
    }

    unsafe fn lines_to_subbands<const CH: usize, const HALF: bool>(
        &mut self, xr: [*const f32; LANES], blocks: [Block; LANES], sb: usize,
    ) {
        if blocks != self.blocks {
            self.set_blocks(blocks);
        }
        unsafe {
            for i in (0..sb * 18).step_by(8) {
                let r = transpose(xr.map(|p| _mm256_loadu_ps(p.add(i))));
                self.x[i..i + 8].copy_from_slice(&r);
            }
        }
        self.antialias(sb);
        self.imdct::<CH, HALF>(sb);
    }

    #[inline(never)]
    fn antialias(&mut self, sb: usize) {
        for b in 1..sb {
            let (cs, ca) = (&self.cs[(b > 1) as usize], &self.ca[(b > 1) as usize]);
            let (lo, hi) = self.x[18 * b - 18..18 * b + 18].split_at_mut(18);
            for j in 0..8 {
                let (u, d) = (lo[17 - j], hi[j]);
                lo[17 - j] = fnma(d, ca[j], mul(u, cs[j]));
                hi[j] = fma(u, ca[j], mul(d, cs[j]));
            }
        }
    }

    #[inline(never)]
    fn imdct<const CH: usize, const HALF: bool>(&mut self, sb: usize) {
        let all = if HALF { 16 } else { 32 };
        let sb = sb.min(all);
        for b in 0..all {
            let out = &mut self.sub[b];
            let ovl = &mut self.ovl[b];
            if b >= sb {
                if b < self.ovl_sb {
                    for t in 0..18 {
                        let v = shift::<CH>(zero(), ovl[t]);
                        out[t] = if b & t & 1 == 1 { neg(v) } else { v };
                        ovl[t] = zero();
                    }
                } else {
                    *out = [zero(); 18];
                }
                continue;
            }
            let x: &[V; 18] = self.x[18 * b..18 * b + 18].try_into().unwrap();
            let part = (b > 1) as usize;
            let w = &self.win[part];
            // DCT-IV by two DCT-III of 9 points
            let c = dct3_9(std::array::from_fn(|k| if k == 0 { x[0] } else { add(x[2 * k], x[2 * k - 1]) }));
            let s = dct3_9(std::array::from_fn(|k| if k == 0 { x[17] } else { sub(x[17 - 2 * k], x[18 - 2 * k]) }));
            if !self.any_short {
                for n in 0..9 {
                    let lo = fma(set(self.c.sin_alt[n]), s[n], mul(set(self.c.cos[n]), c[n]));
                    let hi = fnma(set(self.c.cos_alt[n]), s[n], mul(set(self.c.sin[n]), c[n]));
                    // times 8 - n and 9 + n; frequency inversion negates odd times of odd subbands
                    let (t, u) = (8 - n, 9 + n);
                    let (new_t, new_u) = (mul(lo, w[18 + t]), mul(lo, w[18 + u]));
                    let (old_t, old_u) = (shift::<CH>(new_t, ovl[t]), shift::<CH>(new_u, ovl[u]));
                    ovl[t] = new_t;
                    ovl[u] = new_u;
                    let (a, b_) = (fma(hi, w[t], old_t), fma(hi, w[u], old_u));
                    out[t] = if b & t & 1 == 1 { neg(a) } else { a };
                    out[u] = if b & u & 1 == 1 { neg(b_) } else { b_ };
                }
                continue;
            }
            let mut hi = [zero(); 9];
            let mut lo = [zero(); 9];
            for n in 0..9 {
                lo[n] = fma(set(self.c.sin_alt[n]), s[n], mul(set(self.c.cos[n]), c[n]));
                hi[n] = fnma(set(self.c.cos_alt[n]), s[n], mul(set(self.c.sin[n]), c[n]));
            }
            let mut y = [zero(); 36];
            for win in 0..3 {
                let x = |k: usize| x[3 * k + win];
                let c = dct3_3([x(0), add(x(2), x(1)), add(x(4), x(3))]);
                let s = dct3_3([x(5), sub(x(3), x(4)), sub(x(1), x(2))]);
                let y = &mut y[6 + 6 * win..18 + 6 * win];
                for n in 0..3 {
                    let k = self.c.short[n].map(set);
                    let lo = fma(k[3], s[n], mul(k[0], c[n]));
                    let hi = fnma(k[2], s[n], mul(k[1], c[n]));
                    for (i, v) in [(2 - n, hi), (3 + n, hi), (8 - n, lo), (9 + n, lo)] {
                        y[i] = fma(v, set(self.c.win12[i]), y[i]);
                    }
                }
            }
            let blend = |long: V, short: V| unsafe { _mm256_blendv_ps(long, short, self.short[part]) };
            for n in 0..9 {
                for (t, wa, wb) in [(8 - n, w[8 - n], w[26 - n]), (9 + n, w[9 + n], w[27 + n])] {
                    let new = blend(mul(lo[n], wb), y[18 + t]);
                    let v = add(blend(mul(hi[n], wa), y[t]), shift::<CH>(new, ovl[t]));
                    ovl[t] = new;
                    out[t] = if b & t & 1 == 1 { neg(v) } else { v };
                }
            }
        }
        self.ovl_sb = sb;
    }

    #[inline(never)]
    fn dct<const HALF: bool>(&mut self) {
        self.flip ^= 1;
        let z = &mut self.z[self.flip];
        if HALF {
            // With 16 subbands, the even outputs are a DCT of half the size, and they are all
            // that the even samples need.
            for t in 0..18 {
                let y = dct2_16(std::array::from_fn(|b| self.sub[b][t]));
                for i in 0..16 {
                    z[i][15 + t] = y[i];
                }
            }
            return;
        }
        for t in 0..18 {
            let y = dct2_32(std::array::from_fn(|b| self.sub[b][t]));
            for i in 0..32 {
                z[i][15 + t] = y[i];
            }
        }
    }

    #[inline(never)]
    fn window<const CH: usize, const HALF: bool>(&mut self) {
        // n samples per time slot; row i of z is DCT output i, or 2i for HALF
        let n = if HALF { 16 } else { 32 };
        let (mid, step) = (n / 2, 32 / n);
        let (a, b) = self.z.split_at_mut(1);
        let (z, prev) = if self.flip == 0 { (&mut a[0], &b[0]) } else { (&mut b[0], &a[0]) };
        for i in 0..n {
            for t in 0..15 {
                z[i][t] = shift::<CH>(z[i][18 + t], prev[i][18 + t]);
            }
        }
        for i in 1..mid {
            let (za, zb) = (&z[mid + i], &z[mid - i]);
            let c = &self.c.fir[i * step];
            for t in 0..18 {
                let (va, vb): (&[V; 15], &[V; 16]) =
                    (za[t + 1..t + 16].try_into().unwrap(), zb[t..t + 16].try_into().unwrap());
                let mut s = [zero(); 4];
                for j in 0..8 {
                    // slots now - 2j and now - 2j - 1
                    let (ca, cb) = (set(c[j][0]), set(c[j][1]));
                    s[0] = fma(ca, va[14 - 2 * j], s[0]);
                    s[1] = fma(cb, vb[14 - 2 * j], s[1]);
                    s[2] = fma(cb, va[2 * j], s[2]);
                    s[3] = fma(ca, vb[2 * j], s[3]);
                }
                self.out[n * t + i] = sub(s[0], s[1]);
                self.out[n * t + n - i] = add(s[2], s[3]);
            }
        }
        for t in 0..18 {
            let mut s = [zero(); 3];
            for j in 0..8 {
                s[0] = fma(set(self.c.fir[0][j][0]), z[mid][15 + t - 2 * j], s[0]);
                s[1] = fma(set(self.c.fir[0][j][1]), z[mid][14 + t - 2 * j], s[1]);
                s[2] = fnma(set(self.c.fir[16][j][1]), z[0][14 + t - 2 * j], s[2]);
            }
            self.out[n * t] = sub(s[0], s[1]);
            self.out[n * t + mid] = s[2];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rng(s: &mut u32) -> f64 {
        *s = s.wrapping_mul(1664525).wrapping_add(1013904223);
        *s as f64 / 2f64.powi(31) - 1.0
    }

    /// The standard's formulas, one granule at a time, in f64.
    struct Naive { ovl: [[f64; 18]; 32], v: Vec<[f64; 64]> }
    impl Naive {
        fn run(&mut self, xr: &[f32], b: Block, half: bool) -> Vec<f64> {
            let mut x: Vec<f64> = xr.iter().map(|&x| x as f64).collect();
            let c = [-0.6f64, -0.535, -0.33, -0.185, -0.095, -0.041, -0.0142, -0.0037];
            let nb = if b.kind != 2 { 31 } else if b.mixed { 1 } else { 0 };
            for s in 1..=nb {
                for j in 0..8 {
                    let (cs, ca) = (1.0 / (1.0 + c[j] * c[j]).sqrt(), c[j] / (1.0 + c[j] * c[j]).sqrt());
                    let (u, d) = (x[18 * s - 1 - j], x[18 * s + j]);
                    x[18 * s - 1 - j] = u * cs - d * ca;
                    x[18 * s + j] = d * cs + u * ca;
                }
            }
            let mut sub = [[0f64; 32]; 18];
            for s in 0..32 {
                let kind = if b.mixed && s < 2 { 0 } else { b.kind };
                let mut y = [0f64; 36];
                let x = &x[18 * s..];
                if kind == 2 {
                    for w in 0..3 { for i in 0..12 { for k in 0..6 {
                        y[6 + 6 * w + i] += x[3 * k + w] * (PI / 24.0 * ((2 * i + 7) * (2 * k + 1)) as f64).cos()
                            * (PI / 12.0 * (i as f64 + 0.5)).sin();
                    } } }
                } else {
                    for i in 0..36 {
                        for k in 0..18 { y[i] += x[k] * (PI / 72.0 * ((2 * i + 19) * (2 * k + 1)) as f64).cos(); }
                        y[i] *= match (kind, i) {
                            (1, 18..24) | (3, 12..18) => 1.0,
                            (1, 24..30) => (PI / 12.0 * (i as f64 - 18.0 + 0.5)).sin(),
                            (3, 6..12) => (PI / 12.0 * (i as f64 - 6.0 + 0.5)).sin(),
                            (1, 30..) | (3, ..6) => 0.0,
                            _ => (PI / 36.0 * (i as f64 + 0.5)).sin(),
                        };
                    }
                }
                for t in 0..18 {
                    sub[t][s] = (y[t] + self.ovl[s][t]) * if s & t & 1 == 1 { -1.0 } else { 1.0 };
                    self.ovl[s][t] = y[18 + t];
                }
            }
            if half {
                sub.iter_mut().for_each(|s| s[16..].fill(0.0));
            }
            let d = |n: usize| {
                let w = crate::tables::WINDOW;
                (if n <= 256 { w[n] } else if n % 64 != 0 { -w[512 - n] } else { w[512 - n] }) as f64 / 65536.0
            };
            let mut out = vec![];
            for t in 0..18 {
                self.v.insert(0, std::array::from_fn(|i| (0..32).map(|k|
                    ((16 + i) as f64 * (2 * k + 1) as f64 * PI / 64.0).cos() * sub[t][k]).sum()));
                self.v.truncate(16);
                for i in 0..32 {
                    out.push((0..8).map(|j| d(64 * j + i) * self.v[2 * j][i]
                        + d(64 * j + 32 + i) * self.v[2 * j + 1][32 + i]).sum());
                }
            }
            if half { out.into_iter().step_by(2).collect() } else { out }
        }
    }

    /// `two`: every granule is the sum of two with their own block types.
    fn compare<const CH: usize, const HALF: bool>(two: bool) {
        let mut seed = 7;
        let mut s = Synth::new();
        let mut naive: Vec<Naive> =
            (0..2 * CH).map(|_| Naive { ovl: [[0.0; 18]; 32], v: vec![[0.0; 64]; 16] }).collect();
        let (mut err, mut peak) = (0f64, 0f64);
        for round in 0..40 {
            let nonzero = [576, 300, 0, 90, 576, 18, 400][round % 7];
            let mut xr = vec![[0f32; 576]; 16];
            for x in &mut xr { for v in &mut x[..nonzero] { *v = rng(&mut seed) as f32; } }
            let blocks: [Block; 16] = std::array::from_fn(|_| {
                let r = ((rng(&mut seed) + 1.0) * 100.0) as u32;
                if round % 3 == 0 { Block::default() } else {
                    let kind = (r % 4) as u8;
                    Block { kind, mixed: kind != 0 && r / 4 % 2 == 1 }
                }
            });
            let mut pcm = vec![[0f32; 576]; 8];
            let p: Vec<*mut f32> = pcm.iter_mut().map(|p| p.as_mut_ptr()).collect();
            unsafe {
                let x = |first: usize| std::array::from_fn(|i| xr[first + i].as_ptr());
                let b = |first: usize| std::array::from_fn(|i| blocks[first + i]);
                let second = (two && round % 4 != 1).then(|| (x(8), b(8)));
                s.run::<CH, HALF>(x(0), b(0), second, nonzero, p.try_into().unwrap());
            }
            for l in 0..8 {
                let mut want = naive[l % CH].run(&xr[l], blocks[l], HALF);
                if two {
                    let silence = [0f32; 576];
                    let x = if round % 4 != 1 { &xr[8 + l] } else { &silence };
                    let more = naive[CH + l % CH].run(x, blocks[8 + l], HALF);
                    want.iter_mut().zip(more).for_each(|(a, b)| *a += b);
                }
                for (a, b) in want.iter().zip(&pcm[l]) {
                    err = err.max((a - *b as f64).abs());
                    peak = peak.max(a.abs());
                }
            }
        }
        println!("{CH} channel(s), half rate {HALF}, two sets {two}: largest error {err:e}, peak {peak}");
        assert!(err / peak < 1e-6, "{err} / {peak}");
    }

    #[test]
    fn matches_the_formulas() {
        compare::<1, false>(false);
        compare::<2, false>(false);
        compare::<1, true>(false);
        compare::<2, true>(false);
        compare::<1, false>(true);
        compare::<1, true>(true);
    }
}

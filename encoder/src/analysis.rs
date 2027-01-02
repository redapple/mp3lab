//! Polyphase analysis, MDCT and antialiasing: the transpose of the decoder's `dsp.rs`, with the
//! same layout. Each SIMD lane is one granule of one channel, so data is transposed once on the
//! way in and once on the way out.

use crate::dsp::{Block, dct3_3, dct3_9};
use crate::simd::*;
use std::array::from_fn;
use std::f64::consts::PI;

/// Samples of the previous granule that the window reaches back to.
const PAST: usize = 480;
/// Time slots whose windows are computed together.
const SLOTS: usize = 2;

/// The standard's MDCT of N samples has cos(pi / 2N (2i + 1 + N/2) (2k + 1)) for sample i. With
/// p = 2i + 1 + N/2, the same cosine comes back, negated, at 2N - p and, as it was, at 4N - p. So
/// all samples land on the N/2 smallest odd p, those of a DCT-IV. This gives the place, and
/// whether the sign changes.
const fn lands(n: usize, i: usize) -> (usize, bool) {
    let p = 2 * i + 1 + n / 2;
    if p < n { (p / 2, false) } else if p < 2 * n { ((2 * n - p) / 2, true) } else { ((p - 2 * n) / 2, true) }
}

/// The two samples that land on each place, for `M` = N/2.
const fn pairs<const M: usize>() -> [[usize; 2]; M] {
    let mut pairs = [[0; 2]; M];
    let mut count = [0; M];
    let mut i = 0;
    while i < 2 * M {
        let (place, _) = lands(2 * M, i);
        pairs[place][count[place]] = i;
        count[place] += 1;
        i += 1;
    }
    pairs
}

/// Windows 2 M samples, whose signs are in `w`, and adds those that share a place.
#[inline(always)]
fn fold<const M: usize>(x: impl Fn(usize) -> V, w: &[V]) -> [V; M] {
    from_fn(|n| {
        let [a, b] = const { pairs::<M>() }[n];
        fma(w[a], x(a), mul(w[b], x(b)))
    })
}

struct Consts {
    /// MDCT windows by block type, over 9, with the signs of the folding.
    win: [[f32; 36]; 4],
    win12: [f32; 12], // over 3, signs too
    cs: [f32; 8],
    ca: [f32; 8],
    /// cos((2n + 1) pi / 72), sin, then times (-1)^n
    long: [[f32; 4]; 9],
    /// the same for pi / 24
    short: [[f32; 4]; 3],
    /// C[16 + m + 64j], C[16 - m + 64j]
    fir: [[[f32; 2]; 8]; 17],
}

fn consts() -> Consts {
    let sin = |n: f64, i: usize| (PI / n * (i as f64 + 0.5)).sin();
    let win = |kind: usize, i: usize| match (kind, i) {
        (1, 18..24) | (3, 12..18) => 1.0,
        (1, 24..30) => sin(12.0, i - 18),
        (3, 6..12) => sin(12.0, i - 6),
        (1, 30..) | (3, ..6) => 0.0,
        _ => sin(36.0, i),
    };
    let rot = |d: f64, n: usize| {
        let (s, c) = ((2 * n + 1) as f64 * PI / d).sin_cos();
        let a = if n & 1 == 1 { -1.0 } else { 1.0 };
        [c, s, a * c, a * s].map(|x| x as f32)
    };
    let c = [-0.6f64, -0.535, -0.33, -0.185, -0.095, -0.041, -0.0142, -0.0037];
    // The analysis window is the synthesis window over 32.
    let d = |n: usize| {
        let w = crate::tables::WINDOW;
        let v = if n <= 256 { w[n] } else if n % 64 != 0 { -w[512 - n] } else { w[512 - n] };
        v as f32 / (65536.0 * 32.0)
    };
    Consts {
        win: from_fn(|k| from_fn(|i| (if lands(36, i).1 { -win(k, i) } else { win(k, i) } / 9.0) as f32)),
        win12: from_fn(|i| (if lands(12, i).1 { -sin(12.0, i) } else { sin(12.0, i) } / 3.0) as f32),
        cs: c.map(|c| (1.0 / (1.0 + c * c).sqrt()) as f32),
        ca: c.map(|c| (c / (1.0 + c * c).sqrt()) as f32),
        long: from_fn(|n| rot(72.0, n)),
        short: from_fn(|n| rot(24.0, n)),
        fir: from_fn(|m| from_fn(|j| [d(16 + m + 64 * j), d(16 - m + 64 * j)])),
    }
}

/// y[k] = sum of x[m] cos(m (2k + 1) pi / 2N): Lee's recursion, the transpose of the decoder's
macro_rules! dct3 {
    ($name:ident, $half:ident, $n:literal, $h:literal, $k:expr) => {
        #[inline(always)]
        fn $name(x: [V; $n]) -> [V; $n] {
            const K: [f32; $h] = $k;
            let a = $half(from_fn(|i| x[2 * i]));
            let b = $half(from_fn(|i| if i == 0 { x[1] } else { add(x[2 * i + 1], x[2 * i - 1]) }));
            let mut y = [zero(); $n];
            for i in 0..$h {
                y[i] = fma(b[i], set(K[i]), a[i]);
                y[$n - 1 - i] = fnma(b[i], set(K[i]), a[i]);
            }
            y
        }
    };
}
#[inline(always)]
fn dct3_1(x: [V; 1]) -> [V; 1] { x }
// 1 / (2 cos((2i + 1) pi / 2N))
dct3!(dct3_2, dct3_1, 2, 1, [0.707_106_77]);
dct3!(dct3_4, dct3_2, 4, 2, [0.541_196_1, 1.306_563]);
dct3!(dct3_8, dct3_4, 8, 4, [0.509_795_6, 0.601_344_9, 0.899_976_2, 2.562_915_6]);
dct3!(dct3_16, dct3_8, 16, 8,
    [0.502_419_3, 0.522_498_6, 0.566_944_06, 0.646_821_8, 0.788_154_66, 1.060_677_7, 1.722_447_1, 5.101_148_6]);
dct3!(dct3_32, dct3_16, 32, 16,
    [0.500_603, 0.505_470_97, 0.515_447_3, 0.531_042_6, 0.553_103_9, 0.582_935, 0.622_504_1, 0.674_808_3,
     0.744_536_26, 0.839_349_6, 0.972_568_2, 1.169_439_9, 1.484_164_6, 2.057_781, 3.407_608_5, 10.190_008]);

#[repr(C, align(4096))]
pub struct Analysis {
    c: Consts,
    z: [V; PAST + 576],      // samples by time, the last `PAST` of the granule before first
    past: [V; PAST],         // the end of the last group, unshifted
    sub: [[[V; 18]; 32]; 2], // subband samples of this group and the last: [subband][time]
    x: [V; 576],             // by line
    flip: usize,
    blocks: [Block; LANES],
    win: [[[V; 36]; 2]; 2], // [0: the 2 subbands that mixed blocks treat apart][odd subband]
    win12: [[V; 12]; 2],    // [odd subband]
    cs: [[V; 8]; 2],
    ca: [[V; 8]; 2],
    short: [V; 2], // lane masks
    any_short: bool,
}

impl Analysis {
    pub fn new() -> Box<Analysis> {
        // SAFETY: all fields are valid when zeroed; the constants are set right after.
        let mut s: Box<Analysis> = unsafe { Box::new_zeroed().assume_init() };
        s.c = consts();
        // frequency inversion, as in `set_blocks`
        s.win12 = from_fn(|odd| from_fn(|i| set(if odd & i & 1 == 1 { -s.c.win12[i] } else { s.c.win12[i] })));
        s.set_blocks([Block::default(); LANES]);
        s
    }

    fn set_blocks(&mut self, b: [Block; LANES]) {
        self.blocks = b;
        for part in 0..2 {
            let long = |l: usize| b[l].kind != 2 || (part == 0 && b[l].mixed);
            let kind = |l: usize| if part == 0 && b[l].mixed { 0 } else { b[l].kind as usize };
            for i in 0..36 {
                self.win[part][0][i] = lanes(|l| self.c.win[kind(l)][i]);
                // frequency inversion: odd times of odd subbands are negated
                self.win[part][1][i] = lanes(|l| self.c.win[kind(l)][i] * if i & 1 == 1 { -1.0 } else { 1.0 });
            }
            for j in 0..8 {
                self.cs[part][j] = lanes(|l| if long(l) { self.c.cs[j] } else { 1.0 });
                self.ca[part][j] = lanes(|l| if long(l) { self.c.ca[j] } else { 0.0 });
            }
            self.short[part] = lanes(|l| if long(l) { 0.0 } else { f32::from_bits(!0) });
        }
        self.any_short = b.iter().any(|b| b.kind == 2);
    }

    /// Samples in, lines out, for `LANES` granules. `CH` is 1 or 2: with 2, even lanes are the
    /// left channel. `blocks` are the block types of the lines that come out. These cover the
    /// subband samples of the granule before and of this one, so they lag by a granule.
    /// Only the first `sb` subbands are transformed; lines above are 0.
    /// Lines of short blocks are ordered as the decoder's transforms take them: 3 * k + window
    /// in each subband.
    ///
    /// # Safety
    /// Each `pcm` must be readable and each `xr` writable for 576 floats.
    #[inline(never)]
    pub unsafe fn run<const CH: usize>(
        &mut self, pcm: [*const f32; LANES], blocks: [Block; LANES], sb: usize, xr: [*mut f32; LANES],
    ) {
        assert!((1..=32).contains(&sb));
        if blocks != self.blocks {
            self.set_blocks(blocks);
        }
        // SAFETY: as for the caller.
        unsafe { self.input::<CH>(pcm) };
        self.flip ^= 1;
        self.polyphase();
        self.mdct::<CH>(sb);
        self.antialias(sb);
        // SAFETY: as for the caller.
        unsafe { self.output(xr) };
    }

    #[inline(never)]
    unsafe fn input<const CH: usize>(&mut self, pcm: [*const f32; LANES]) {
        for i in (0..576).step_by(LANES) {
            let r = transpose(unsafe { pcm.map(|p| load(p.add(i))) });
            self.z[PAST + i..PAST + i + LANES].copy_from_slice(&r);
        }
        for i in 0..PAST {
            let v = self.z[576 + i];
            self.z[i] = shift::<CH>(v, self.past[i]);
            self.past[i] = v;
        }
    }

    #[inline(never)]
    unsafe fn output(&mut self, xr: [*mut f32; LANES]) {
        for i in (0..576).step_by(LANES) {
            let r = transpose(from_fn(|j| self.x[i + j]));
            for l in 0..LANES {
                unsafe { store(xr[l].add(i), r[l]) };
            }
        }
    }

    /// Window and DCT-32. With Y the 64 windowed sums of the standard, the cosine's symmetries
    /// fold them to u[m] = Y[16 + m] + Y[16 - m] for m to 16 and Y[16 + m] - Y[80 - m] above. The
    /// window's own symmetry lets u[m] and u[32 - m] share their coefficients.
    #[inline(never)]
    fn polyphase(&mut self) {
        let sub = &mut self.sub[self.flip];
        for t in (0..18).step_by(SLOTS) {
            let mut u = [[zero(); 32]; SLOTS];
            // z[..][511 - i] is the sample i before the newest of its slot
            let z: [&[V; 512]; SLOTS] = from_fn(|s| self.z[32 * (t + s)..][..512].try_into().unwrap());
            for m in 1..16 {
                let c = &self.c.fir[m];
                let mut p = [zero(); SLOTS];
                let mut q = [zero(); SLOTS];
                for j in 0..8 {
                    let (a, b) = (set(c[j][0]), set(c[j][1]));
                    for s in 0..SLOTS {
                        p[s] = fma(a, z[s][495 - m - 64 * j], p[s]);
                        q[s] = fnma(a, z[s][15 + m + 64 * j], q[s]);
                    }
                    for s in 0..SLOTS {
                        p[s] = fma(b, z[s][495 + m - 64 * j], p[s]);
                        q[s] = fma(b, z[s][15 - m + 64 * j], q[s]);
                    }
                }
                for s in 0..SLOTS {
                    u[s][m] = p[s];
                    u[s][32 - m] = q[s];
                }
            }
            for s in 0..SLOTS {
                let (mut p, mut q) = (zero(), zero());
                for j in 0..8 {
                    p = fma(set(self.c.fir[0][j][0]), z[s][495 - 64 * j], p);
                    q = fma(set(self.c.fir[16][j][0]), z[s][479 - 64 * j], q);
                    q = fma(set(self.c.fir[16][j][1]), z[s][511 - 64 * j], q);
                }
                u[s][0] = p;
                u[s][16] = q;
                let y = dct3_32(u[s]);
                for k in 0..32 {
                    sub[k][t + s] = y[k];
                }
            }
        }
    }

    #[inline(never)]
    fn mdct<const CH: usize>(&mut self, sb: usize) {
        let (lo, hi) = self.sub.split_at(1);
        let (cur, old) = if self.flip == 0 { (&lo[0], &hi[0]) } else { (&hi[0], &lo[0]) };
        for b in 0..sb {
            let (cur, old) = (&cur[b], &old[b]);
            let part = (b > 1) as usize;
            let out: &mut [V; 18] = (&mut self.x[18 * b..18 * b + 18]).try_into().unwrap();
            let prev: [V; 18] = from_fn(|t| shift::<CH>(cur[t], old[t]));
            let x = |i: usize| if i < 18 { prev[i] } else { cur[i - 18] };
            let f: [V; 18] = fold(x, &self.win[part][b & 1]);
            // DCT-IV by two DCT-III of 9 points, as in the decoder: the matrix is symmetric
            let c = dct3_9(from_fn(|k| if k == 0 { f[0] } else { add(f[2 * k], f[2 * k - 1]) }));
            let s = dct3_9(from_fn(|k| if k == 0 { f[17] } else { sub(f[17 - 2 * k], f[18 - 2 * k]) }));
            for n in 0..9 {
                let k = self.c.long[n].map(set);
                out[n] = fma(k[3], s[n], mul(k[0], c[n]));
                out[17 - n] = fnma(k[2], s[n], mul(k[1], c[n]));
            }
            if !self.any_short {
                continue;
            }
            for win in 0..3 {
                let f: [V; 6] = fold(|i| x(6 + 6 * win + i), &self.win12[b & 1]);
                let c = dct3_3([f[0], add(f[2], f[1]), add(f[4], f[3])]);
                let s = dct3_3([f[5], sub(f[3], f[4]), sub(f[1], f[2])]);
                for n in 0..3 {
                    let k = self.c.short[n].map(set);
                    let y = [(n, fma(k[3], s[n], mul(k[0], c[n]))), (5 - n, fnma(k[2], s[n], mul(k[1], c[n])))];
                    for (i, v) in y {
                        let i = 3 * i + win;
                        out[i] = blend(out[i], v, self.short[part]);
                    }
                }
            }
        }
        self.x[18 * sb..].fill(zero());
    }

    #[inline(never)]
    fn antialias(&mut self, sb: usize) {
        for b in 1..sb {
            let (cs, ca) = (&self.cs[(b > 1) as usize], &self.ca[(b > 1) as usize]);
            let (lo, hi) = self.x[18 * b - 18..18 * b + 18].split_at_mut(18);
            for j in 0..8 {
                let (u, d) = (lo[17 - j], hi[j]);
                lo[17 - j] = fma(d, ca[j], mul(u, cs[j]));
                hi[j] = fnma(u, ca[j], mul(d, cs[j]));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dsp::Synth;

    fn rng(s: &mut u32) -> f64 {
        *s = s.wrapping_mul(1664525).wrapping_add(1013904223);
        *s as f64 / 2f64.powi(31) - 1.0
    }

    /// The standard's formulas, one granule at a time, in f64.
    struct Naive { x: Vec<f64>, prev: [[f64; 18]; 32] }
    impl Naive {
        fn run(&mut self, pcm: &[f32], b: Block) -> Vec<f64> {
            let c = |n: usize| {
                let w = crate::tables::WINDOW;
                (if n <= 256 { w[n] } else if n % 64 != 0 { -w[512 - n] } else { w[512 - n] }) as f64 / 65536.0 / 32.0
            };
            let mut cur = [[0f64; 18]; 32];
            for t in 0..18 {
                for i in 0..32 { self.x.insert(0, pcm[32 * t + i] as f64); }
                self.x.truncate(512);
                let y: [f64; 64] = from_fn(|i| (0..8).map(|j| c(i + 64 * j) * self.x[i + 64 * j]).sum());
                for k in 0..32 {
                    cur[k][t] = (0..64).map(|i| y[i] * ((2 * k + 1) as f64 * (i as f64 - 16.0) * PI / 64.0).cos()).sum::<f64>()
                        * if k & t & 1 == 1 { -1.0 } else { 1.0 };
                }
            }
            let mut out = vec![0f64; 576];
            for s in 0..32 {
                let z = [self.prev[s], cur[s]].concat();
                let kind = if b.mixed && s < 2 { 0 } else { b.kind };
                let o = &mut out[18 * s..18 * s + 18];
                if kind == 2 {
                    for w in 0..3 { for k in 0..6 { for i in 0..12 {
                        o[3 * k + w] += z[6 + 6 * w + i] * (PI / 12.0 * (i as f64 + 0.5)).sin() / 3.0
                            * (PI / 24.0 * ((2 * i + 7) * (2 * k + 1)) as f64).cos();
                    } } }
                } else {
                    for i in 0..36 {
                        let w = match (kind, i) {
                            (1, 18..24) | (3, 12..18) => 1.0,
                            (1, 24..30) => (PI / 12.0 * (i as f64 - 18.0 + 0.5)).sin(),
                            (3, 6..12) => (PI / 12.0 * (i as f64 - 6.0 + 0.5)).sin(),
                            (1, 30..) | (3, ..6) => 0.0,
                            _ => (PI / 36.0 * (i as f64 + 0.5)).sin(),
                        };
                        for k in 0..18 { o[k] += z[i] * w / 9.0 * (PI / 72.0 * ((2 * i + 19) * (2 * k + 1)) as f64).cos(); }
                    }
                }
            }
            self.prev = cur;
            let c = [-0.6f64, -0.535, -0.33, -0.185, -0.095, -0.041, -0.0142, -0.0037];
            for s in 1..=(if b.kind != 2 { 31 } else if b.mixed { 1 } else { 0 }) {
                for j in 0..8 {
                    let (cs, ca) = (1.0 / (1.0 + c[j] * c[j]).sqrt(), c[j] / (1.0 + c[j] * c[j]).sqrt());
                    let (u, d) = (out[18 * s - 1 - j], out[18 * s + j]);
                    out[18 * s - 1 - j] = u * cs + d * ca;
                    out[18 * s + j] = d * cs - u * ca;
                }
            }
            out
        }
    }

    fn compare<const CH: usize>() {
        let mut seed = 7;
        let mut a = Analysis::new();
        let mut naive: Vec<Naive> = (0..CH).map(|_| Naive { x: vec![0.0; 512], prev: [[0.0; 18]; 32] }).collect();
        let (mut err, mut peak) = (0f64, 0f64);
        for round in 0..30 {
            let mut pcm = vec![[0f32; 576]; LANES];
            for x in &mut pcm { for v in x { *v = rng(&mut seed) as f32; } }
            let blocks: [Block; LANES] = from_fn(|_| {
                let r = ((rng(&mut seed) + 1.0) * 100.0) as u32;
                let kind = (r % 4) as u8;
                if round % 3 == 0 { Block::default() } else { Block { kind, mixed: kind != 0 && r / 4 % 2 == 1 } }
            });
            let mut xr = vec![[0f32; 576]; LANES];
            let p: Vec<*mut f32> = xr.iter_mut().map(|p| p.as_mut_ptr()).collect();
            unsafe { a.run::<CH>(from_fn(|l| pcm[l].as_ptr()), blocks, 32, p.try_into().unwrap()) };
            for l in 0..LANES {
                for (a, b) in naive[l % CH].run(&pcm[l], blocks[l]).iter().zip(&xr[l]) {
                    err = err.max((a - *b as f64).abs());
                    peak = peak.max(a.abs());
                }
            }
        }
        println!("{CH} channel(s): largest error {err:e}, peak {peak}");
        assert!(err / peak < 1e-6, "{err} / {peak}");
    }

    #[test]
    fn matches_the_formulas() {
        compare::<1>();
        compare::<2>();
    }

    /// Through the decoder's synthesis, with legal block sequences: a delay of 481 + 576 samples.
    #[test]
    fn decoder_gives_the_samples_back() {
        const CH: usize = 2;
        let mut seed = 3;
        let groups = 24;
        let len = 576 * groups * LANES / CH;
        let pcm: Vec<Vec<f32>> = (0..CH).map(|_| (0..len).map(|_| rng(&mut seed) as f32).collect()).collect();
        let mut out = vec![vec![0f32; len]; CH];
        let (mut a, mut s) = (Analysis::new(), Synth::new());
        for g in 0..groups {
            let at = |l: usize| 576 * (g * LANES / CH + l / CH);
            // long, start, short, short, stop, long...
            let blocks = from_fn(|l| Block { kind: [0, 1, 2, 2, 3, 0, 0][(at(l) / 576 + l % CH) % 7], mixed: false });
            let mut xr = vec![[0f32; 576]; LANES];
            let p: Vec<*mut f32> = xr.iter_mut().map(|p| p.as_mut_ptr()).collect();
            unsafe {
                a.run::<CH>(from_fn(|l| pcm[l % CH].as_ptr().add(at(l))), blocks, 32, p.try_into().unwrap());
                let o: [*mut f32; LANES] = from_fn(|l| out[l % CH].as_mut_ptr().add(at(l)));
                s.run::<CH, false>(from_fn(|l| xr[l].as_ptr()), blocks, None, 576, o);
            }
        }
        for c in 0..CH {
            let (mut noise, mut signal) = (0f64, 0f64);
            for i in 2000..len {
                let x = pcm[c][i - 1057] as f64;
                noise += (out[c][i] as f64 - x).powi(2);
                signal += x * x;
            }
            let snr = 10.0 * (signal / noise).log10();
            println!("channel {c}: {snr:.1} dB");
            // The standard's filterbank does not reconstruct perfectly: this is its limit, not float's.
            assert!(snr > 80.0, "{snr}");
        }
    }
}

//! A minimal encoder: MPEG-1 stereo, with short blocks for attacks. The step of each scale factor band follows
//! the levels of the bands (see `shape`). A frame is coded as left and right or as
//! middle and side, whichever should be smaller, and takes the smallest bitrate that it fits in
//! with what the frames before it have left.

use crate::analysis::Analysis;
use crate::attack::Attacks;
use crate::dsp::{Block, LANES};
use crate::shape::{Bands, Factors, PerBand, Shaper, Spread, Tuning, Wanted, inverse, inverse34};
use crate::tables::*;
use std::arch::x86_64::*;
use std::array::from_fn;

const KBPS: [usize; 15] = [0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320];
/// Most bits that the side information can announce for a granule and channel.
const MAX_PART: usize = 4095;
const HEAD: usize = 4 + 32;
/// How far back a frame's data can start, and the most that it can span with its own frame: 1440
/// is what decoders are sure to hold, a frame of 320 kbit/s at 32 kHz.
const RESERVOIR: usize = 511;
const SPAN: usize = 1440;
/// Samples of the next granule that are searched for attacks with this one.
const AHEAD: usize = 128;
/// Level, as a power of 2, at which the step is the one asked for.
const REFERENCE: f32 = -10.0;
/// What the standard's example encoder adds before it truncates.
const ROUND: f32 = 0.4054;
/// Largest quantised value that Layer III can carry: 15 + 13 bits.
const QMAX: usize = 8206;
/// Smallest global_gain chosen: finer than 16-bit samples need.
const FINEST: i32 = 146;

/// Tables worth comparing, by the largest value up to 15; the last two rows are for more.
const CANDIDATES: [[u8; 3]; 7] = [[0, 0, 0], [1, 1, 1], [2, 3, 3], [5, 6, 6], [7, 8, 9], [10, 11, 12], [13, 15, 15]];
const ROW: [u8; 16] = [0, 1, 2, 3, 4, 4, 5, 5, 6, 6, 6, 6, 6, 6, 6, 6];

/// Tables without linbits, in the order of `Codes::all`, and the largest value of each.
const LANE: [u8; 13] = [1, 2, 3, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15];
const LARGEST: [u16; 13] = [1, 2, 2, 3, 3, 5, 5, 5, 7, 7, 7, 15, 15];
/// By largest value: all ones for what cannot code it.
static UNFIT: [[u16; 16]; 16] = {
    let mut m = [[0xffff; 16]; 16];
    let mut i = 0;
    while i < 16 * 13 {
        if LARGEST[i % 13] as usize >= i / 13 { m[i / 13][i % 13] = 0; }
        i += 1;
    }
    m
};

#[repr(C, align(32))]
struct Lengths([[u8; 16]; 256]);

struct Codes {
    /// By code table, then x | y << 4 | sign x << 8 | sign y << 9: code with its signs, length << 24
    pair: Box<[[u32; 1024]; 16]>,
    /// By row of `CANDIDATES` (7: tables with linbits), then x | y << 4: the lengths for each
    /// candidate without signs, and the number of 15s, 16 bits each
    cost: Box<[[u64; 256]; 8]>,
    /// By x | y << 4: the lengths for each table of `LANE`, then those of the tables with linbits
    /// (16 on, 24 on), and the number of 15s
    all: Box<Lengths>,
    /// By table, then the values of a quad and its signs << 4: as `pair`
    quad: [[u32; 256]; 2],
}

impl Codes {
    fn new() -> Codes {
        let mut len = [[0u32; 256]; 16];
        let mut code = [[0u32; 256]; 16];
        let mut at = 0;
        for k in 0..15 {
            let mut next = 0u32; // left-aligned on 19 bits
            for _ in 0..=HUFF_COUNT_M1[k] {
                let (l, sym) = (HUFF_LEN[at] as u32, HUFF_SYM[at]);
                let i = (sym >> 4 | sym << 4) as usize; // the tables have x on top
                len[k + 1][i] = l;
                code[k + 1][i] = next >> (19 - l);
                next += 1 << (19 - l);
                at += 1;
            }
        }
        let mut pair: Box<[[u32; 1024]; 16]> = vec![[0; 1024]; 16].try_into().unwrap();
        for k in 1..16 {
            for i in 0..1024 {
                let (mut c, mut l) = (code[k][i & 255], len[k][i & 255]);
                for (v, s) in [(i & 15, i >> 8 & 1), (i >> 4 & 15, i >> 9)] {
                    if v != 0 {
                        c = c << 1 | s as u32;
                        l += 1;
                    }
                }
                pair[k][i] = c | l << 24;
            }
        }
        let mut cost: Box<[[u64; 256]; 8]> = vec![[0; 256]; 8].try_into().unwrap();
        for i in 0..256 {
            for r in 1..7 {
                for c in 0..3 {
                    let l = len[HUFF_SELECT[CANDIDATES[r][c] as usize][0] as usize][i];
                    cost[r][i] |= (l as u64) << (16 * c);
                }
            }
            let n15 = (i & 15 == 15) as u64 + (i >> 4 == 15) as u64;
            cost[7][i] = len[14][i] as u64 | (len[15][i] as u64) << 16 | n15 << 48;
        }
        let mut all = Box::new(Lengths([[0; 16]; 256]));
        for i in 0..256 {
            for (k, &t) in LANE.iter().enumerate() {
                all.0[i][k] = len[HUFF_SELECT[t as usize][0] as usize][i] as u8;
            }
            all.0[i][13] = len[14][i] as u8;
            all.0[i][14] = len[15][i] as u8;
            all.0[i][15] = (i & 15 == 15) as u8 + (i >> 4 == 15) as u8;
        }
        let mut quad = [[0; 256]; 2];
        for t in 0..2 {
            for i in 0..256 {
                let (mut c, mut l) = (QUAD_CODE[t][i & 15] as u32, QUAD_LEN[t][i & 15] as u32);
                for v in (0..4).rev() {
                    if i >> v & 1 != 0 {
                        c = c << 1 | (i >> (4 + v) & 1) as u32;
                        l += 1;
                    }
                }
                quad[t][i] = c | l << 24;
            }
        }
        Codes { pair, cost, all, quad }
    }
}

/// Writes bits, first one on top. Up to 57 between two calls of `flush`.
struct Writer { p: *mut u8, acc: u64, n: u32 }
impl Writer {
    #[inline(always)]
    fn put(&mut self, code: u32, len: u32) {
        self.acc = self.acc << len | code as u64;
        self.n += len;
    }
    /// # Safety
    /// 8 bytes from `p` must be writable.
    #[inline(always)]
    unsafe fn flush(&mut self) {
        unsafe { self.p.cast::<[u8; 8]>().write((self.acc << 1 << (63 - self.n)).to_be_bytes()) };
        self.p = unsafe { self.p.add(self.n as usize / 8) };
        self.n &= 7;
    }
}

/// One granule of one channel, quantised.
#[repr(C, align(64))]
struct Quantised {
    /// x | y << 4 | sign x << 8 | sign y << 9, values limited to 15
    pair: [u16; 288],
    value: [u16; 576],
    /// lines up to the last one that is not 0, and that is more than 1, by twos
    nonzero: usize,
    big: usize,
}

/// What the side information says of a granule and channel, apart from the gain.
#[derive(Clone, Copy, Default)]
struct Side { kind: u8, sub: [u8; 3], compress: u32, pre: bool, scale: bool, bits: u32, gain: u32, big: u32, table: [u32; 3], region: [u32; 2], quads: u32 }

/// Seconds spent in each part, filled by `Encoder::encode::<true>`.
#[derive(Default, Debug, Clone, Copy)]
pub struct Times { pub samples: f64, pub transforms: f64, pub quantise: f64, pub huffman: f64 }

pub struct Encoder {
    codes: Codes,
    rate: usize, // index in the header
    hz: usize,
    gain: f32,
    finest: i32,
    shaper: Shaper,
    #[cfg(test)]
    used: Vec<(Bands<i32>, u8)>,
    subbands: usize,
    /// where the bands end, in pairs
    edge: [usize; 22],
    /// by half of the big values: regions in the side information, ends of the first two in pairs
    split: Vec<([u32; 2], [usize; 2])>,
    /// Look for the cheapest Huffman regions, instead of a third of the bands in each: smaller
    /// files with the same sound, for some of the speed.
    pub search_regions: bool,
    lines: Box<[[f32; 576]; LANES]>,
    x34: Box<[[f32; 576]; LANES]>, // |x|^(3/4)
    /// the same two for the middle and side of a frame
    ms: Box<[[f32; 576]; 4]>,
    ms34: Box<[[f32; 576]; 4]>,
    pcm: Box<[[f32; 576]; LANES]>,
    q: Quantised,
    /// M/S for all frames or for none, instead of choosing
    pub stereo: Option<bool>,
    pub times: Times,
    /// frames in M/S
    pub in_ms: usize,
    /// granules with short blocks
    pub in_short: usize,
    /// bytes left empty, frames that needed a larger step
    pub padding: usize,
    pub coarser: usize,
}

impl Encoder {
    /// `gain` is the global_gain of a granule of middling level: the step is 2^((gain - 210) / 4),
    /// for samples within -1 to 1.
    pub fn new(hz: usize, gain: f32, subbands: usize, tuning: Tuning) -> Option<Encoder> {
        let rate = [44100, 48000, 32000].iter().position(|&r| r == hz)?;
        let mut band = BAND_LONG[rate].map(|w| w as usize);
        for i in 1..22 { band[i] += band[i - 1]; }
        let split = (0..=288).map(|pairs| {
            let n = band.iter().position(|&e| e >= 2 * pairs).unwrap() + 1;
            let r = [(n / 3).clamp(1, 16), (n / 3).clamp(1, 8)];
            let end = [band[r[0] - 1] / 2, band[(r[0] + r[1] - 1).min(21)] / 2];
            ([r[0] as u32 - 1, r[1] as u32 - 1], end.map(|e| e.min(pairs)))
        }).collect();
        Some(Encoder {
            codes: Codes::new(), rate, hz, gain, finest: FINEST,
            shaper: Shaper::new(rate, tuning),
            #[cfg(test)]
            used: vec![],
            subbands, edge: band.map(|e| e / 2), split, search_regions: true,
            lines: Box::new([[0.0; 576]; LANES]), x34: Box::new([[0.0; 576]; LANES]),
            ms: Box::new([[0.0; 576]; 4]), ms34: Box::new([[0.0; 576]; 4]), stereo: None, in_ms: 0, in_short: 0, pcm: Box::new([[0.0; 576]; LANES]),
            q: Quantised { pair: [0; 288], value: [0; 576], nonzero: 0, big: 0 },
            times: Times::default(), padding: 0, coarser: 0,
        })
    }

    /// Interleaved stereo in, a whole file out.
    pub fn encode<const TIME: bool>(&mut self, pcm: &[i16]) -> Vec<u8> {
        let mut clock = std::time::Instant::now();
        let mut lap = |t: &mut f64| if TIME {
            let now = std::time::Instant::now();
            *t += (now - clock).as_secs_f64();
            clock = now;
        };
        // The decoder's output is 1057 samples late.
        let group = LANES * 576; // values, both channels
        let frames = (pcm.len() / 2 + 1057).div_ceil(1152);
        let groups = frames.div_ceil(LANES / 4);
        let (rate, hz) = (self.rate, self.hz);
        let size = |b: usize| 144_000 * KBPS[b] / hz;
        // The main data of all frames in a row, and what goes around it: put together at the end.
        let mut data: Vec<u8> = Vec::with_capacity(pcm.len() / 8 + 16000);
        let mut heads: Vec<([u8; HEAD], usize)> = Vec::with_capacity(frames);
        let mut left = 0; // bytes that the frames so far have room for after their own data
        let mut analysis = Analysis::new();
        let mut attacks = Attacks::new();
        let (mut attack, mut before) = (false, 0); // in the granule before; its block type
        let mut last = vec![0i16; group + 2 * AHEAD];
        for g in 0..groups {
            let s = match pcm.get(g * group..(g + 1) * group + 2 * AHEAD) {
                Some(s) => s,
                None => {
                    let rest = pcm.get(g * group..).unwrap_or(&[]);
                    last.fill(0);
                    last[..rest.len()].copy_from_slice(rest);
                    &last
                }
            };
            // The lines that come with the samples of a granule are of a window centred on its
            // start, give or take the filters' delay. So an attack in these samples, from `AHEAD`
            // on, is for the short windows of the next granule, and this one leads to them.
            let ahead = &s[2 * AHEAD..];
            let mut kinds = [0u8; LANES / 2];
            for (i, s) in s[..group].chunks_exact(1152).enumerate() {
                let next = attacks.find(ahead[1152 * i..][..1152].try_into().unwrap(), self.shaper.tuning.jump);
                kinds[i] = match (attack, next, before == 2) {
                    (true, ..) | (_, true, true) => 2,
                    (_, true, _) => 1,
                    (_, _, true) => 3,
                    _ => 0,
                };
                (attack, before) = (next, kinds[i]);
                let [l, r] = self.pcm.get_disjoint_mut([2 * i, 2 * i + 1]).unwrap();
                // SAFETY: `s` has 1152 values, `l` and `r` 576 each.
                unsafe { deinterleave(s, l, r) };
            }
            lap(&mut self.times.samples);
            // SAFETY: all the arrays are of 576.
            unsafe {
                let x = from_fn(|l| self.lines[l].as_mut_ptr());
                analysis.run::<2>(from_fn(|l| self.pcm[l].as_ptr()), from_fn(|l| Block { kind: kinds[l / 2], mixed: false }), self.subbands, x);
            }
            for l in (0..LANES).filter(|l| kinds[l / 2] == 2) {
                let x = self.lines[l];
                for (y, &i) in self.lines[l].iter_mut().zip(&self.shaper.order) { *y = x[i as usize]; }
            }
            lap(&mut self.times.transforms);
            for f in 0..(LANES / 4).min(frames - g * (LANES / 4)) {
                let start = data.len();
                let kind = [kinds[2 * f], kinds[2 * f + 1]];
                let short = kind.map(|k| k == 2);
                self.in_short += short[0] as usize + short[1] as usize;
                data.reserve(4 * 3600 + 8 + SPAN);
                let wanted: [Wanted; 4] = from_fn(|i| {
                    let l = 4 * f + i;
                    // SAFETY: built for AVX2.
                    unsafe { pow34(&self.lines[l], &mut self.x34[l]) };
                    if short[i / 2] {
                        self.shaper.want_short(&self.x34[l], i & 1, self.gain, REFERENCE)
                    } else {
                        self.shaper.want(&self.x34[l], i & 1, self.gain, REFERENCE)
                    }
                });
                // The same step for the middle and side gives the same noise in left and right.
                // Where those ask for two steps, both take the smaller one.
                let both: [Wanted; 2] = from_fn(|g| {
                    let (l, r) = (&wanted[2 * g], &wanted[2 * g + 1]);
                    Wanted {
                        gain: Bands(from_fn(|b| l.gain.0[b].min(r.gain.0[b]))),
                        // (2 max / sqrt 2)^(3/4) at most
                        peak: Bands(from_fn(|b| l.peak.0[b].max(r.peak.0[b]) + 0.375)),
                    }
                });
                let (x, x34) = (&self.lines[4 * f..4 * f + 4], &self.x34[4 * f..4 * f + 4]);
                let use_ms = self.stereo != Some(false) && {
                    let mut gain = 0.0;
                    for c in [0, 2] {
                        let [m, s] = &mut self.ms[c..c + 2] else { unreachable!() };
                        let inv = [&wanted[c], &wanted[c + 1], &both[c / 2]].map(|w| inverse(&w.gain, short[c / 2]));
                        // SAFETY: built for AVX2.
                        gain += unsafe { mid_side(&x[c], &x[c + 1], m, s, &self.shaper.lines[short[c / 2] as usize], &inv) };
                    }
                    self.stereo == Some(true) || gain > 0.0
                };
                if use_ms {
                    // SAFETY: built for AVX2.
                    for i in 0..4 { unsafe { pow34(&self.ms[i], &mut self.ms34[i]) }; }
                }
                let (x, x34) = if use_ms { (&self.ms[..], &self.ms34[..]) } else { (x, x34) };
                let factors = |w: &Wanted, g: usize| {
                    if short[g] { self.shaper.factors_short(w, self.finest) } else { self.shaper.factors(w, self.finest) }
                };
                let factors: [Factors; 4] = if use_ms {
                    let f: [Factors; 2] = from_fn(|g| factors(&both[g], g));
                    [f[0], f[0], f[1], f[1]]
                } else {
                    from_fn(|i| factors(&wanted[i], i / 2))
                };
                self.in_ms += use_ms as usize;
                lap(&mut self.times.quantise);
                let room = |b: usize| left.min(SPAN - size(b)) + size(b) - HEAD;
                let mut more = 0;
                let mut share = [[false; 4]; 2];
                let (side, bytes) = loop {
                    let mut side = [Side::default(); 4];
                    // SAFETY: a granule and channel take less than 3600 bytes: 576 lines of at most
                    // 19 / 2 + 1 + 13 bits, and there are 4.
                    let mut w = Writer { p: unsafe { data.as_mut_ptr().add(start) }, acc: 0, n: 0 };
                    for (i, side) in side.iter_mut().enumerate() {
                        let f = &factors[i];
                        let gains = f.gains(more);
                        unsafe { quantise(&x[i], &x34[i], &self.shaper.lines[f.short as usize], &inverse34(&gains, f.short), &mut self.q) };
                        lap(&mut self.times.quantise);
                        let same = if i < 2 || short[0] || short[1] { [false; 4] } else {
                            GROUPS.map(|(a, b)| factors[i - 2].sf[a..b] == f.sf[a..b])
                        };
                        share[i & 1] = same;
                        let head = unsafe { put_factors(f, same, &mut w) };
                        *side = unsafe { huffman(&self.codes, &self.edge, if self.search_regions { None } else { Some(&self.split) }, kind[i / 2] != 0, &self.q, &mut w) };
                        side.bits += head;
                        side.gain = (f.gain + more).min(255) as u32;
                        (side.kind, side.sub) = (kind[i / 2], f.sub);
                        (side.compress, side.pre, side.scale) = (f.compress as u32, f.pre, f.scale);
                        lap(&mut self.times.huffman);
                    }
                    let bytes = w.p as usize - (data.as_ptr() as usize + start) + (w.n > 0) as usize;
                    let fits = bytes <= room(14) && side.iter().all(|s| s.bits as usize <= MAX_PART);
                    if fits {
                        #[cfg(test)]
                        for (i, f) in factors.iter().enumerate() {
                            self.used.push((f.gains(more), kind[i / 2]));
                        }
                        break (side, bytes);
                    }
                    more += 2;
                    self.coarser += 1;
                };
                let b = (1..15).find(|&b| room(b) >= bytes).unwrap();
                // What is left over beyond what the format can reach is filled with zeros, after
                // the data. What this frame cannot reach of what was left before goes the same
                // way, before the data.
                let back = left.min(SPAN - size(b));
                let (skip, rest) = (left - back, room(b) - bytes);
                left = rest.min(RESERVOIR);
                let fill = rest - left;
                self.padding += skip + fill;
                // SAFETY: reserved above; `bytes` are written by `huffman`, the others here.
                unsafe {
                    let p = data.as_mut_ptr().add(start);
                    if skip > 0 {
                        std::ptr::copy(p, p.add(skip), bytes);
                        std::ptr::write_bytes(p, 0, skip);
                    }
                    std::ptr::write_bytes(p.add(skip + bytes), 0, fill);
                    data.set_len(start + skip + bytes + fill);
                }
                heads.push((header(b, rate, use_ms, back as u32, share, &side), size(b)));
            }
            lap(&mut self.times.huffman);
        }
        self.padding += left;
        data.resize(data.len() + left, 0);

        // A silent first frame says how many frames and bytes there are, since the bitrate varies.
        let info = size(5);
        let total = info + heads.iter().map(|h| h.1).sum::<usize>();
        let mut out = Vec::with_capacity(total);
        out.extend_from_slice(&header(5, rate, false, 0, [[false; 4]; 2], &[Side::default(); 4]));
        out.extend_from_slice(b"Xing");
        for v in [3, frames as u32, total as u32] {
            out.extend_from_slice(&v.to_be_bytes());
        }
        out.resize(info, 0);
        let mut at = 0;
        for (head, size) in &heads {
            out.extend_from_slice(head);
            out.extend_from_slice(&data[at..at + size - HEAD]);
            at += size - HEAD;
        }
        assert!(at == data.len());
        lap(&mut self.times.huffman);
        out
    }
}

/// Scale factor bands that the second granule can take from the first.
const GROUPS: [(usize, usize); 4] = [(0, 6), (6, 11), (11, 16), (16, 21)];

/// Writes the scale factors, apart from the `same` groups. Returns the number of bits.
///
/// # Safety
/// `w` must have room for 16 bytes.
#[inline(always)]
unsafe fn put_factors(f: &Factors, same: [bool; 4], w: &mut Writer) -> u32 {
    let mut bits = 0;
    if f.short {
        for k in 0..6 {
            let len = SLEN[k / 3][f.compress as usize] as u32;
            for &v in &f.sf[6 * k..6 * k + 6] { w.put(v as u32, len); }
            bits += 6 * len;
            unsafe { w.flush() };
        }
        return bits;
    }
    for (k, (a, b)) in GROUPS.into_iter().enumerate() {
        let len = SLEN[k / 2][f.compress as usize] as u32;
        if same[k] || len == 0 { continue; }
        for &v in &f.sf[a..b] { w.put(v as u32, len); }
        bits += len * (b - a) as u32;
        unsafe { w.flush() };
    }
    bits
}

/// `back`: how many bytes before this frame its data starts.
fn header(bitrate: usize, rate: usize, ms: bool, back: u32, share: [[bool; 4]; 2], side: &[Side; 4]) -> [u8; HEAD] {
    let mut h = [0u8; HEAD + 8];
    // MPEG-1 Layer III, no CRC; joint stereo, original
    h[..4].copy_from_slice(&[0xff, 0xfb, (bitrate << 4 | rate << 2) as u8, 0x44 | (ms as u8) << 5]);
    let mut w = Writer { p: h[4..].as_mut_ptr(), acc: 0, n: 0 };
    w.put(back, 9);
    w.put(0, 3); // private bits
    for s in share.as_flattened() { w.put(*s as u32, 1); }
    for s in side {
        w.put(s.bits, 12);
        w.put(s.big, 9);
        w.put(s.gain, 8);
        w.put(s.compress, 4);
        w.put((s.kind != 0) as u32, 1);
        // SAFETY: 32 bytes are written in all, and 8 more are there.
        unsafe { w.flush() };
        if s.kind != 0 {
            w.put((s.kind as u32) << 1, 2 + 1); // not mixed
            s.table[..2].iter().for_each(|&t| w.put(t, 5));
            s.sub.iter().for_each(|&g| w.put(g as u32, 3));
        } else {
            s.table.iter().for_each(|&t| w.put(t, 5));
            w.put(s.region[0], 4);
            w.put(s.region[1], 3);
        }
        w.put((s.pre as u32) << 2 | (s.scale as u32) << 1 | s.quads, 3);
        unsafe { w.flush() };
    }
    h[..HEAD].try_into().unwrap()
}

#[inline(never)]
unsafe fn deinterleave(s: &[i16], l: &mut [f32; 576], r: &mut [f32; 576]) {
    unsafe {
        let k = _mm256_set1_ps(1.0 / 32768.0);
        for i in (0..576).step_by(8) {
            let v = _mm256_loadu_si256(s.as_ptr().add(2 * i).cast());
            let a = _mm256_srai_epi32::<16>(_mm256_slli_epi32::<16>(v));
            let b = _mm256_srai_epi32::<16>(v);
            _mm256_storeu_ps(l.as_mut_ptr().add(i), _mm256_mul_ps(_mm256_cvtepi32_ps(a), k));
            _mm256_storeu_ps(r.as_mut_ptr().add(i), _mm256_mul_ps(_mm256_cvtepi32_ps(b), k));
        }
    }
}

/// y = |x|^(3/4)
#[inline(never)]
unsafe fn pow34(x: &[f32; 576], y: &mut [f32; 576]) {
    unsafe {
        for i in (0..576).step_by(8) {
            let a = _mm256_andnot_ps(_mm256_set1_ps(-0.0), _mm256_loadu_ps(x.as_ptr().add(i)));
            _mm256_storeu_ps(y.as_mut_ptr().add(i), _mm256_sqrt_ps(_mm256_mul_ps(a, _mm256_sqrt_ps(a))));
        }
    }
}

/// m = (l + r) / sqrt 2, s = (l - r) / sqrt 2. Returns roughly how much they save, for steps of
/// 1 / `inv` (left, right, and both of middle and side): the difference between the sums of
/// log2(1 + |line| / step), which grows as the number of bits does.
#[inline(never)]
unsafe fn mid_side(l: &[f32; 576], r: &[f32; 576], m: &mut [f32; 576], s: &mut [f32; 576], lines: &Spread, inv: &[PerBand; 3]) -> f32 {
    unsafe {
        let k = _mm256_set1_ps(std::f32::consts::FRAC_1_SQRT_2);
        let (one, minus) = (_mm256_set1_ps(1.0), _mm256_set1_ps(-0.0));
        // A float's bits are its logarithm, with a straight line between powers of 2. 16 bits of
        // fraction are dropped: 72 values of up to 2^12 fit in a lane.
        let log = |x: __m256, inv: __m256| {
            _mm256_srli_epi32::<16>(_mm256_castps_si256(_mm256_fmadd_ps(_mm256_andnot_ps(minus, x), inv, one)))
        };
        let mut sum = _mm256_setzero_si256();
        for i in (0..576).step_by(8) {
            let (a, b) = (_mm256_loadu_ps(l.as_ptr().add(i)), _mm256_loadu_ps(r.as_ptr().add(i)));
            let (c, d) = (_mm256_mul_ps(_mm256_add_ps(a, b), k), _mm256_mul_ps(_mm256_sub_ps(a, b), k));
            _mm256_storeu_ps(m.as_mut_ptr().add(i), c);
            _mm256_storeu_ps(s.as_mut_ptr().add(i), d);
            let [il, ir, ims] = lines.get(i / 8, inv.each_ref());
            let lr = _mm256_add_epi32(log(a, il), log(b, ir));
            sum = _mm256_add_epi32(sum, _mm256_sub_epi32(lr, _mm256_add_epi32(log(c, ims), log(d, ims))));
        }
        std::mem::transmute::<__m256i, [i32; 8]>(sum).iter().sum::<i32>() as f32
    }
}

/// `x` is only read for its signs.
#[inline(never)]
unsafe fn quantise(x: &[f32; 576], x34: &[f32; 576], lines: &Spread, inv: &PerBand, q: &mut Quantised) {
    unsafe {
        let round = _mm256_set1_ps(ROUND);
        let one = _mm256_set1_epi16(1);
        let (mut nonzero, mut big) = (0, 0);
        for i in (0..576).step_by(16) {
            let half = |j: usize| {
                let x = _mm256_loadu_ps(x.as_ptr().add(i + j));
                let a = _mm256_loadu_ps(x34.as_ptr().add(i + j));
                let v = _mm256_cvttps_epi32(_mm256_fmadd_ps(a, lines.get((i + j) / 8, [inv])[0], round));
                (_mm256_min_epu32(v, _mm256_set1_epi32(QMAX as i32)), _mm256_srli_epi32::<31>(_mm256_castps_si256(x)))
            };
            let ((a, sa), (b, sb)) = (half(0), half(8));
            let v = _mm256_permute4x64_epi64::<0xd8>(_mm256_packus_epi32(a, b));
            let sign = _mm256_permute4x64_epi64::<0xd8>(_mm256_packus_epi32(sa, sb));
            _mm256_store_si256(q.value.as_mut_ptr().add(i).cast(), v);
            let low = _mm256_min_epu16(v, _mm256_set1_epi16(15));
            let p = _mm256_add_epi32(
                _mm256_madd_epi16(low, _mm256_set1_epi32(16 << 16 | 1)),
                _mm256_madd_epi16(sign, _mm256_set1_epi32(512 << 16 | 256)),
            );
            let p = _mm256_packus_epi32(p, p);
            _mm_store_si128(q.pair.as_mut_ptr().add(i / 2).cast(), _mm256_castsi256_si128(_mm256_permute4x64_epi64::<8>(p)));
            let above = |m: __m256i| 32 - (_mm256_movemask_epi8(m) as u32).leading_zeros() as usize;
            let end = above(_mm256_cmpgt_epi16(v, _mm256_setzero_si256()));
            nonzero = if end > 0 { i + end / 2 } else { nonzero };
            let end = above(_mm256_cmpgt_epi16(v, one));
            big = if end > 0 { i + end / 2 } else { big };
        }
        q.nonzero = (nonzero + 1) & !1;
        q.big = (big + 1) & !1;
    }
}

/// Linbits of the first table from 16, and from 24, that has at least as many, and its number.
static LINBITS: [[[u8; 2]; 14]; 2] = {
    let mut m = [[[0; 2]; 14]; 2];
    let mut i = 0;
    while i < 28 {
        let mut t = 16 + 8 * (i / 14);
        while (HUFF_SELECT[t][1] as usize) < i % 14 { t += 1; }
        m[i / 14][i % 14] = [HUFF_SELECT[t][1] as u8, t as u8];
        i += 1;
    }
    m
};

static KEEP: [u16; 16] = [!0, !0, !0, !0, !0, !0, !0, !0, 0, 0, 0, 0, 0, 0, 0, 0];

/// Nearly the cheapest cut of the first `pairs` pairs in 3 regions, which end with a band: the counts for
/// the side information, the ends of the first two in pairs, and the tables. `edge`: where the
/// bands end. The sound does not depend on it.
///
/// # Safety
/// `pairs` must be at most 288, and `edge` rise by 2 at least, to 288.
#[inline(never)]
unsafe fn cut(c: &Codes, edge: &[usize; 22], q: &Quantised, pairs: usize) -> ([u32; 2], [usize; 2], [u32; 3]) {
    unsafe {
        // sums over the bands so far of the lengths with each table
        let mut sum = [_mm256_setzero_si256(); 23];
        let mut top = [0u16; 24];
        // of the lengths with the best table of each band: no cut can do better
        let mut least = [0u16; 32];
        // the smallest of the tables that can code `top`, up to 15
        let fit = |d: __m256i, top: u16| {
            let d = _mm256_or_si256(d, _mm256_loadu_si256(UNFIT.get_unchecked(top as usize).as_ptr().cast()));
            let m = _mm_min_epu16(_mm256_castsi256_si128(d), _mm256_extracti128_si256::<1>(d));
            _mm_cvtsi128_si32(_mm_minpos_epu16(m)) as u32 & 0xffff
        };
        let large = |d: __m256i, top: u16| {
            let d: [u16; 16] = std::mem::transmute(d);
            let need = 16 - (top - 15).leading_zeros() as usize;
            let [a, b] = [0, 1].map(|k| (d[13 + k] as u32 + d[15] as u32 * LINBITS[k][need][0] as u32, LINBITS[k][need][1] as u32));
            if a.0 <= b.0 { a } else { b }
        };
        let (mut n, mut from) = (0, 0);
        let mut s = sum[0];
        while from < pairs {
            let end = *edge.get_unchecked(n);
            // The values from `pairs` on are 0 or 1, less than those before, so the whole band can
            // be looked at; its last vector overlaps the one before.
            let v = q.value.as_ptr();
            let (first, last) = (2 * from, 2 * end);
            let mut m = if last - first < 8 {
                _mm_max_epu16(_mm_loadl_epi64(v.add(first).cast()), _mm_loadl_epi64(v.add(last - 4).cast()))
            } else {
                _mm_loadu_si128(v.add(last - 8).cast())
            };
            let mut i = first;
            while i + 8 < last {
                m = _mm_max_epu16(m, _mm_loadu_si128(v.add(i).cast()));
                i += 8;
            }
            let t = !_mm_cvtsi128_si32(_mm_minpos_epu16(_mm_xor_si128(m, _mm_set1_epi8(-1)))) as u16;
            let to = end.min(pairs);
            let old = s;
            for &i in q.pair.get_unchecked(from..to) {
                s = _mm256_add_epi16(s, _mm256_cvtepu8_epi16(_mm_load_si128(c.all.0.as_ptr().add(i as usize & 255).cast())));
            }
            let d = _mm256_sub_epi16(s, old);
            *top.get_unchecked_mut(n) = t;
            let l = if t == 0 { 0 } else if t > 15 { large(d, t).0 } else { fit(d, t) };
            *least.get_unchecked_mut(n + 1) = *least.get_unchecked(n) + l as u16;
            n += 1;
            *sum.get_unchecked_mut(n) = s;
            from = end;
        }
        let bits = |a: usize, b: usize, top: u16| -> u32 {
            let d = _mm256_sub_epi16(*sum.get_unchecked(b), *sum.get_unchecked(a));
            if top == 0 { 0 } else if top > 15 { large(d, top).0 } else { fit(d, top) }
        };
        // from each band to the end, and no less than any cost past it
        let mut last = [0xffffu16; 32];
        last[n] = 0;
        let mut tops = [0u16; 23];
        for a in (0..n).rev() {
            tops[a] = tops[a + 1].max(top[a]);
            last[a] = bits(a, n, tops[a]) as u16;
        }
        // the largest value of up to 8 bands from a
        let most = |a: usize, n: usize| {
            let keep = _mm_loadu_si128(KEEP.as_ptr().add(8 - n).cast());
            let v = _mm_and_si128(_mm_loadu_si128(top.as_ptr().add(a).cast()), keep);
            !_mm_cvtsi128_si32(_mm_minpos_epu16(_mm_xor_si128(v, _mm_set1_epi8(-1)))) as u16
        };
        let mut best = (u32::MAX, 1, 1);
        let mut first = 0;
        for a in 1..=n.clamp(1, 16) {
            first = first.max(top[a - 1]);
            let head = bits(0, a, first);
            if a >= n {
                if head < best.0 { best = (head, a, 1); }
                break;
            }
            // Of the next 8 ends for the second region, only the most promising is counted: the
            // one where no choice of tables could cost less. Then all 8 for the best start: this finds
            // nearly all that there is to gain.
            let low = _mm_adds_epu16(_mm_loadu_si128(last.as_ptr().add(a + 1).cast()), _mm_loadu_si128(least.as_ptr().add(a + 1).cast()));
            let m = _mm_cvtsi128_si32(_mm_minpos_epu16(low)) as u32;
            if head + (m & 0xffff) >= best.0.saturating_add(least[a] as u32) { continue; }
            let k = (m >> 16) as usize + 1;
            let all = head + last[a + k] as u32 + bits(a, a + k, most(a, k));
            if all < best.0 { best = (all, a, k); }
        }
        let a = best.1;
        if a < n {
            let head = best.0 - last[a + best.2] as u32 - bits(a, a + best.2, most(a, best.2));
            let mut t = 0;
            for k in 1..=8.min(n - a) {
                t = t.max(top[a + k - 1]);
                let all = head + last[a + k] as u32 + bits(a, a + k, t);
                if all < best.0 { best = (all, a, k); }
            }
        }
        let (_, a, b) = best;
        let (ea, eb) = (a.min(n), (a + b).min(n));
        let table = [(0, ea), (ea, eb), (eb, n)].map(|(from, to)| {
            let top = top[from..to].iter().copied().fold(0, u16::max);
            let d = _mm256_sub_epi16(sum[to], sum[from]);
            if top == 0 { return 0; }
            if top > 15 { return large(d, top).1; }
            let d: [u16; 16] = std::mem::transmute(_mm256_or_si256(d, _mm256_loadu_si256(UNFIT[top as usize].as_ptr().cast())));
            LANE[(0..13).min_by_key(|&k| d[k]).unwrap()] as u32
        });
        ([a as u32 - 1, b as u32 - 1], [edge[a - 1], edge[(a + b - 1).min(21)]].map(|e| e.min(pairs)), table)
    }
}

/// The cheapest tables for regions that end at these pairs.
fn tables_for(c: &Codes, q: &Quantised, end: [usize; 3]) -> [u32; 3] {
    let mut tables = [0; 3];
    let mut from = 0;
    for (r, to) in end.into_iter().enumerate() {
        let p = &q.pair[from..to];
        let top = q.value[2 * from..2 * to].iter().copied().fold(0, u16::max) as u32;
        from = to;
        if top == 0 { continue; }
        let row = if top > 15 { 7 } else { ROW[top as usize] as usize };
        let cost: u64 = p.iter().map(|&i| c.cost[row][i as usize & 255]).sum();
        let field = |k: u32| (cost >> (16 * k) & 0xffff) as u32;
        tables[r] = if top <= 15 {
            let best = (0..3).min_by_key(|&k| field(k)).unwrap();
            CANDIDATES[row][best as usize] as u32
        } else {
            let need = |t: &usize| 1 << HUFF_SELECT[*t][1] > top - 15;
            let (a, b) = ((16..24).find(need).unwrap(), (24..32).find(need).unwrap());
            let all = |t: usize, k: u32| field(k) + field(3) * HUFF_SELECT[t][1] as u32;
            if all(a, 0) <= all(b, 1) { a as u32 } else { b as u32 }
        };
    }
    tables
}

/// Picks the tables and writes the codes of one granule and channel. `switched`: a short block, or
/// one before or after.
///
/// # Safety
/// `w` must have room for 3600 bytes.
#[inline(never)]
unsafe fn huffman(c: &Codes, edge: &[usize; 22], split: Option<&Vec<([u32; 2], [usize; 2])>>, switched: bool, q: &Quantised, w: &mut Writer) -> Side {
    let start = (w.p as usize, w.n);
    // quads that would go past the last line are not possible
    let mut quads = (q.nonzero - q.big).div_ceil(4);
    let mut pairs = q.big / 2;
    if q.big + 4 * quads > 576 {
        pairs += 1;
        quads -= 1;
    }
    // the regions are fixed, and only 2, next to short blocks too
    let (region, end, tables) = if switched {
        ([0; 2], [pairs.min(18), pairs], tables_for(c, q, [pairs.min(18), pairs, pairs]))
    } else if let Some(split) = split {
        let (region, end) = split[pairs];
        (region, end, tables_for(c, q, [end[0], end[1], pairs]))
    } else {
        unsafe { cut(c, edge, q, pairs) }
    };
    let mut side = Side { big: pairs as u32, region, ..Side::default() };
    let mut from = 0;
    for (r, to) in [end[0], end[1], pairs].into_iter().enumerate() {
        let p = &q.pair[from..to];
        from = to;
        let table = tables[r] as usize;
        if table == 0 { continue; }
        side.table[r] = table as u32;
        let [k, lin] = HUFF_SELECT[table].map(|v| v as u32);
        let codes = &c.pair[k as usize & 15];
        if lin == 0 {
            // 2 pairs are 42 bits at most
            for p in p.chunks(2) {
                for &i in p {
                    let e = codes[i as usize & 1023];
                    w.put(e & 0xffffff, e >> 24);
                }
                unsafe { w.flush() };
            }
        } else {
            let first = to - p.len();
            for (j, &i) in p.iter().enumerate() {
                let i = i as usize & 1023;
                let e = codes[i];
                if i & 15 != 15 && i >> 4 & 15 != 15 {
                    w.put(e & 0xffffff, e >> 24);
                } else {
                    // the code alone, then for each value its linbits and its sign
                    let signs = (i & 15 != 0) as u32 + (i >> 4 & 15 != 0) as u32;
                    w.put((e & 0xffffff) >> signs, (e >> 24) - signs);
                    for (v, s) in [(0, i >> 8 & 1), (1, i >> 9)] {
                        let v = q.value[2 * (first + j) + v] as u32;
                        if v >= 15 { w.put(v - 15, lin); }
                        if v > 0 { w.put(s as u32, 1); }
                    }
                }
                unsafe { w.flush() };
            }
        }
    }
    // values of 0 and 1, by fours: v is the first line, on top
    let at = |i: usize| {
        let [a, b] = [q.pair[pairs + 2 * i], q.pair.get(pairs + 2 * i + 1).copied().unwrap_or(0)].map(|p| p as usize);
        (a & 1) << 3 | (a >> 4 & 1) << 2 | (b & 1) << 1 | b >> 4 & 1
            | (a >> 8 & 1) << 7 | (a >> 9) << 6 | (b >> 8 & 1) << 5 | (b >> 9) << 4
    };
    let mut index = [0u8; 144];
    let mut bits = [0u32; 2];
    for i in 0..quads {
        let v = at(i);
        index[i] = v as u8;
        bits[0] += QUAD_LEN[0][v & 15] as u32;
        bits[1] += 4;
    }
    side.quads = (bits[1] < bits[0]) as u32;
    for i in index[..quads].chunks(4) {
        for &i in i {
            let e = c.quad[side.quads as usize][i as usize];
            w.put(e & 0xffffff, e >> 24);
        }
        unsafe { w.flush() };
    }
    side.bits = ((w.p as usize - start.0) * 8) as u32 + w.n - start.1;
    side
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dsp::Synth;

    /// Decodes with the decoder of `../decoder`, and compares with what the quantised lines should
    /// give through the synthesis alone. Any wrong code, table, region or count shows.
    fn check(hz: usize, gain: u8, level: f64, tilt: f64, width: f64, stereo: Option<bool>, tuning: Tuning) {
        let mut seed = 11u32;
        let mut low = [0f64; 2];
        let pcm: Vec<i16> = (0..2 * 1152 * 60 + 500).map(|i| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            let v = seed as f64 / 2f64.powi(31) - 1.0;
            let c = i & 1;
            low[c] += (v - low[c]) * tilt;
            let loud = if i / 9000 % 3 == 0 { 0.02 } else { 1.0 };
            // the right channel is the left one, and `width` of its own
            let v = if c == 0 { low[0] } else { low[0] * (1.0 - width) + low[1] * width };
            (v * level * loud) as i16
        }).collect();
        let mut e = Encoder::new(hz, gain as f32, 32, tuning).unwrap();
        e.stereo = stereo;
        e.search_regions = gain % 4 != 0;
        e.finest = 0; // to reach the tables for large values
        let mp3 = e.encode::<false>(&pcm);

        let mut ms = vec![];
        let mut at = 0;
        while at < mp3.len() {
            let h = &mp3[at..];
            assert!(h[0] == 0xff && h[1] == 0xfb);
            ms.push(h[3] >> 5 & 1 == 1);
            at += 144_000 * KBPS[(h[2] >> 4) as usize] / hz;
        }
        assert_eq!(at, mp3.len());
        let gains: Vec<&[(Bands<i32>, u8)]> = e.used.chunks(4).collect();
        assert_eq!(gains.len() + 1, ms.len());
        ms.remove(0);
        assert_eq!(ms.iter().filter(|m| **m).count(), e.in_ms);

        let len = pcm.len() / 2;
        let mut want = [vec![0f32; len + 20000], vec![0f32; len + 20000]];
        let (mut a, mut s) = (Analysis::new(), Synth::new());
        let mut q = Quantised { pair: [0; 288], value: [0; 576], nonzero: 0, big: 0 };
        let t: Vec<f32> = (0..=QMAX).map(|v| (v as f64).powf(4.0 / 3.0) as f32).collect();
        for g in 0..gains.len().div_ceil(LANES / 4) {
            let n = LANES / 2 * 576;
            let x: [[f32; 576]; LANES] = from_fn(|l| from_fn(|i|
                pcm.get(2 * (g * n + l / 2 * 576 + i) + l % 2).map_or(0.0, |&v| v as f32 / 32768.0)));
            let mut lines = [[0f32; 576]; LANES];
            let mut o = [[0f32; 576]; LANES];
            unsafe {
                let p = lines.each_mut().map(|l| l.as_mut_ptr());
                let used: [(Bands<i32>, u8); LANES] = from_fn(|l| gains.get(g * LANES / 4 + l / 4).map_or((Bands([210; 40]), 0), |g| g[l % 4]));
                let blocks = used.map(|u| Block { kind: u.1, mixed: false });
                a.run::<2>(x.each_ref().map(|l| l.as_ptr()), blocks, 32, p);
                let turn = |lines: &mut [[f32; 576]; LANES], l: usize| {
                    if l & 1 == 0 && ms.get(g * LANES / 4 + l / 4) == Some(&true) {
                        let (a, b) = (lines[l], lines[l + 1]);
                        let [m, s] = &mut lines[l..l + 2] else { unreachable!() };
                        mid_side(&a, &b, m, s, &e.shaper.lines[0], &[PerBand([1.0; 48]); 3]);
                    }
                };
                for l in 0..LANES { turn(&mut lines, l); }
                for l in 0..LANES {
                    let (gain, short) = (used[l].0, used[l].1 == 2);
                    let widths: Vec<usize> = if short {
                        (0..39).map(|b| BAND_SHORT[e.rate][b / 3] as usize).collect()
                    } else {
                        BAND_LONG[e.rate].iter().map(|&w| w as usize).collect()
                    };
                    let size: Vec<f32> = widths.iter().enumerate()
                        .flat_map(|(b, &w)| vec![2f32.powf((gain.0[b] - 210) as f32 / 4.0); w]).collect();
                    let order: [usize; 576] = from_fn(|i| if short { e.shaper.order[i] as usize } else { i });
                    let line: [f32; 576] = from_fn(|i| lines[l][order[i]]);
                    let mut x34 = [0f32; 576];
                    pow34(&line, &mut x34);
                    quantise(&line, &x34, &e.shaper.lines[short as usize], &inverse34(&gain, short), &mut q);
                    for i in 0..576 { lines[l][order[i]] = (t[q.value[i] as usize] * size[i]).copysign(line[i]); }
                }
                for l in 0..LANES { turn(&mut lines, l); }
                s.run::<2, false>(lines.each_ref().map(|l| l.as_ptr()), blocks, None, 576, o.each_mut().map(|l| l.as_mut_ptr()));
            }
            for l in 0..LANES {
                let at = g * n + l / 2 * 576;
                if at + 576 <= want[0].len() { want[l % 2][at..at + 576].copy_from_slice(&o[l]); }
            }
        }

        let mut d = mp3lab::Decoder::with_options(&mp3, mp3lab::Options { gapless: false, ..Default::default() }).unwrap();
        let mut got = [vec![], vec![]];
        let mut buf = [vec![0f32; mp3lab::MAX_SAMPLES], vec![0f32; mp3lab::MAX_SAMPLES]];
        loop {
            let [l, r] = &mut buf;
            let n = d.next(&mut [l, r]);
            if n == 0 { break; }
            for c in 0..2 { got[c].extend_from_slice(&buf[c][..n]); }
        }
        // the first frame may or may not be given as silence
        let skip = got[0].len() - gains.len() * 1152;
        assert!(skip == 0 || skip == 1152, "{skip}");
        let (mut err, mut peak, mut noise, mut signal) = (0f32, 0f32, 0f64, 0f64);
        for c in 0..2 {
            for i in 0..len {
                err = err.max((got[c][skip + i] - want[c][i]).abs());
                peak = peak.max(want[c][i].abs());
            }
            for i in 1057..len {
                let x = pcm[2 * (i - 1057) + c] as f64 / 32768.0;
                noise += (got[c][skip + i] as f64 - x).powi(2);
                signal += x * x;
            }
        }
        println!("{hz} gain {gain} {stereo:?}: {} bytes, {} of {} M/S, {} short, {} padding, {} requantised, error {err:e} of {peak}, SNR {:.1} dB",
            mp3.len(), e.in_ms, ms.len(), e.in_short, e.padding, e.coarser, 10.0 * (signal / noise).log10());
        assert!(level == 0.0 || tuning.jump > 1.0 || e.in_short > 30, "{} short", e.in_short);
        assert!(err < 3e-6 * peak.max(0.1), "{err} {peak}");
    }

    #[test]
    fn decodes_to_the_quantised_lines() {
        // as by default, and with larger factors than a small step can carry
        let wild = Tuning { shape: 1.2, tilt: -6.0, ..Tuning::DEFAULT };
        // and with short blocks in many places
        for tuning in [Tuning::DEFAULT, wild, Tuning { tilt: 6.0, jump: 0.9, ..wild }, Tuning { jump: 0.9, ..wild }] {
        for stereo in [Some(false), Some(true), None] {
            for gain in (110..230).step_by(6) {
                check(44100, gain, 30000.0, 0.02, 1.0, stereo, tuning);
            }
            for width in [0.0, 0.1, 0.5] {
                check(44100, 165, 30000.0, 0.1, width, stereo, tuning);
            }
            check(48000, 165, 30000.0, 0.3, 0.3, stereo, tuning);
            check(32000, 165, 30000.0, 0.3, 0.3, stereo, tuning);
            check(32000, 120, 30000.0, 0.9, 1.0, stereo, tuning);
            check(44100, 100, 300.0, 0.1, 1.0, stereo, tuning);
            check(44100, 170, 0.0, 0.1, 1.0, stereo, tuning);
        }
        }
    }

    /// Each pair table must be a complete prefix code.
    #[test]
    fn codes_are_complete() {
        let c = Codes::new();
        for k in 1..16 {
            let sum: f64 = c.pair[k][..256].iter().enumerate().map(|(i, e)| {
                let signs = (i & 15 != 0) as u32 + (i >> 4 != 0) as u32;
                // small tables do not have all the pairs
                if e >> 24 == signs { 0.0 } else { 0.5f64.powi(((e >> 24) - signs) as i32) }
            }).sum();
            assert!((sum - 1.0).abs() < 1e-12, "table {k}: {sum}");
        }
    }
}

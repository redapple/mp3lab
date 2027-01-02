//! MPEG-1, 2 and 2.5 Layer III decoder built for throughput: it decodes several frames per batch,
//! interleaving their Huffman codes and running the transforms across them.
//!
//! 64-bit ARM, or x86-64: built for AVX2, FMA and BMI2, or for SSE2 with the `sse2` feature.
//! Damaged granules come out silent.

#[cfg(not(any(
    target_arch = "aarch64",
    all(target_arch = "x86_64", feature = "sse2"),
    all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma", target_feature = "bmi2")
)))]
compile_error!("build for aarch64, or x86-64 with -C target-cpu=x86-64-v3 or better, or with the sse2 feature");

pub mod dsp;
pub mod huff;
#[cfg_attr(target_arch = "aarch64", path = "simd_neon.rs")]
#[cfg_attr(all(not(target_arch = "aarch64"), feature = "sse2"), path = "simd_sse2.rs")]
#[cfg_attr(all(not(target_arch = "aarch64"), not(feature = "sse2")), path = "simd_avx2.rs")]
mod simd;
mod tables;

use dsp::{Block, Synth};
use huff::{BATCH, Stream};
use std::ops::Range;
#[cfg(all(target_arch = "x86_64", not(feature = "sse2")))]
use std::arch::x86_64::*;
use tables::*;

#[derive(Clone, Copy, Debug)]
pub struct Options {
    /// MPEG-1 frames per batch. MPEG-2 and 2.5 frames are half as long, so a batch holds twice as
    /// many. The transforms work on 8 granules at a time, so this is rounded up to a
    /// multiple of 2 frames for stereo output, 4 for mono, and limited to 16 stereo or 32 mono
    /// frames of input. The samples do not depend on it. 2 stereo frames (52 ms at 44.1 kHz)
    /// are 5 to 6% slower than 8.
    pub frames: usize,
    /// Mix stereo files to (left + right) / 2, before the transforms.
    pub mono: bool,
    /// Give half the sample rate if that is at least this many Hz: the upper half of the spectrum
    /// is not decoded. With 16000, 44.1, 48 and 32 kHz files are halved, lower rates are not. 0
    /// halves every file. The content is flat up to 0.47 times the new rate; above that, it is
    /// partly aliased.
    pub min_rate: Option<u32>,
    /// Remove the samples that the encoder and decoder delays and the padding add at both ends,
    /// as told by the LAME tag, so that the output lines up with what was encoded. Files without
    /// that tag are left as they are.
    pub gapless: bool,
}
impl Default for Options {
    fn default() -> Self {
        Options { frames: 8, mono: false, min_rate: None, gapless: true }
    }
}

/// Samples per channel that the largest batch can hold, stereo or mono.
pub const MAX_SAMPLES: usize = BATCH * 576;

/// Scale factors in each of the four groups, for long, short and mixed blocks. MPEG-2 has `LSF_NSF`.
const SF_GROUPS: [[u8; 4]; 3] = [[6, 5, 5, 5], [9, 9, 9, 9], [8, 9, 9, 9]];

/// Of MPEG-1; MPEG-2 has half of these, MPEG-2.5 a quarter.
const RATES: [u32; 3] = [44100, 48000, 32000];
/// MPEG-1, then MPEG-2 and 2.5.
const KBPS: [[usize; 15]; 2] = [
    [0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320],
    [0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160],
];
const MAX_FRAME: usize = 1441;
/// Samples by which the output of a Layer III decoder lags its input.
const DECODER_DELAY: u64 = 529;
/// Lines that matter at half rate: 16 subbands, and what antialiasing takes from the next one.
const HALF_LINES: usize = 296;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Format {
    pub sample_rate: u32,
    pub channels: usize,
}

#[derive(Clone, Copy)]
struct Header {
    /// 0 to 8: the rates of MPEG-1, 2 and 2.5, as in the band tables.
    rate: usize,
    channels: usize,
    len: usize,
    crc: bool,
    ms: bool,
    intensity: bool,
}

fn header(d: &[u8]) -> Option<Header> {
    let h = d.get(..4)?;
    // 11 bits of sync word, then Layer III
    if h[0] != 0xff || h[1] & 0xe6 != 0xe2 {
        return None;
    }
    let version = match h[1] >> 3 & 3 {
        3 => 0, // MPEG-1
        2 => 1, // MPEG-2
        0 => 2, // MPEG-2.5
        _ => return None,
    };
    let lsf = (version > 0) as usize;
    let kbps = *KBPS[lsf].get(h[2] as usize >> 4)?;
    let rate = h[2] as usize >> 2 & 3;
    if kbps == 0 || rate == 3 {
        return None;
    }
    let joint = h[3] >> 6 == 1;
    Some(Header {
        rate: rate + 3 * version,
        channels: if h[3] >> 6 == 3 { 1 } else { 2 },
        len: (144_000 >> lsf) * kbps / (RATES[rate] >> version) as usize + (h[2] as usize >> 1 & 1),
        crc: h[1] & 1 == 0,
        ms: joint && h[3] & 0x20 != 0,
        intensity: joint && h[3] & 0x10 != 0,
    })
}

/// The start of a file, up to the end of the frame that reaches `seconds`.
pub fn first_seconds(data: &[u8], seconds: u32) -> Option<&[u8]> {
    let d = Decoder::new(data)?;
    let mut left = (d.format.sample_rate as u64 * seconds as u64).div_ceil(576 * d.per_frame as u64);
    let mut at = d.at;
    while left > 0 && at < data.len() {
        match header(&data[at..]) {
            Some(h) => {
                at += h.len;
                left -= 1;
            }
            None => at += 1,
        }
    }
    Some(&data[..at.min(data.len())])
}

fn side_info_len(lsf: bool, channels: usize) -> usize {
    match (lsf, channels) {
        (false, 2) => 32,
        (false, _) | (true, 2) => 17,
        (true, _) => 9,
    }
}

/// MPEG-2 `scalefac_compress` is one number made of four lengths. Each row of `LSF_NSF` has its first
/// number and how many values each length can take. The last three rows are for the right channel
/// of intensity stereo, where the lowest bit is left out.
const LSF_LENGTHS: [(usize, [usize; 4]); 6] = [
    (0, [5, 5, 4, 4]), (400, [5, 5, 4, 1]), (500, [3, 3, 1, 1]),
    (0, [6, 6, 6, 1]), (180, [4, 4, 4, 1]), (244, [3, 3, 1, 1]),
];

/// The row of `LSF_LENGTHS` and `LSF_NSF`, and the length of each group of scale factors.
fn lsf_lengths(sfc: usize, right: bool) -> (usize, [u32; 4]) {
    let (rows, n) = if right { (3..6, sfc >> 1) } else { (0..3, sfc) };
    let row = rows.rev().find(|&r| LSF_LENGTHS[r].0 <= n).unwrap();
    let (first, sizes) = LSF_LENGTHS[row];
    let mut n = n - first;
    let mut len = [0; 4];
    for (l, size) in len.iter_mut().zip(sizes).rev() {
        *l = (n % size) as u32;
        n /= size;
    }
    (row, len)
}

// Intensity stereo sends one channel, and for each band its place between left and right. Places
// are numbered over all versions: 7 of MPEG-1, then 32 of MPEG-2 in fine steps, 32 in coarse ones.
const LSF_PLACES: [u8; 2] = [7, 7 + 32];
/// A band in plain or M/S stereo.
const NO_PLACE: u8 = 7 + 64;

/// What left and right get of the one channel, by place. With M/S stereo the gain of the frame
/// is 1/sqrt(2) lower, `ms` makes up for it.
fn place_gains(ms: bool) -> [[f32; 2]; NO_PLACE as usize] {
    let scale = if ms { std::f64::consts::SQRT_2 } else { 1.0 };
    std::array::from_fn(|p| {
        let gains = if p < 7 {
            // tan(angle) is left / right, and the two add up to 1
            let (right, left) = (p as f64 * std::f64::consts::PI / 12.0).sin_cos();
            [right / (right + left), left / (right + left)]
        } else {
            // one side is lowered, in turns: 0 none, 1 left, 2 right, 3 left by 2 steps...
            let (p, step) = if p < 39 { (p - 7, 0.25) } else { (p - 39, 0.5) };
            let low = 2f64.powf(-step * p.div_ceil(2) as f64);
            if p % 2 == 1 { [low, 1.0] } else { [1.0, low] }
        };
        gains.map(|g| (g * scale) as f32)
    })
}

/// Mid and side to left and right; the gain of the frame has the 1/sqrt(2).
fn mid_side(a: &mut [f32], b: &mut [f32], lines: Range<usize>) {
    for (x, y) in a[lines.clone()].iter_mut().zip(&mut b[lines]) {
        (*x, *y) = (*x + *y, *x - *y);
    }
}

/// One band of one window, in the order of the data.
struct Band {
    lines: Range<usize>,
    windows: Range<usize>, // a long band is in all three
    factor: Option<usize>, // its scale factor, which the last band does not have
}

/// What follows from the bands, for one kind of block.
struct Layout {
    bands: Vec<Band>,
    ends: Vec<u16>, // of the bands, packed for the loop over the gains
    long: usize, // how many are long
    /// Pairs in the first Huffman region when the file does not say it.
    first_region: u16,
}

fn layouts(rate: usize) -> [Layout; 3] {
    let mixed_long = if rate < 3 { 8 } else { 6 };
    // the last number is how many bands the first region covers
    [(22, 13, 8), (0, 0, 9), (mixed_long, 3, mixed_long)].map(|(long, short, first)| {
        let bands = bands(rate, long, short);
        let first_region = bands[first - 1].lines.end as u16 / 2;
        Layout { ends: bands.iter().map(|b| b.lines.end as u16).collect(), long, bands, first_region }
    })
}

/// The bands of a granule with this many long ones, then short ones from `short` on.
fn bands(rate: usize, long: usize, short: usize) -> Vec<Band> {
    let mut all = Vec::new();
    let mut at = 0;
    let mut add = |n: u8, windows, last| {
        let factor = if last { None } else { Some(all.len()) };
        all.push(Band { lines: at..at + n as usize, windows, factor });
        at += n as usize;
    };
    for i in 0..long {
        add(BAND_LONG[rate][i], 0..3, i == 21);
    }
    for i in short..13 {
        for w in 0..3 {
            add(BAND_SHORT[rate][i], w..w + 1, i == 12);
        }
    }
    all
}

/// Where the sound starts and ends in the decoded samples, from a Xing/Info tag with the LAME
/// extension. `spf` is the number of samples per frame. The end is `u64::MAX` if unknown.
fn gapless_range(tag: &[u8], spf: u64) -> Option<(u64, u64)> {
    let word = |at: usize| Some(u32::from_be_bytes(tag.get(at..at + 4)?.try_into().unwrap()));
    let flags = word(4)?;
    let mut at = 8;
    let mut frames = None;
    if flags & 1 != 0 {
        frames = Some(word(at)? as u64);
        at += 4;
    }
    // file size, table of contents, quality
    for (flag, len) in [(2, 4), (4, 100), (8, 4)] {
        if flags & flag != 0 {
            at += len;
        }
    }
    let lame = tag.get(at..at + 24)?;
    if !matches!(&lame[..4], b"LAME" | b"Lavf" | b"Lavc") {
        return None;
    }
    let delay = (lame[21] as u64) << 4 | (lame[22] >> 4) as u64;
    let padding = (lame[22] as u64 & 15) << 8 | lame[23] as u64;
    let end = match frames {
        Some(n) if n > 0 => (n * spf + DECODER_DELAY).saturating_sub(padding).min(n * spf),
        _ => u64::MAX,
    };
    Some((delay + DECODER_DELAY, end))
}

struct Bits<'a> {
    d: &'a [u8],
    pos: usize,
}
impl Bits<'_> {
    /// Up to 25 bits; `d` must go on for 4 bytes.
    #[inline(always)]
    fn get(&mut self, n: u32) -> u32 {
        let b = self.pos >> 3;
        let v = u32::from_be_bytes(self.d[b..b + 4].try_into().unwrap());
        let v = v << (self.pos & 7);
        self.pos += n as usize;
        if n == 0 { 0 } else { v >> (32 - n) }
    }
}

#[derive(Clone, Copy)]
struct Granule {
    block: Block,
    ms: bool,
    intensity: bool,
    /// How far long bands and each window are below the loudest gain, in steps of 2^(1/4).
    down: usize,
    down_window: [usize; 3],
    preflag: bool,
    sf_shift: u32,
    sf: [u8; 40],
    /// Right channel of intensity stereo: what the scale factors mean as places.
    places: [u8; 40],
}
impl Granule {
    const EMPTY: Granule = Granule {
        block: Block { kind: 0, mixed: false }, ms: false, intensity: false, down: 0, down_window: [0; 3],
        preflag: false, sf_shift: 0, sf: [0; 40], places: [NO_PLACE; 40],
    };
}

/// Input of the transforms: 8 lanes.
struct Group {
    xr: [*const f32; dsp::LANES],
    blocks: [Block; dsp::LANES],
    second: Option<dsp::Second>,
    nonzero: usize,
}

pub struct Decoder<'a> {
    data: &'a [u8],
    at: usize,
    format: Format, // of the output
    channels: usize, // of the file
    half: bool,
    short_end: usize, // for half rate, end of the short bands that are needed
    rate: usize, // as in `Header`
    per_frame: usize, // granules: 2 for MPEG-1, 1 otherwise
    skip: u64, // output samples still to drop
    left: u64, // output samples still to give, after those
    tables: Box<huff::Tables>,
    synth: Box<Synth>,
    batch: usize, // streams per batch, a multiple of dsp::LANES
    streams: Box<[Stream; BATCH]>, // a slice of `batch` is 5% slower
    granules: [Granule; BATCH],
    gains: Box<[f32; 576 + 32]>,
    /// By lane, or by lane and file channel when mixing to mono.
    lines: Box<[[f32; 576 + 32]; 2 * dsp::LANES]>,
    /// Main data without headers: up to 511 bytes of reservoir, then the batch.
    main: Vec<u8>,
    main_len: usize,
    pow43: Vec<f32>,
    /// By the 10 upper bits of a pair's table entry (two values below 16 and their signs), the
    /// two lines before the gain.
    #[cfg(any(feature = "sse2", target_arch = "aarch64"))]
    pair43: Box<[[f32; 2]; 1024]>,
    gain: [f32; 512], // by steps below the loudest one, 2^(45 / 4)
    layouts: [Layout; 3], // long, short and mixed blocks
    place_gains: [[[f32; 2]; NO_PLACE as usize]; 2], // without and with M/S stereo
}

impl<'a> Decoder<'a> {
    /// Decodes with the default options. None if there is no Layer III frame.
    pub fn new(data: &'a [u8]) -> Option<Self> {
        Self::with_options(data, Options::default())
    }

    pub fn with_options(data: &'a [u8], o: Options) -> Option<Self> {
        let mut at = 0;
        if data.len() > 10 && &data[..3] == b"ID3" {
            at = 10 + data[6..10].iter().fold(0, |a, &b| a << 7 | (b & 127) as usize);
        }
        // two headers in a row, with the same sample rate
        let h = loop {
            let h = header(data.get(at..)?);
            if let Some(h) = h
                && (at + h.len == data.len()
                    || data.get(at + h.len..).and_then(header).is_some_and(|n| n.rate == h.rate))
            {
                break h;
            }
            at += 1;
        };
        // a frame that describes the file holds no sound
        let lsf = h.rate >= 3;
        let tag = at + 4 + side_info_len(lsf, h.channels);
        let mut range = (0, u64::MAX);
        if matches!(data.get(tag..tag + 4), Some(b"Xing" | b"Info")) {
            if o.gapless {
                let frame = &data[..data.len().min(at + h.len)];
                range = gapless_range(&frame[tag..], if lsf { 576 } else { 1152 }).unwrap_or(range);
            }
            at += h.len;
        }
        let channels = if o.mono { 1 } else { h.channels };
        let group = dsp::LANES * h.channels / channels;
        // in streams, so that it holds as much audio for every version
        let batch = (o.frames.min(BATCH) * 2 * h.channels).next_multiple_of(group).clamp(group, BATCH);
        let per_frame = if lsf { 1 } else { 2 };
        let mut short_end = 0;
        for n in BAND_SHORT[h.rate] {
            if short_end < HALF_LINES {
                short_end += 3 * n as usize;
            }
        }
        let sample_rate = RATES[h.rate % 3] >> (h.rate / 3);
        let half = o.min_rate.is_some_and(|min| sample_rate / 2 >= min);
        let (mut start, mut end) = range;
        if half {
            start = start.div_ceil(2);
            if end != u64::MAX {
                end = end.div_ceil(2);
            }
        }
        Some(Decoder {
            layouts: layouts(h.rate),
            place_gains: [false, true].map(place_gains),
            skip: start,
            left: end.saturating_sub(start),
            batch,
            data,
            at,
            format: Format { sample_rate: sample_rate >> half as u32, channels },
            channels: h.channels,
            half,
            short_end,
            rate: h.rate,
            per_frame,
            tables: huff::Tables::new(),
            synth: Synth::new(),
            streams: Box::new([Stream::EMPTY; BATCH]),
            granules: [Granule::EMPTY; BATCH],
            gains: Box::new([0.0; 608]),
            lines: Box::new([[0.0; 608]; 2 * dsp::LANES]),
            // a mono frame is `per_frame` streams
            main: vec![0; 511 + batch / per_frame * MAX_FRAME + huff::PAD],
            main_len: 0,
            pow43: (0..8207).map(|i| (i as f64).powf(4.0 / 3.0) as f32).collect(),
            #[cfg(any(feature = "sse2", target_arch = "aarch64"))]
            pair43: Box::new(std::array::from_fn(|i| {
                let line = |v: usize, sign: usize| (v as f64).powf(4.0 / 3.0) as f32 * if sign == 1 { -1.0 } else { 1.0 };
                [line(i & 15, i >> 8 & 1), line(i >> 4 & 15, i >> 9)]
            })),
            gain: std::array::from_fn(|i| 2f64.powf((45.0 - i as f64) / 4.0) as f32),
        })
    }

    /// Of the samples that `next` gives.
    pub fn format(&self) -> Format {
        self.format
    }

    /// Samples per channel in a full batch, at most `MAX_SAMPLES`.
    pub fn batch_samples(&self) -> usize {
        self.batch / self.channels * self.granule()
    }

    /// Samples per granule.
    fn granule(&self) -> usize {
        if self.half { 288 } else { 576 }
    }

    /// Decodes the next batch and returns the number of samples per channel, 0 at the end of
    /// the data. `out` holds one slice of at least `batch_samples()` per channel.
    pub fn next(&mut self, out: &mut [&mut [f32]]) -> usize {
        while self.left > 0 {
            let n = self.decode(out);
            if n == 0 {
                break;
            }
            let from = (n as u64).min(self.skip) as usize;
            self.skip -= from as u64;
            let n = ((n - from) as u64).min(self.left) as usize;
            if n == 0 {
                continue;
            }
            if from > 0 {
                out.iter_mut().for_each(|o| o.copy_within(from..from + n, 0));
            }
            self.left -= n as u64;
            return n;
        }
        0
    }

    /// `next` without the trimming.
    fn decode(&mut self, out: &mut [&mut [f32]]) -> usize {
        let ch = self.format.channels;
        assert!(out.len() == ch && out.iter().all(|o| o.len() >= self.batch_samples()));

        let mut n = 0;
        while n < self.batch && self.frame(n) {
            n += self.per_frame * self.channels;
        }
        if n == 0 {
            return 0;
        }
        // SAFETY: `frame` keeps every stream inside the main data, which is followed by PAD
        // bytes, and region sizes add up to at most 288 pairs.
        unsafe { huff::decode(&self.tables, &mut self.streams[..n], self.main.as_ptr()) };

        let granules = n / self.channels;
        let samples = self.granule();
        for first in (0..granules).step_by(dsp::LANES / ch) {
            let count = (granules - first).min(dsp::LANES / ch);
            let mut group = if ch < self.channels { self.mixed_group(first, count) } else { self.group(first, count) };
            group.nonzero = group.nonzero.min(576);
            let mut pcm = [std::ptr::null_mut(); dsp::LANES];
            for l in 0..dsp::LANES {
                let g = first + l / ch;
                pcm[l] = out[l % ch][g * samples..(g + 1) * samples].as_mut_ptr();
            }
            let Group { xr, blocks, second, nonzero } = group;
            // SAFETY: `xr` points to arrays of `lines`, `pcm` covers one granule of samples for
            // each lane, and these do not overlap.
            unsafe {
                match (ch, self.half) {
                    (2, false) => self.synth.run::<2, false>(xr, blocks, second, nonzero, pcm),
                    (2, true) => self.synth.run::<2, true>(xr, blocks, second, nonzero, pcm),
                    (_, false) => self.synth.run::<1, false>(xr, blocks, second, nonzero, pcm),
                    (_, true) => self.synth.run::<1, true>(xr, blocks, second, nonzero, pcm),
                }
            }
        }
        // keep the reservoir
        let keep = self.main_len.min(511);
        self.main.copy_within(self.main_len - keep..self.main_len, 0);
        self.main_len = keep;
        granules * samples
    }

    /// Lines of `count` granules from `first` on, one channel per lane.
    fn group(&mut self, first: usize, count: usize) -> Group {
        let ch = self.channels;
        let mut nonzero = 0;
        let mut blocks = [Block::default(); dsp::LANES];
        for l in 0..dsp::LANES {
            if l < count * ch {
                nonzero = nonzero.max(self.dequant(first * ch + l, l));
                blocks[l] = self.granules[first * ch + l].block;
            } else {
                self.lines[l] = [0.0; 608];
            }
        }
        for l in (0..count * ch).step_by(ch) {
            let id = first * ch + l;
            if ch == 2 {
                self.stereo(id, l, nonzero);
            }
            for c in 0..ch {
                if self.granules[id + c].block.kind == 2 {
                    self.reorder(id + c, l + c);
                    nonzero = 576;
                }
            }
        }
        Group { xr: std::array::from_fn(|l| self.lines[l].as_ptr()), blocks, second: None, nonzero }
    }

    /// The same for a stereo file mixed to mono, one granule per lane.
    fn mixed_group(&mut self, first: usize, count: usize) -> Group {
        let mut nonzero = 0;
        let mut blocks = [[Block::default(); dsp::LANES]; 2];
        let mut two = [false; dsp::LANES];
        for l in 0..dsp::LANES {
            let (id, at) = (2 * (first + l), 2 * l);
            if l >= count {
                self.lines[at] = [0.0; 608];
                continue;
            }
            let b = [self.granules[id].block, self.granules[id + 1].block];
            blocks[0][l] = b[0];
            let mut end = self.dequant(id, at);
            if self.streams[id + 1].skip {
                // mid of M/S stereo: with its gain, already (left + right) / 2
                if b[0].kind == 2 {
                    self.reorder(id, at);
                    end = 576;
                }
            } else {
                end = end.max(self.dequant(id + 1, at + 1));
                self.stereo(id, at, end);
                let [x, y] = &mut self.lines[at..at + 2] else { unreachable!() };
                if b[0] == b[1] {
                    for (x, y) in x.iter_mut().zip(y) {
                        *x = (*x + *y) * 0.5;
                    }
                } else {
                    // different transforms: they can only be added after the IMDCT
                    x.iter_mut().chain(y).for_each(|x| *x *= 0.5);
                    blocks[1][l] = b[1];
                    two[l] = true;
                }
                for c in 0..if b[0] == b[1] { 1 } else { 2 } {
                    if b[c].kind == 2 {
                        self.reorder(id + c, at + c);
                        end = 576;
                    }
                }
            }
            nonzero = nonzero.max(end);
        }
        static SILENCE: [f32; 576] = [0.0; 576];
        let second =
            std::array::from_fn(|l| if two[l] { self.lines[2 * l + 1].as_ptr() } else { SILENCE.as_ptr() });
        Group {
            xr: std::array::from_fn(|l| self.lines[2 * l].as_ptr()),
            blocks: blocks[0],
            second: two.contains(&true).then_some((second, blocks[1])),
            nonzero,
        }
    }

    /// Reads the side info and scale factors of the next frame into streams `first`...
    fn frame(&mut self, first: usize) -> bool {
        let ch = self.channels;
        let h = loop {
            let Some(d) = self.data.get(self.at..) else { return false };
            if d.len() < 4 {
                return false;
            }
            match header(d) {
                Some(h) if h.rate == self.rate && h.channels == ch && h.len <= d.len() => break h,
                _ => self.at += 1,
            }
        };
        let d = &self.data[self.at..self.at + h.len];
        self.at += h.len;
        let side = if h.crc { 6 } else { 4 };
        let lsf = self.rate >= 3;
        let side_len = side_info_len(lsf, ch);
        let mut si = [0u8; 40];
        si[..side_len].copy_from_slice(&d[side..side + side_len]);
        let body = &d[side + side_len..];
        let mut b = Bits { d: &si, pos: 0 };

        let back = b.get(if lsf { 8 } else { 9 }) as usize;
        // private bits
        b.get(match (lsf, ch) {
            (false, 2) => 3,
            (false, _) => 5,
            (true, 2) => 2,
            (true, _) => 1,
        });
        let mut scfsi = [0; 2];
        if !lsf {
            for s in &mut scfsi[..ch] {
                *s = b.get(4);
            }
        }
        let lost = back > self.main_len;
        let mut pos = (self.main_len - back.min(self.main_len)) * 8;
        self.main[self.main_len..self.main_len + body.len()].copy_from_slice(body);
        self.main_len += body.len();

        for i in 0..self.per_frame * ch {
            let (gr, c, id) = (i / ch, i % ch, first + i);
            let len = b.get(12) as usize;
            let big = b.get(9) as usize;
            // M/S stereo is 2 steps lower, 1/sqrt(2)
            let down = 255 - b.get(8) as usize + if h.ms { 2 } else { 0 };
            let sfc = b.get(if lsf { 9 } else { 4 }) as usize;
            let mut block = Block::default();
            let mut select = [0; 3];
            let mut down_window = [down; 3];
            let (r0, r1);
            if b.get(1) == 1 {
                block.kind = b.get(2) as u8;
                block.mixed = b.get(1) == 1;
                select[0] = b.get(5);
                select[1] = b.get(5);
                down_window = down_window.map(|d| d + 8 * b.get(3) as usize);
                (r0, r1) = (self.layouts[block.layout()].first_region as usize, 288);
            } else {
                select = select.map(|_| b.get(5));
                // the last band of the first two regions
                let a = b.get(4) as usize;
                let n = a + 1 + b.get(3) as usize;
                (r0, r1) = [a, n.min(21)].map(|k| self.layouts[0].bands[k].lines.end / 2).into();
            }
            // MPEG-2 has no preflag bit, `scalefac_compress` implies it
            let mut preflag = !lsf && b.get(1) == 1;
            let sf_shift = b.get(1) + 1;
            let s = &mut self.streams[id];
            s.quad_table = b.get(1) as u8;
            let (r0, r1) = (r0.min(big), r1.min(big));
            s.regions = [r0 as u16, (r1 - r0) as u16, (big - r1) as u16];
            for k in 0..3 {
                let t = HUFF_SELECT[select[k] as usize];
                s.table[k] = t[0];
                s.linbits[k] = t[1];
            }
            let end = pos + len;
            s.bad = lost || big > 288 || end > self.main_len * 8;

            // scale factors
            let mut m = Bits { d: &self.main, pos };
            pos = end;
            let mut sf = [0u8; 40];
            let mut places = [NO_PLACE; 40];
            let right = h.intensity && c == 1;
            let (counts, lengths) = if lsf {
                // the right channel of intensity stereo codes its lengths in another way
                let (row, lengths) = lsf_lengths(sfc, right);
                preflag = row == 2;
                (LSF_NSF[row].as_chunks::<4>().0[block.layout()], lengths)
            } else {
                let [low, high] = [0, 1].map(|half| SLEN[half][sfc] as u32);
                (SF_GROUPS[block.layout()], [low, low, high, high])
            };
            // groups that the second granule takes from the first
            let same = if gr == 1 && block.kind != 2 { scfsi[c] } else { 0 };
            let mut k = 0;
            for (group, (n, l)) in counts.into_iter().zip(lengths).enumerate() {
                if s.bad {
                    break;
                }
                let range = k..k + n as usize;
                k = range.end;
                let new = &mut sf[range.clone()];
                if same << group & 8 != 0 {
                    new.copy_from_slice(&self.granules[id - ch].sf[range.clone()]);
                } else if l > 0 {
                    // 5 at a time: 25 bits at most
                    for five in new.chunks_mut(5) {
                        let bits = m.get(l * five.len() as u32);
                        for (i, x) in five.iter_mut().rev().enumerate() {
                            *x = (bits >> (l * i as u32) & ((1 << l) - 1)) as u8;
                        }
                    }
                }
                if right {
                    // In MPEG-2, the largest value of a length says that the band has no place.
                    let (first, none) = match (lsf, l) {
                        (false, _) => (0, 7),
                        (_, 0) => (LSF_PLACES[sfc & 1], 1),
                        _ => (LSF_PLACES[sfc & 1], (1 << l) - 1),
                    };
                    for (p, &x) in places[range].iter_mut().zip(&*new) {
                        *p = if x < none { first + x } else { NO_PLACE };
                    }
                }
            }
            let s = &mut self.streams[id];
            s.skip = false;
            s.lines = 576;
            // Intensity stereo depends on where the right channel ends, so it needs all lines.
            if self.half && !h.intensity {
                s.lines = if block.kind == 2 { self.short_end } else { HALF_LINES } as u16;
                let mut left = s.lines / 2;
                for r in &mut s.regions {
                    *r = (*r).min(left);
                    left -= *r;
                }
            }
            s.pos = m.pos as u32;
            s.end = end as u32;
            s.bad |= s.pos > s.end;
            if s.bad {
                s.regions = [0; 3];
            }
            let (ms, intensity) = (h.ms, h.intensity);
            self.granules[id] =
                Granule { block, ms, intensity, down, down_window, preflag, sf_shift, sf, places };
        }
        if ch > self.format.channels && h.ms && !h.intensity {
            for i in (first..).step_by(2).take(self.per_frame) {
                // the side channel cancels out
                self.streams[i + 1].skip = self.granules[i].block == self.granules[i + 1].block;
            }
        }
        true
    }

    /// One gain per line, for the bands below line `end`.
    #[inline(always)]
    fn fill_gains(&mut self, id: usize, end: usize) {
        let g = &self.granules[id];
        let layout = &self.layouts[g.block.layout()];
        let out = &mut self.gains;
        let gain = &self.gain;
        let mut at = 0;
        // Bands are written 32 lines at a time and the next one overwrites the excess. Most are
        // narrower, so the loop's end is then easy to predict. Bands end at line 576 at the latest,
        // which leaves the 32 lines of `gains` beyond it for the excess.
        let mut fill = |stop: u16, down: usize| {
            let v = [gain[down & 511]; 32];
            let stop = stop as usize;
            loop {
                let o: &mut [f32; 32] = (&mut out[at..at + 32]).try_into().unwrap();
                *o = v;
                at += 32;
                if at >= stop.min(end) {
                    break;
                }
            }
            at = stop;
            at < end
        };
        // the last bands have no scale factor, and 0 in `sf`
        let (long, short) = layout.ends.split_at(layout.long);
        for ((&stop, &sf), &boost) in long.iter().zip(&g.sf).zip(&PRETAB[g.preflag as usize]) {
            if !fill(stop, g.down + (((sf + boost) as usize) << g.sf_shift)) {
                return;
            }
        }
        for (stops, sf) in short.as_chunks::<3>().0.iter().zip(g.sf[layout.long..].as_chunks::<3>().0) {
            for w in 0..3 {
                if !fill(stops[w], g.down_window[w] + ((sf[w] as usize) << g.sf_shift)) {
                    return;
                }
            }
        }
    }

    /// Table entries of stream `id` to lines of lane `l`; returns the end of the lines that may
    /// not be 0.
    #[cfg(not(any(feature = "sse2", target_arch = "aarch64")))]
    fn dequant(&mut self, id: usize, l: usize) -> usize {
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

    #[cfg(any(feature = "sse2", target_arch = "aarch64"))]
    fn dequant(&mut self, id: usize, l: usize) -> usize {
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
                        &*self.pair43.as_ptr().add(*s.pairs.as_ptr().add(i) as usize >> 6)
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

    /// M/S and intensity stereo on lanes `l` and `l + 1`, whose lines from `nonzero` on are 0.
    fn stereo(&mut self, id: usize, l: usize, nonzero: usize) {
        let g = &self.granules[id + 1];
        let (a, b) = self.lines.split_at_mut(l + 1);
        let (a, b) = (&mut a[l], &mut b[0]);
        if !g.intensity {
            if g.ms {
                mid_side(a, b, 0..nonzero);
            }
            return;
        }
        let bands = &self.layouts[g.block.layout()].bands;
        // In each window, the right channel has its own sound up to some band. Only the bands
        // after that one have a place.
        let mut own = [0; 3];
        for band in bands.iter().take_while(|band| band.lines.start < nonzero) {
            if b[band.lines.clone()].iter().fold(0, |any, x| any | x.to_bits() << 1) != 0 {
                own[band.windows.clone()].fill(band.lines.end);
            }
        }
        let gains = &self.place_gains[g.ms as usize];
        let centre = if self.rate < 3 { 3 } else { LSF_PLACES[0] };
        let mut before = [NO_PLACE; 3];
        let mut done = 0; // the bands between two places go through M/S together
        for band in bands {
            let Band { lines, windows, factor } = band;
            let w = windows.start;
            // The last band does as the one before. If that one is not intensity stereo, it is in
            // the centre: the ISO test files l3-test45 and 46 need both.
            let mut place = factor.map_or(before[w], |k| g.places[k]);
            before[w] = place;
            if own[windows.clone()].iter().any(|&end| lines.start < end) {
                place = NO_PLACE;
                before[w] = centre;
            }
            if let Some([left, right]) = gains.get(place as usize) {
                if g.ms {
                    mid_side(a, b, done..lines.start);
                }
                done = lines.end;
                for (x, y) in a[lines.clone()].iter_mut().zip(&mut b[lines.clone()]) {
                    (*x, *y) = (*x * left, *x * right);
                }
            }
        }
        if g.ms {
            mid_side(a, b, done..576);
        }
    }

    /// Short blocks: from one window after the other to interleaved windows.
    fn reorder(&mut self, id: usize, l: usize) {
        let layout = &self.layouts[self.granules[id].block.layout()];
        let x = &mut self.lines[l];
        let old = *x;
        for three in layout.bands[layout.long..].as_chunks::<3>().0 {
            let [a, b, c] = three.each_ref().map(|band| &old[band.lines.clone()]);
            let new = &mut x[three[0].lines.start..three[2].lines.end];
            for (((new, a), b), c) in new.as_chunks_mut::<3>().0.iter_mut().zip(a).zip(b).zip(c) {
                *new = [*a, *b, *c];
            }
        }
    }
}

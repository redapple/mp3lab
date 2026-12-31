//! From frames to samples: side info, scale factors, stereo and what drives the other stages.
//! Like those, compiled once for each SIMD level (see `lib.rs`).

use super::dequant::Pair43;
use super::dsp::{self, Block, Synth};
use super::huff::{self, Stream};
use super::simd;
use crate::tables::*;
use crate::*;

#[derive(Clone, Copy)]
struct Granule {
    block: Block,
    ms: bool,
    intensity: bool,
    gain: i32,
    sub_gain: [i32; 3],
    preflag: bool,
    sf_shift: u32,
    sf: [u8; 40],
    /// MPEG-2, right channel of intensity stereo: the scale factors that are not positions, as
    /// bits, and whether the ratios step by 2^(-1/2) instead of 2^(-1/4).
    illegal: u64,
    coarse: bool,
}
impl Granule {
    const EMPTY: Granule = Granule {
        block: Block { kind: 0, mixed: false }, ms: false, intensity: false, gain: 0, sub_gain: [0; 3],
        preflag: false, sf_shift: 0, sf: [0; 40], illegal: 0, coarse: false,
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
    pub at: usize,
    format: Format, // of the output
    channels: usize, // of the file
    half: bool,
    short_end: usize, // for half rate, end of the short bands that are needed
    rate: usize, // as in `Header`
    pub per_frame: usize, // granules: 2 for MPEG-1, 1 otherwise
    skip: u64, // output samples still to drop
    left: u64, // output samples still to give, after those
    tables: Box<huff::Tables>,
    synth: Box<Synth>,
    batch: usize, // streams per batch, a multiple of dsp::LANES
    pub(super) streams: Box<[Stream; BATCH]>, // a slice of `batch` is 5% slower
    granules: [Granule; BATCH],
    pub(super) gains: Box<[f32; 576 + 32]>,
    /// By lane, or by lane and file channel when mixing to mono.
    pub(super) lines: Box<[[f32; 576 + 32]; 2 * dsp::LANES]>,
    /// Main data without headers: up to 511 bytes of reservoir, then the batch.
    main: Vec<u8>,
    main_len: usize,
    long_pairs: [u16; 23], // where long bands start
    pub(super) pow43: Vec<f32>,
    #[allow(dead_code)] // empty and unused with AVX2
    pub(super) pair43: Pair43,
    gain: Vec<f32>, // 2^((i - 400) / 4)
}

impl<'a> Decoder<'a> {
    hot! {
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
            long_pairs: std::array::from_fn(|n| BAND_LONG[h.rate][..n].iter().map(|&x| x as u16).sum::<u16>() / 2),
            pow43: (0..8207).map(|i| (i as f64).powf(4.0 / 3.0) as f32).collect(),
            pair43: Pair43::new(),
            gain: (0..512).map(|i| 2f64.powf((i - 400) as f64 / 4.0) as f32).collect(),
        })
    }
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
    #[inline(always)]
    fn granule(&self) -> usize {
        if self.half { 288 } else { 576 }
    }

    hot! {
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
    }

    hot! {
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
    }

    hot! {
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
                nonzero = nonzero.max(self.stereo(id, l, nonzero));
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
    }

    hot! {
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
                end = end.max(self.stereo(id, at, end));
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
    }

    hot! {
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
            let mut gain = b.get(8) as i32 + 190;
            if h.ms && !h.intensity {
                gain -= 2; // the 1/sqrt(2) of M/S stereo
            }
            let sfc = b.get(if lsf { 9 } else { 4 }) as usize;
            let mut block = Block::default();
            let mut select = [0; 3];
            let mut sub_gain = [0; 3];
            let (r0, r1);
            if b.get(1) == 1 {
                block.kind = b.get(2) as u8;
                block.mixed = b.get(1) == 1;
                select[0] = b.get(5);
                select[1] = b.get(5);
                sub_gain = [0; 3].map(|_: i32| b.get(3) as i32);
                // the first region, in pairs of lines
                let short = block.kind == 2;
                r0 = match self.rate {
                    8 if short => 36,
                    8 => 54,
                    3.. if !short => 27,
                    _ => 18,
                };
                r1 = 288;
            } else {
                select = select.map(|_| b.get(5));
                let a = b.get(4) as usize + 1;
                let n = a + b.get(3) as usize + 1;
                (r0, r1) = (self.long_pairs[a] as usize, self.long_pairs[n.min(22)] as usize);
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
            let (mut illegal, mut coarse) = (0, false);
            if lsf {
                // the right channel of intensity stereo codes its lengths in another way
                let right = h.intensity && c == 1;
                coarse = sfc & 1 == 1;
                let (row, slen) = lsf_lengths(sfc, right);
                preflag = row == 2;
                if !s.bad {
                    let kind = if block.kind != 2 { 0 } else if block.mixed { 2 } else { 1 };
                    let counts = &LSF_NSF[row][4 * kind..4 * kind + 4];
                    let mut k = 0;
                    for (&n, l) in counts.iter().zip(slen) {
                        for x in &mut sf[k..k + n as usize] {
                            *x = m.get(l) as u8;
                            if right && l > 0 && *x as u32 == (1 << l) - 1 {
                                illegal |= 1 << k;
                            }
                            k += 1;
                        }
                    }
                }
            } else if !s.bad {
                let (l1, l2) = (SLEN[0][sfc] as u32, SLEN[1][sfc] as u32);
                if block.kind == 2 {
                    let n = if block.mixed { 17 } else { 18 };
                    sf[..n].fill_with(|| m.get(l1) as u8);
                    sf[n..n + 18].fill_with(|| m.get(l2) as u8);
                } else {
                    for (k, r) in [0..6, 6..11, 11..16, 16..21].into_iter().enumerate() {
                        if gr == 1 && scfsi[c] >> (3 - k) & 1 == 1 {
                            sf[r.clone()].copy_from_slice(&self.granules[id - ch].sf[r]);
                        } else {
                            let l = if k < 2 { l1 } else { l2 };
                            sf[r].fill_with(|| m.get(l) as u8);
                        }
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
                Granule { block, ms, intensity, gain, sub_gain, preflag, sf_shift, sf, illegal, coarse };
        }
        if ch > self.format.channels && h.ms && !h.intensity {
            for i in (first..).step_by(2).take(self.per_frame) {
                // the side channel cancels out
                self.streams[i + 1].skip = self.granules[i].block == self.granules[i + 1].block;
            }
        }
        true
    }
    }

    /// One gain per line, for the bands below line `end`.
    #[inline(always)]
    pub(super) fn fill_gains(&mut self, id: usize, end: usize) {
        let mixed_long = self.mixed_long();
        let g = &self.granules[id];
        let out = &mut self.gains;
        let mut at = 0;
        // Bands are written 32 lines at a time and the next one overwrites the excess. Most are
        // narrower, so the loop's end is then easy to predict. Bands end at line 576 at the latest,
        // which leaves the 32 lines of `gains` beyond it for the excess.
        let mut band = |n: u8, exp: i32| {
            let v = [self.gain[exp as usize & 511]; 32];
            let stop = at + n as usize;
            let mut i = at;
            loop {
                let o: &mut [f32; 32] = (&mut out[i..i + 32]).try_into().unwrap();
                *o = v;
                i += 32;
                if i >= stop.min(end) {
                    break;
                }
            }
            at = stop;
            at < end
        };
        let long = if g.block.kind != 2 { 22 } else if g.block.mixed { mixed_long } else { 0 };
        let pretab = &PRETAB[g.preflag as usize];
        for i in 0..long {
            let e = g.gain - ((g.sf[i] as i32 + pretab[i] as i32) << g.sf_shift);
            if !band(BAND_LONG[self.rate][i], e) {
                return;
            }
        }
        if g.block.kind == 2 {
            let mut k = long;
            for i in if g.block.mixed { 3 } else { 0 }..13 {
                for sg in g.sub_gain {
                    if !band(BAND_SHORT[self.rate][i], g.gain - 8 * sg - ((g.sf[k] as i32) << g.sf_shift)) {
                        return;
                    }
                    k += 1;
                }
            }
        }
    }

    /// Long bands at the start of a mixed block.
    #[inline(always)]
    fn mixed_long(&self) -> usize {
        if self.rate < 3 { 8 } else { 6 }
    }

    hot! {
    /// M/S and intensity stereo on lanes `l` and `l + 1`. Returns the new end of nonzero lines.
    fn stereo(&mut self, id: usize, l: usize, nonzero: usize) -> usize {
        let g = self.granules[id + 1];
        let (lsf, mixed_long) = (self.rate >= 3, self.mixed_long());
        let (a, b) = self.lines.split_at_mut(l + 1);
        let (a, b) = (&mut a[l], &mut b[0]);
        if !g.intensity {
            if g.ms {
                // the lines after `nonzero` are 0 in both
                const N: usize = simd::LANES;
                let (a, b) = (a.as_chunks_mut::<N>().0, b.as_chunks_mut::<N>().0);
                for (x, y) in a.iter_mut().zip(b).take(nonzero.div_ceil(N)) {
                    // SAFETY: both have `LANES` floats
                    unsafe {
                        let (m, s) = (simd::load(x.as_ptr()), simd::load(y.as_ptr()));
                        simd::store(x.as_mut_ptr(), simd::add(m, s));
                        simd::store(y.as_mut_ptr(), simd::sub(m, s));
                    }
                }
            }
            return nonzero;
        }
        // from the top band down, intensity until the right channel has something
        let mut end = 576;
        let mut one = |n: usize, found: &mut bool, k: usize| {
            let (a, b) = (&mut a[end - n..end], &mut b[end - n..end]);
            end -= n;
            *found = *found || b.iter().any(|&x| x != 0.0);
            let sf = g.sf[k];
            let position = if lsf { sf < 32 && g.illegal >> k & 1 == 0 } else { sf < 7 };
            if !*found && position {
                let (l, r) = if lsf { lsf_ratios(sf, g.coarse) } else { ratios(sf) };
                for (x, y) in a.iter_mut().zip(b) {
                    (*x, *y) = (*x * l, *x * r);
                }
            } else if g.ms {
                for (x, y) in a.iter_mut().zip(b) {
                    let h = std::f32::consts::FRAC_1_SQRT_2;
                    (*x, *y) = ((*x + *y) * h, (*x - *y) * h);
                }
            }
        };
        let mut found = [false; 3];
        let (long, short) = match (g.block.kind, g.block.mixed) {
            (2, false) => (0, 0),
            (2, true) => (mixed_long, 3),
            _ => (22, 13),
        };
        // the last band has no scale factor and uses the one before
        for i in (short..13).rev() {
            for w in (0..3).rev() {
                let k = long + (i.min(11) - short) * 3 + w;
                one(BAND_SHORT[self.rate][i] as usize, &mut found[w], k);
            }
        }
        let mut found = found.contains(&true);
        for i in (0..long).rev() {
            one(BAND_LONG[self.rate][i] as usize, &mut found, i.min(20));
        }
        nonzero
    }
    }

    hot! {
    /// Short blocks: from one window after the other to interleaved windows.
    fn reorder(&mut self, id: usize, l: usize) {
        let mixed = self.granules[id].block.mixed;
        let x = &mut self.lines[l];
        // the long bands of a mixed block cover 36 lines, 72 at 8 kHz
        let (mut at, first) = match mixed {
            true if self.rate == 8 => (72, 3),
            true => (36, 3),
            false => (0, 0),
        };
        let old = *x;
        for &n in &BAND_SHORT[self.rate][first..] {
            let n = n as usize;
            let (a, bc) = old[at..at + 3 * n].split_at(n);
            let (b, c) = bc.split_at(n);
            for (((o, a), b), c) in x[at..at + 3 * n].as_chunks_mut::<3>().0.iter_mut().zip(a).zip(b).zip(c) {
                *o = [*a, *b, *c];
            }
            at += 3 * n;
        }
    }
    }
}

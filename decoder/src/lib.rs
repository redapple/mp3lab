//! MPEG-1, 2 and 2.5 Layer III decoder built for throughput: it decodes several frames per batch,
//! interleaving their Huffman codes and running the transforms across them.
//!
//! 64-bit ARM, or x86-64. On x86-64 the decoder is compiled twice, for AVX2 and for the SSE2 that
//! every such CPU has, and `Decoder::with_options` picks one: no compiler flags are needed.
//! Damaged granules come out silent.

#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
compile_error!("only for aarch64 and x86-64");

/// The decoder for AVX2 and what comes with it. Everything here that runs per batch is in
/// `hot!`, or `inline(always)` into something that is. A function that is neither would be
/// compiled for SSE2, and calls to it would be slow.
#[cfg(target_arch = "x86_64")]
#[path = "."]
mod avx2 {
    macro_rules! hot {
        ($($function:tt)*) => {
            #[target_feature(enable = "avx2,fma,bmi1,bmi2,lzcnt,movbe,popcnt")]
            $($function)*
        };
    }
    /// Whether this CPU has what `hot!` enables. The answer is cached by the standard library.
    pub fn available() -> bool {
        is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("fma")
            && is_x86_feature_detected!("bmi1")
            && is_x86_feature_detected!("bmi2")
            && is_x86_feature_detected!("lzcnt")
            && is_x86_feature_detected!("movbe")
            && is_x86_feature_detected!("popcnt")
    }
    pub mod decoder;
    #[path = "dequant_avx2.rs"]
    mod dequant;
    mod dsp;
    mod huff;
    #[path = "simd_avx2.rs"]
    mod simd;
}

/// The decoder for what every CPU of the architecture has: SSE2 or NEON.
#[path = "."]
mod base {
    macro_rules! hot {
        ($($function:tt)*) => { $($function)* };
    }
    #[cfg(test)]
    pub fn available() -> bool { true }
    pub mod decoder;
    mod dequant;
    mod dsp;
    mod huff;
    #[cfg_attr(target_arch = "aarch64", path = "simd_neon.rs")]
    #[cfg_attr(target_arch = "x86_64", path = "simd_sse2.rs")]
    mod simd;
}
mod tables;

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
    /// Do not use AVX2 where the CPU has it, for tests and comparisons. The samples differ by
    /// rounding only.
    pub no_avx2: bool,
}
impl Default for Options {
    fn default() -> Self {
        Options { frames: 8, mono: false, min_rate: None, gapless: true, no_avx2: false }
    }
}

/// Most streams (one channel of one granule) per batch.
const BATCH: usize = 64;
/// Samples per channel that the largest batch can hold, stereo or mono.
pub const MAX_SAMPLES: usize = BATCH * 576;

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
    let (mut at, per_frame) = d.start();
    let mut left = (d.format().sample_rate as u64 * seconds as u64).div_ceil(576 * per_frame as u64);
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

/// MPEG-2 `scalefac_compress` to the row of `LSF_NSF` and the length of each group. `right` is for
/// the right channel of intensity stereo.
fn lsf_lengths(sfc: usize, right: bool) -> (usize, [u32; 4]) {
    let v = if right { sfc >> 1 } else { sfc } as u32;
    if right {
        match v {
            0..180 => (3, [v / 36, v / 6 % 6, v % 6, 0]),
            180..244 => (4, [(v - 180) >> 4, (v - 180) >> 2 & 3, (v - 180) & 3, 0]),
            _ => (5, [(v - 244) / 3, (v - 244) % 3, 0, 0]),
        }
    } else {
        match v {
            0..400 => (0, [(v >> 4) / 5, (v >> 4) % 5, v >> 2 & 3, v & 3]),
            400..500 => (1, [((v - 400) >> 2) / 5, ((v - 400) >> 2) % 5, (v - 400) & 3, 0]),
            _ => (2, [(v - 500) / 3, (v - 500) % 3, 0, 0]),
        }
    }
}

/// Left and right shares of an MPEG-1 intensity position, 0 to 6.
fn ratios(sf: u8) -> (f32, f32) {
    let t = (sf as f64 * std::f64::consts::PI / 12.0).tan();
    if sf == 6 { (1.0, 0.0) } else { ((t / (1.0 + t)) as f32, (1.0 / (1.0 + t)) as f32) }
}

/// The same for MPEG-2: odd positions lower the left channel, even ones the right.
fn lsf_ratios(sf: u8, coarse: bool) -> (f32, f32) {
    let x = 2f64.powf(-((sf as u32).div_ceil(2) as f64) / if coarse { 2.0 } else { 4.0 }) as f32;
    if sf & 1 == 1 { (x, 1.0) } else { (1.0, x) }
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

enum Level<'a> {
    #[cfg(target_arch = "x86_64")]
    Avx2(avx2::decoder::Decoder<'a>),
    Base(base::decoder::Decoder<'a>),
}

pub struct Decoder<'a>(Level<'a>);

/// Same expression for either decoder.
macro_rules! either {
    ($self:expr, $d:ident => $e:expr) => {
        match $self {
            #[cfg(target_arch = "x86_64")]
            Level::Avx2($d) => $e,
            Level::Base($d) => $e,
        }
    };
}

impl<'a> Decoder<'a> {
    /// Decodes with the default options. None if there is no Layer III frame.
    pub fn new(data: &'a [u8]) -> Option<Self> {
        Self::with_options(data, Options::default())
    }

    pub fn with_options(data: &'a [u8], o: Options) -> Option<Self> {
        #[cfg(target_arch = "x86_64")]
        if !o.no_avx2 && avx2::available() {
            // SAFETY: the CPU has the features. This is the only place that makes a `Level::Avx2`.
            return unsafe { avx2::decoder::Decoder::with_options(data, o) }.map(|d| Decoder(Level::Avx2(d)));
        }
        base::decoder::Decoder::with_options(data, o).map(|d| Decoder(Level::Base(d)))
    }

    /// The instructions in use: "AVX2", "SSE2" or "NEON".
    pub fn simd(&self) -> &'static str {
        match self.0 {
            #[cfg(target_arch = "x86_64")]
            Level::Avx2(_) => "AVX2",
            Level::Base(_) => if cfg!(target_arch = "aarch64") { "NEON" } else { "SSE2" },
        }
    }

    /// Of the samples that `next` gives.
    pub fn format(&self) -> Format {
        either!(&self.0, d => d.format())
    }

    /// Samples per channel in a full batch, at most `MAX_SAMPLES`.
    pub fn batch_samples(&self) -> usize {
        either!(&self.0, d => d.batch_samples())
    }

    /// Decodes the next batch and returns the number of samples per channel, 0 at the end of
    /// the data. `out` holds one slice of at least `batch_samples()` per channel.
    pub fn next(&mut self, out: &mut [&mut [f32]]) -> usize {
        match &mut self.0 {
            // SAFETY: a `Level::Avx2` exists only if the CPU has the features.
            #[cfg(target_arch = "x86_64")]
            Level::Avx2(d) => unsafe { d.next(out) },
            Level::Base(d) => d.next(out),
        }
    }

    /// Where the first frame is, and granules per frame.
    fn start(&self) -> (usize, usize) {
        either!(&self.0, d => (d.at, d.per_frame))
    }
}

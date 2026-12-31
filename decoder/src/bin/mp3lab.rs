//! mp3lab bench file.mp3 [reps] [frames]    best time to decode a file held in memory, one thread
//! mp3lab dump  file.mp3 out.f32 [frames]   interleaved 32-bit float samples
//! mp3lab cut   file.mp3 out.mp3 seconds    only the start of the file, without re-encoding
//! mp3lab compare file.mp3 ref.f32 [frames] largest difference with samples in the format of dump
//!
//! `frames` is the number of frames per batch, 8 by default. `--mono` mixes stereo to mono and
//! `--half` gives half the sample rate, both for less work. `--min-rate=16000` halves the rate only
//! of files where the result is at least that. `--no-gapless` keeps the encoder delay and padding.
//! `--no-avx2` decodes as on a CPU without it.

use mp3lab::{Decoder, MAX_SAMPLES, Options};
use std::io::Write;
use std::time::Instant;

fn main() {
    let (flags, a): (Vec<String>, Vec<String>) = std::env::args().partition(|a| a.starts_with("--"));
    let mut min_rate = None;
    let mut mono = false;
    let mut gapless = true;
    let mut no_avx2 = false;
    for f in &flags {
        match f.as_str() {
            "--mono" => mono = true,
            "--no-gapless" => gapless = false,
            "--no-avx2" => no_avx2 = true,
            "--half" => min_rate = min_rate.or(Some(0)),
            _ => match f.strip_prefix("--min-rate=").and_then(|v| v.parse().ok()) {
                Some(v) => min_rate = Some(v),
                None => {
                    eprintln!("unknown option {f}");
                    std::process::exit(2);
                }
            },
        }
    }
    if a.len() < 3 {
        eprintln!("usage: mp3lab bench file.mp3 [reps] [frames] | mp3lab dump file.mp3 out.f32 [frames] | mp3lab cut file.mp3 out.mp3 seconds | mp3lab compare file.mp3 ref.f32 [frames]; options: --mono --half --min-rate=HZ --no-gapless --no-avx2");
        std::process::exit(2);
    }
    if a[1] == "cut" {
        let data = std::fs::read(&a[2]).expect("cannot read the file");
        let seconds = a.get(4).and_then(|s| s.parse().ok()).expect("seconds: a number");
        let start = mp3lab::first_seconds(&data, seconds).expect("no Layer III frame");
        std::fs::write(&a[3], start).expect("cannot write the file");
        return;
    }
    let frames = a.get(4).map_or(8, |f| f.parse().expect("frames: a number"));
    let options = Options { frames, mono, min_rate, gapless, no_avx2 };
    let data = std::fs::read(&a[2]).expect("cannot read the file");
    let mut bufs = [vec![0f32; MAX_SAMPLES], vec![0f32; MAX_SAMPLES]];
    let Some(d) = Decoder::with_options(&data, options) else {
        eprintln!("no Layer III frame in {}", a[2]);
        std::process::exit(1);
    };
    let (f, simd) = (d.format(), d.simd());
    let mut run = |mut d: Decoder, sink: &mut dyn FnMut(&[Vec<f32>; 2], usize)| {
        let mut total = 0;
        loop {
            let mut out: Vec<&mut [f32]> = bufs.iter_mut().take(f.channels).map(|b| &mut b[..]).collect();
            let n = d.next(&mut out);
            if n == 0 {
                return total;
            }
            sink(&bufs, n);
            total += n;
        }
    };
    if a[1] == "dump" {
        let mut o = std::io::BufWriter::new(std::fs::File::create(&a[3]).unwrap());
        run(d, &mut |b, n| {
            for i in 0..n {
                for b in &b[..f.channels] {
                    o.write_all(&b[i].to_le_bytes()).unwrap();
                }
            }
        });
    } else if a[1] == "compare" {
        let reference = std::fs::read(&a[3]).expect("cannot read the reference");
        let mut want = reference.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]));
        let expected = want.len();
        let (mut worst, mut peak, mut missing) = (0f32, 0f32, 0);
        let n = run(d, &mut |b, n| {
            for i in 0..n {
                for b in &b[..f.channels] {
                    match want.next() {
                        Some(w) => {
                            worst = worst.max((b[i] - w).abs());
                            peak = peak.max(w.abs());
                        }
                        None => missing += 1,
                    }
                }
            }
        });
        println!("difference={worst:.1e} peak={peak:.3} samples={} expected={expected}", n * f.channels);
        std::process::exit((missing > 0 || want.next().is_some()) as i32);
    } else {
        let mut best = f64::MAX;
        let mut init = f64::MAX;
        let mut n = 0;
        for _ in 0..a.get(3).map_or(15, |r| r.parse().unwrap()) {
            let t = Instant::now();
            let d = Decoder::with_options(&data, options).unwrap();
            init = init.min(t.elapsed().as_secs_f64());
            let t = Instant::now();
            n = run(d, &mut |b, _| {
                std::hint::black_box(b);
            });
            best = best.min(t.elapsed().as_secs_f64());
        }
        let secs = n as f64 / f.sample_rate as f64;
        println!("{:.2} ms  {:.0} x  seconds={secs:.1}  {simd}  (setup {:.2} ms, not counted)", best * 1e3, secs / best, init * 1e3);
    }
}

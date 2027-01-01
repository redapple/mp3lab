//! fwdbench samples.f32 [subbands] [lines.f32]: times the forward transforms, long blocks only.
//! The input is raw interleaved stereo float at 44.1 kHz.
use mp3lab_enc::{analysis::Analysis, dsp::{Block, LANES}};
use std::{array::from_fn, time::Instant};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let data = std::fs::read(&args[1]).unwrap();
    let sb = args.get(2).map_or(32, |s| s.parse().unwrap());
    let s: Vec<f32> = data.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
    let g = LANES / 2;
    let groups = s.len() / 2 / 576 / g;
    let pcm: [Vec<f32>; 2] = from_fn(|c| s.iter().skip(c).step_by(2).copied().collect());
    let mut xr = vec![0f32; if args.len() > 3 { groups * LANES * 576 } else { LANES * 576 }];
    let step = if args.len() > 3 { LANES * 576 } else { 0 };
    let mut best = f64::MAX;
    for _ in 0..15 {
        let mut a = Analysis::new();
        let t = Instant::now();
        for i in 0..groups {
            let o = unsafe { xr.as_mut_ptr().add(i * step) };
            unsafe {
                a.run::<2>(from_fn(|l| pcm[l % 2].as_ptr().add(576 * (i * g + l / 2))), [Block::default(); LANES], sb,
                    from_fn(|l| o.add(576 * l)));
            }
        }
        best = best.min(t.elapsed().as_secs_f64());
    }
    std::hint::black_box(&xr);
    let sec = (groups * g * 576) as f64 / 44100.0;
    println!("{:.2} ms, {:.0} x, {:.0} ns per granule and channel", best * 1e3, sec / best, best * 1e9 / (groups * LANES) as f64);
    if let Some(p) = args.get(3) {
        std::fs::write(p, xr.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
    }
}

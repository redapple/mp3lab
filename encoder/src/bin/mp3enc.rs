//! mp3enc in.wav out.mp3 [gain] [subbands] [--times] [--lr | --ms] [--thirds]: 16-bit stereo WAV only. A larger gain is a
//! coarser step: smaller file, more noise. TUNE=follow,shape,tilt,smooth,floor,attack,jump,short,before,rise,bass
//! in the environment changes the noise shaping.
use mp3lab_enc::{encode::Encoder, shape::Tuning};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let times = args.iter().any(|a| a == "--times");
    let num = |i: usize, d: usize| args.get(i).and_then(|a| a.parse().ok()).unwrap_or(d);
    let data = std::fs::read(&args[1]).expect("cannot read the input");
    assert!(data.len() > 44 && &data[..4] == b"RIFF" && &data[8..12] == b"WAVE", "not a WAV file");
    let (mut at, mut hz) = (12, 0);
    let pcm = loop {
        let size = u32::from_le_bytes(data[at + 4..at + 8].try_into().unwrap()) as usize;
        let body = &data[at + 8..(at + 8).saturating_add(size).min(data.len())];
        if &data[at..at + 4] == b"fmt " {
            assert!(body[2] == 2 && body[14] == 16, "only 16-bit stereo");
            hz = u32::from_le_bytes(body[4..8].try_into().unwrap()) as usize;
        } else if &data[at..at + 4] == b"data" {
            break body;
        }
        at += 8 + size + size % 2;
    };
    // SAFETY: any bytes are valid i16; what is not aligned is checked below.
    let (head, pcm, _) = unsafe { pcm.align_to::<i16>() };
    assert!(head.is_empty());
    let pcm = &pcm[..pcm.len() & !1];
    let mut u = Tuning::DEFAULT;
    if let Ok(v) = std::env::var("TUNE") {
        let v: Vec<f32> = v.split(',').map(|v| v.parse().unwrap()).collect();
        u = Tuning { follow: v[0], shape: v[1], tilt: v[2], smooth: v[3], floor: v[4], attack: v[5], jump: v[6], short: v[7], before: v[8], rise: v[9], bass: v[10] };
    }
    let mut e = Encoder::new(hz, args.get(3).and_then(|a| a.parse().ok()).unwrap_or(170.0), num(4, 32).clamp(1, 32), u).expect("44.1, 48 or 32 kHz only");
    e.search_regions = !args.iter().any(|a| a == "--thirds"); // faster, 1 to 2% larger, same sound
    e.stereo = args.iter().find_map(|a| match &a[..] { "--ms" => Some(true), "--lr" => Some(false), _ => None });
    let t = std::time::Instant::now();
    let out = if times { e.encode::<true>(pcm) } else { e.encode::<false>(pcm) };
    let t = t.elapsed().as_secs_f64();
    let sec = pcm.len() as f64 / 2.0 / hz as f64;
    eprintln!("{:.0} kbit/s, {:.2} ms, {:.0} x, {:.1}% padding, {:.0}% M/S, {:.1}% short, {} frames requantised",
        out.len() as f64 * 8e-3 / sec, t * 1e3, sec / t, 100.0 * e.padding as f64 / out.len() as f64,
        100.0 * e.in_ms as f64 / (sec * hz as f64 / 1152.0), 50.0 * e.in_short as f64 / (sec * hz as f64 / 1152.0), e.coarser);
    if times { eprintln!("{:.4?}", e.times); }
    std::fs::write(&args[2], out).expect("cannot write the output");
}

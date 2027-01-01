//! quality ref.f32 test.f32... : aligned 48 kHz stereo, interleaved f32.
//! Per test, one line: 2f, lowest 2f of any 1 s window, Total NMR (dB), ViSQOL.
use sori_metrics::{twof, visqol_score};

fn read(path: &str) -> Vec<f32> {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    bytes.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect()
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let reference = read(&args[0]);
    for path in &args[1..] {
        let test = read(path);
        let n = reference.len().min(test.len());
        let (r, t) = (&reference[..n], &test[..n]);
        let d = twof::detail(r, t, 48_000, 2).unwrap();
        let windows = d.windows(1.0, 0.5);
        let worst = windows.iter().filter_map(|w| w.score.as_ref()).map(|s| s.mushra).fold(d.score.mushra, f64::min);
        let v = visqol_score(r, t, 48_000, 2).unwrap();
        println!("{:.3} {:.3} {:.3} {:.4}", d.score.mushra, worst, d.score.total_nmr, v.moslqo);
    }
}

//! race name file.mp3 reps : best time of one Rust decoder on a file held in memory.
//! `race name file.mp3 1 dump` writes the samples to the standard output instead.
use std::{hint::black_box, io::Write, time::Instant};
type Sink<'a> = &'a mut dyn FnMut(&[f32]);
fn rusty(d: &[u8], s: Sink) {
    let mut m = rusty_mp3::Mp3Decoder::new();
    m.push(d);
    m.flush();
    loop {
        match m.next_frame() {
            Ok(f) => s(&f.samples),
            Err(rusty_mp3::Error::Again | rusty_mp3::Error::Eof) => break,
            Err(_) => {}
        }
    }
}
fn nano(mut d: &[u8], s: Sink) {
    let mut m = nanomp3::Decoder::new();
    let mut pcm = [0f32; nanomp3::MAX_SAMPLES_PER_FRAME];
    while !d.is_empty() {
        let (n, r) = m.decode(d, &mut pcm);
        if n == 0 { break; }
        d = &d[n..];
        if let Ok(i) = r { s(&pcm[..i.samples_produced * i.channels.num() as usize]); }
    }
}
fn symph(d: &'static [u8], s: Sink) {
    use symphonia::core::{codecs::audio::AudioDecoderOptions, formats::{TrackType, probe::Hint}, io::MediaSourceStream};
    let mss = MediaSourceStream::new(Box::new(std::io::Cursor::new(d)), Default::default());
    let mut f = symphonia::default::get_probe().probe(&Hint::new(), mss, Default::default(), Default::default()).unwrap();
    let t = f.default_track(TrackType::Audio).unwrap();
    let mut m = symphonia::default::get_codecs()
        .make_audio_decoder(t.codec_params.as_ref().unwrap().audio().unwrap(), &AudioDecoderOptions::default()).unwrap();
    let mut out: Vec<f32> = vec![];
    while let Ok(Some(p)) = f.next_packet() {
        if let Ok(b) = m.decode(&p) {
            out.resize(b.samples_interleaved(), 0.0);
            b.copy_to_slice_interleaved(&mut out);
            s(&out);
        }
    }
}
#[cfg(feature = "ours")]
fn ours(d: &[u8], o: mp3lab::Options, s: Sink) {
    let mut m = mp3lab::Decoder::with_options(d, o).unwrap();
    let ch = m.format().channels;
    let mut a = vec![vec![0f32; mp3lab::MAX_SAMPLES]; ch];
    let mut o = vec![0f32; ch * mp3lab::MAX_SAMPLES];
    loop {
        let n = { let mut v: Vec<&mut [f32]> = a.iter_mut().map(|x| &mut x[..]).collect(); m.next(&mut v) };
        if n == 0 { break; }
        if ch == 1 { s(&a[0][..n]); } else {
            let (l, r) = (&a[0][..n], &a[1][..n]);
            for ((o, l), r) in o.as_chunks_mut::<2>().0.iter_mut().zip(l).zip(r) { *o = [*l, *r]; }
            s(&o[..2 * n]);
        }
    }
}
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let d: &'static [u8] = std::fs::read(&a[2]).unwrap().leak();
    let run = |s: Sink| match &a[1][..] {
        "rusty_mp3" => rusty(d, s), "nanomp3" => nano(d, s), "symphonia" => symph(d, s),
        #[cfg(feature = "ours")] "mp3lab" => ours(d, Default::default(), s),
        #[cfg(feature = "ours")] "mp3lab-2" => ours(d, mp3lab::Options { frames: 2, ..Default::default() }, s),
        #[cfg(feature = "ours")] "mp3lab-mono-half" =>
            ours(d, mp3lab::Options { mono: true, min_rate: Some(0), ..Default::default() }, s),
        n => panic!("unknown decoder {n}"),
    };
    if a.len() > 4 {
        let mut o = std::io::BufWriter::new(std::io::stdout().lock());
        run(&mut |p| for x in p { o.write_all(&x.to_le_bytes()).unwrap(); });
        return;
    }
    let (mut b, mut n) = (f64::MAX, 0);
    for _ in 0..a[3].parse().unwrap() {
        n = 0;
        let t = Instant::now();
        run(&mut |p| { n += p.len(); black_box(p); });
        b = b.min(t.elapsed().as_secs_f64());
    }
    println!("{:.2} ms samples {n}", b * 1e3);
}

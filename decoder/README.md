# mp3lab decoder

An MPEG-1, 2 and 2.5 Layer III (MP3) decoder in Rust, built for throughput on one core. No dependencies.

- Huffman codes of 4 granule/channel streams are decoded in one loop, 8 frames at a time by default.
- In the transforms each SIMD lane is one granule of one channel, so data is transposed once on
  the way in and once on the way out.

Runs on x86-64 and on 64-bit ARM, where it uses NEON. On x86-64 one binary holds the decoder twice,
for AVX2 (with FMA and BMI2) and for SSE2, and picks one when a file is opened. No compiler flags are needed:

    cargo build --release
    target/release/mp3lab bench file.mp3
    target/release/mp3lab dump file.mp3 out.f32    # interleaved 32-bit float

Without AVX2, the transforms run 4 lanes at a time and dequantisation 4 lines at a time, instead of 8. On an i7-1370P
that keeps 60 to 85% of the speed, and the output is within 1.1e-6. `no_avx2`, or `--no-avx2` on the command line,
forces it.

`Decoder::with_options` sets:

- `frames`, the number of MPEG-1 frames per batch (twice as many for MPEG-2 and 2.5): 2 stereo frames for low latency (5 to 6% slower than
  the default of 8), up to 16 for bulk decoding (1 to 2% faster). The samples are the same.
- `mono`, to mix stereo to (left + right) / 2. The side channel of M/S frames is not decoded.
- `min_rate`, to decode only the lower half of the spectrum where the result is still at least
  that rate. With 16000, a 44.1 kHz file gives 22.05 kHz and a 22.05 kHz file is left as it is.
  Up to 0.47 times the new rate it is within -100 dB of the full decode; what little is above is
  partly aliased. For models that take 16 kHz audio, resample from there.

- `gapless`, on by default: removes what the encoder delay, the decoder delay and the padding add
  at both ends, as told by the LAME tag, like FFmpeg and mpg123. `--no-gapless` on the command line.

`mono` and a halved rate together take a little less than half the time of a full decode. On the
command line, `--min-rate=16000`, or `--half` to halve every file.

`scripts/race.py file.mp3...`, from the repository's root, builds FFmpeg, minimp3, dr_mp3,
mpg123, rusty_mp3, nanomp3 and Symphonia, and compares their speed with this decoder's.

`scripts/check.py file...` compares the samples with those of FFmpeg's `mp3float`, on files it
encodes from the given audio at all nine sample rates.

Not supported: free format, format changes inside a file. Damaged granules are silent, without concealment.

`src/tables.rs` is made by `scripts/gen_tables.py` from FFmpeg's copies of the standard's tables.

# mp3lab

Experiments on faster MP3 decoding: a patch for FFmpeg, and a decoder written in Rust.

## Rust decoder

[`decoder/`](decoder/README.md) decodes MPEG-1, 2 and 2.5 Layer III, several frames at a time.
It needs x86-64: AVX2 by default, or SSE2 as a separate build. There is no ARM version yet.

One performance core of an i7-1370P, AVX2 build, 100 music tracks, times realtime:

| Decoder | 128k | V0 | 320k |
|---------|-----:|---:|-----:|
| `mp3lab` | 6729x | 5740x | 5542x |
| FFmpeg with the patch below | 3300x | 2661x | 2445x |
| FFmpeg | 2430x | 1888x | 1775x |
| mpg123 | 2049x | 1420x | 1295x |

`scripts/race.py file.mp3...` compares it with more decoders on your machine, and
`scripts/check.py file...` compares its output with FFmpeg's. Plans and findings are in `plans/`.

## Rust encoder (prototype)

[`encoder/`](encoder/README.md) is a minimal MP3 encoder on the decoder's vector code: about 3,000
times realtime on one core of a cloud Xeon, AVX2 only. What is missing is in [`plans/encoder.md`](plans/encoder.md).
`scripts/quality.py original.wav encoded.mp3...` scores files with perceptual metrics (2f, Zimtohrli, ViSQOL).

## Huffman decoding patch

`patches/mp3-huffman-fast.patch` applies to the FFmpeg commit in `FFMPEG_COMMIT`.
It resolves each pair of values, signs included, in one table lookup, and reads
several pairs from one 64-bit load.

One core of a 2.1 GHz Xeon, gcc 13, `mp3float`, times realtime:

| File | Stock | Patched |
|------|------:|--------:|
| 128k | 1558x | 2057x |
| V2   | 1397x | 1930x |
| 320k | 1193x | 1653x |

Checked, against stock output:

- x86-64: 47 valid and 1,100 damaged files, `mp3` and `mp3float`, identical
- arm64 under QEMU: 47 valid and 220 damaged files, identical
- ASan and UBSan: nothing reported on 220 damaged files

Not done: FATE, speed on real arm64 hardware.

`patches/experimental-avx2-window.patch` is an AVX2 synthesis window, worth only
a few percent. It is a prototype, not meant for upstream as is.

## Use

    scripts/compare.sh file.mp3...     # build both on this machine, compare output and speed

## Android app

The `android` workflow publishes an APK as a pre-release. Choose one or more MP3 files; on each
core cluster it times FFmpeg (stock, and patched with 11-bit and 10-bit tables) and the Rust
decoder of `decoder/`, whose samples it also compares with stock FFmpeg's. Only the first 3 minutes of a file count.

The patches modify FFmpeg and are under FFmpeg's LGPL 2.1 or later.

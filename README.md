# mp3lab

Experiments on faster MP3 decoding in FFmpeg.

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

The `android` workflow publishes an APK as a pre-release. Choose an MP3 file; it
times stock, 11-bit and 10-bit table builds on each core cluster.

The patches modify FFmpeg and are under FFmpeg's LGPL 2.1 or later.

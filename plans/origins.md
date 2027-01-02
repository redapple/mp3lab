# Where the code comes from

A reading of the decoder next to FFmpeg's (LGPL 2.1 or later), at the commit in `FFMPEG_COMMIT`:
`mpegaudiodec_template.c`, `mpegaudiodsp_template.c` and `dct32_template.c`. It says what looks alike, not what
the law makes of it. No passage is a copy. Much of what is alike follows from the standard.

| Part | Next to FFmpeg's |
|---|---|
| `tables.rs` | Made from minimp3 (CC0) since January 2027. The file did not change by a byte |
| `dsp.rs`, `simd_*.rs` | Other algorithms: two 9-point DCT-III for the IMDCT, Lee's recursion for the DCT-32, one granule per lane |
| `huff.rs` | Another design: several streams in one loop, entries stored and turned into floats later |
| `lib.rs`: `dequant`, `fill_gains`, `group`, `mixed_group`, gapless, header | Written differently |
| `lib.rs`: `stereo`, the intensity part | **Closest.** The same walk from the top band down, a flag for each window, limits of 7 and 32, and a bit mask of illegal positions. minimp3 does it in another way |
| `lib.rs`: `frame` | The same order as FFmpeg's `mp_decode_layer3`, mostly the order of the bitstream. Alike by choice: 2 off the gain for M/S, gains offset by 400, the 6 rows of `LSF_NSF` |
| `lib.rs`: `reorder`, 8 kHz | The same few steps. The sizes at 8 kHz were taken from FFmpeg, see [mpeg2](mpeg2.md) |

The encoder uses `tables.rs`, `dsp.rs` and `simd_*.rs` from the decoder, so none of the parts that are alike.
It has its own question, Helix: see [the encoder's plan](encoder.md#origin-of-the-code).

`patches/` modifies FFmpeg and stays under its licence.

To do, for a decoder that owes nothing to FFmpeg: write the intensity part of `stereo`, and the MPEG-2 scale
factor lengths, again from the standard or after minimp3, and check them with `scripts/check.py`.

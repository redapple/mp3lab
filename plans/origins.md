# Where the code comes from

A reading of the decoder next to FFmpeg's (LGPL 2.1 or later), at the commit in `FFMPEG_COMMIT`:
`mpegaudiodec_template.c`, `mpegaudiodsp_template.c` and `dct32_template.c`. It says what looks alike, not what
the law makes of it. No passage is a copy. Much of what is alike follows from the standard.

| Part | Next to FFmpeg's |
|---|---|
| `tables.rs` | Made from minimp3 (CC0) since January 2027. The file did not change by a byte |
| `dsp.rs`, `simd_*.rs` | Other algorithms: two 9-point DCT-III for the IMDCT, Lee's recursion for the DCT-32, one granule per lane |
| `huff.rs` | Another design: several streams in one loop, entries stored and turned into floats later |
| `lib.rs`: `dequant`, `group`, `mixed_group`, gapless, header | Written differently |
| `lib.rs`: `stereo`, intensity, MPEG-2 scale factor lengths | Rewritten in January 2027, see below |
| `lib.rs`: `fill_gains`, scale factors, region sizes, `reorder` | Followed FFmpeg, more than this page first said. Rewritten too, see below |
| `lib.rs`: `frame`, the side info | The same order as FFmpeg's, which is that of the bitstream |
| `huff.rs`: codes that run past the end of the data | The rule was set to give FFmpeg's output. It only matters for invalid files |

The encoder uses `tables.rs`, `dsp.rs` and `simd_*.rs` from the decoder, so none of the parts that are alike.
It has its own question, [Helix](#the-encoder-next-to-helix).

Under FFmpeg's licence: `patches/`, which modifies it, and `bench/huffbench.c`, which is built on its code. The Android
app contains FFmpeg for the comparison.

## Intensity stereo

The first version followed FFmpeg, down to a fault: it got the last band wrong, and failed the ISO test files
`l3-test45` and `l3-test46`. FFmpeg, at our commit, still does. The rewrite was not done in a clean room: the same
author had read FFmpeg's version, and minimp3's. What is different:

- Scale factors become places while they are read: one number for the version, the step and the position, or "no
  place". The gains of all 71 places are in one table.
- One list of bands for each kind of block, made once. A long band belongs to all three windows, so the same loop
  does long, short and mixed blocks.
- One pass finds where the right channel's own sound ends, a second goes up through the bands. The bands between two places
  go through M/S together.
- MPEG-2 scale factor lengths are the digits of one number, with the sizes in a table.

The rule for the last band, which has no scale factor, comes from minimp3 (CC0): it does as the band before, or is in
the centre if that one is not intensity stereo.

Checks: `scripts/check_iso.py`, all 16 files within 16-bit rounding. Against minimp3, patched files at all 9 rates: 1e-6.
Open: on patched files with mixed blocks, with or without intensity stereo, minimp3 gives something else. FFmpeg
agrees with us without intensity stereo. No ISO file at hand settles it.

## Gains, scale factors, regions and reordering

One list of bands for each kind of block (`Layout`) now gives all of these, and intensity stereo.

- Gains count steps down from the loudest one, so that an index is never negative.
- MPEG-1 and MPEG-2 scale factors go through the same loop: four groups, each with a count and a length.
- The first Huffman region is a number of bands: 8 long ones, 3 short ones, or the long ones of a mixed block. The
  sizes at 8 kHz follow from that, and are no longer special cases.

It decodes to the same bits as before: 432 outputs from files at all 9 rates, with short and mixed blocks. One change for
damaged files: when the right channel of MPEG-1 intensity stereo is lost, the left one stays where it is.

## The encoder next to Helix

A reading of `encoder/` next to Helix's hmp3 (RPSL/RCSL), in January 2027. Helix's source was read before the encoder was
written, so this is not a clean-room implementation. No passage is a copy.

| Step | Helix | Here |
|---|---|---|
| Noise of each band | A masking model, then several steps tried for each band | A formula on the levels of the bands, no trial |
| Left and right, or M/S | Energies of the bands, with a memory of the last choice | An estimate of the bits for both |
| Attacks | Energies of the filterbank's output | Changes in the slope of the samples |
| Scale factors | Tested against the limits of four modes | The nearest ones, then the smallest mode that holds them |
| Huffman regions | A table, then small adjustments | A search for the cheapest cut |
| Counting bits | Sums for two tables in one integer | The same idea, with more tables at once |
| Bitrate | The smallest frame that fits, which may refill the reservoir | The smallest frame that fits |
| Filterbank | The window's symmetries, then Lee's recursion | The same mathematics, one granule per lane |
| MDCT | Folding, then an 18-point DCT of its own kind | Folding, then two 9-point DCT-III |

Two things were closer, and were changed:

- The folding before the MDCT was written out with the same indices in the same order. `lands` in `analysis.rs` now
  works out from the symmetries of the standard's cosine where each sample goes, and one function does long and short
  blocks. The files for 9 tracks are the same to the last bit, at the same speed.
- `quant.rs` had a faster equivalent of Helix's noise measurement. The encoder had no more use for it, and it was removed.

Also alike, but from the standard or common to most encoders: the order of the block types, 0.4054 before truncating,
and x^(3/4) by two square roots.

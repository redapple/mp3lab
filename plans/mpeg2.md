# Plan: MPEG-2 and MPEG-2.5 support

**Status:** done. **Branch:** `rust-decoder`.

## Goal

`mp3lab` decodes Layer III at 8, 11.025, 12, 16, 22.05 and 24 kHz, with the same accuracy as
at the MPEG-1 rates and no slowdown there. These files are common for speech and podcasts.

Before this, `Decoder::new` returned `None` for them.

## What changes

Huffman tables, IMDCT, DCT-32 and window are the same. Only `decoder/src/lib.rs` and the tables
should need work; `huff.rs` and `dsp.rs` should not.

| | MPEG-1 | MPEG-2 and 2.5 |
|---|---|---|
| Granules per frame | 2 | 1 |
| Frame length | 144000 × kbps / rate | 72000 × kbps / rate |
| Bitrates | 32 to 320 | 8 to 160 |
| Side info, stereo / mono | 32 / 17 bytes | 17 / 9 bytes |
| `main_data_begin` | 9 bits | 8 bits |
| Private bits, stereo / mono | 3 / 5 | 2 / 1 |
| `scfsi` | 4 bits per channel | none |
| `scalefac_compress` | 4 bits | 9 bits |
| `preflag` | read | implied, when `scalefac_compress` >= 500 |

## Steps

### 1. Tables

- [x] `scripts/gen_tables.py`: keep all 9 rows of the band tables, not 3. Add
      `ff_lsf_nsf_table` (scale factors per group).
- [x] Add the MPEG-2 Layer III bitrates.

### 2. Header and buffers

- [x] `header()`: accept the three versions. MPEG-2.5 has bit 20 of the header clear, so the
      check of the second byte changes.
- [x] Rate index 0-8 (MPEG-1, 2, 2.5), as in FFmpeg.
- [x] `Decoder` keeps the number of granules per frame. It replaces the constant 2 in `next`,
      `frame`, `with_options` and the loop that skips side channels.
- [x] **`main` buffer:** it holds `batch / 2` frames. A mono MPEG-2 frame is one stream, so a
      batch can hold `batch` frames. Without this change it overflows.
- [x] Position of the Xing/Info tag: after 17 or 9 bytes of side info.
- [x] Free resynchronisation check: MPEG-2.5 weakens the sync word to 11 bits, so false headers
      are more likely. Keep requiring two in a row, with the same version and rate.

### 3. Side info and regions

- [x] Field widths from the table above.
- [x] First region with window switching, in lines:

      | Rate | Short blocks | Start and stop blocks |
      |---|--:|--:|
      | MPEG-1 | 36 | 36 |
      | others | 36 | 54 |
      | 8 kHz | 72 | 108 |

### 4. Scale factors

- [x] Split `scalefac_compress` into 4 lengths. The ranges are <400, <500 and the rest;
      for the right channel of intensity stereo, half the value, with <180, <244 and the rest.
- [x] Mixed blocks: 6 long bands, not 8. At 8 kHz they cover 72 lines, not 36: follow FFmpeg,
      which calls this case untested.
- [x] The largest value of each length marks an illegal intensity position. Keep these as bits.

### 5. Intensity stereo

- [x] Its own ratios: powers of 2^(-1/4) or 2^(-1/2), by the lowest bit of `scalefac_compress`.
- [x] Positions go up to 31, and illegal ones fall back to M/S or L/R.

### 6. Half rate

`--half` on a 22.05 kHz file gives 11.025 kHz, which loses speech that a 16 kHz model needs.

- [x] Replace `half_rate: bool` with `min_rate: Option<u32>`, which halves only if
      the result stays at or above it. With 16000: 44.1 → 22.05, 48 → 24, 32 → 16, and
      24, 22.05 and 16 kHz files stay as they are. `--min-rate=HZ` on the command line; `--half` is
      `--min-rate=0`.

## Checks

- [x] All six rates × mono, joint stereo, plain stereo × low and high bitrates, encoded with LAME:
      samples within 5e-6 of FFmpeg.
- [x] Intensity stereo and mixed blocks, by patching headers as for MPEG-1. No encoder at hand
      makes them.
- [x] MPEG-1 output identical to before, bit for bit, on the 34 files.
- [x] 1,000 damaged files at the new rates, with overflow checks on: no crash.
- [x] MPEG-1 speed unchanged. `scripts/race.py` on a 22.05 kHz file: expect about twice the
      real-time factor of 44.1 kHz.

The comparison is `scripts/check.py`; damaged files are made by `scripts/corrupt.py`.

Results (i7-1370P, 30 December 2026):

- 378 files from 3 songs: within 1.7e-6 of the pinned FFmpeg, relative to the peak where the
  patched files are louder than full scale. Use the pinned one: 6.1 differs on MPEG-2 intensity
  stereo and mixed blocks.
- Patching intensity stereo or mixed blocks into a file changes how many bits the scale factors
  take. `check.py` then clears `big_values`, or the data after them is garbage that decoders
  treat differently.
- MPEG-1 output identical to the previous build, on the same 378 outputs.
- 1,000 damaged files, plain, `--mono` and `--half`: no crash with overflow checks on.
- MPEG-1 speed unchanged. At 22.05 kHz: 10,678x at 160 kbps and 11,574x at 64 kbps, 2.2 times
  and 1.9 times as fast as the patched FFmpeg.

- [x] Add the comparison with FFmpeg as `scripts/check.py`.

## Not included

Free format, and files that change sample rate or channel count midway.

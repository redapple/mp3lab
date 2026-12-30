# How far from the minimum?

Measured 30 December 2026 on an i7-1370P, one performance core, AVX2 build at `aa08bd0`, 20 real
tracks. Cycles are core cycles per granule and channel, 128k. V0 shows the same pattern.

| Stage | Now | Paper minimum | What sets the minimum |
|---|--:|--:|---|
| Window | 1,212 | 567 | 1,134 multiply-adds, 2 per cycle |
| Huffman | 1,106 | ~260 | each lookup waits for the previous one; 4 streams |
| Dequantisation | 721 | ~150 | instruction count, rough |
| IMDCT | 608 | 207 | arithmetic |
| DCT-32 | 418 | 217 | arithmetic |
| Transposing out | 371 | 108 | shuffles |
| Transposing in | 218 | 87 | shuffles |
| Stereo, reordering, rest | 179 | not analysed | counted as it is in the total |
| Antialiasing | 63 | 49 | multiply-adds |
| **Total** | **4,897** | **~1,800** | |

The minimum is a model, not a target: per cycle 2 multiplies or multiply-adds, 3 of any float
arithmetic, 3 loads and 6 instructions. It ignores memory traffic, branch mispredictions and most
dependencies.

## Method

- Stages timed with `rdtsc` in a temporary copy of the code; each stage's share of the ticks,
  times the cycles of the normal build (`perf stat`).
- Operations counted by a temporary version of `simd_avx2.rs` that tallies each call.
- Scripts in `work/floor/` (not in git). The sources are restored after each build.

## Findings

- **Dequantisation**, split with more timers (each includes some timer overhead): building the gain
  array ~280 cycles, ordinary pairs ~260, quads ~140, pairs with linbits ~60 (much more at V0,
  where a third of the pairs have them), zeroing the rest ~70.
- **Huffman** runs about 20 instructions per lookup at 2.9 instructions per cycle, and has about
  half of all mispredicted branches. It is limited by the amount of work, not by the chain of
  lookups. Guess, not checked in the assembly: 4 streams need more values than there are registers.
- **Transposing out** is 3.4 times its minimum.
- **mpg123** is not cheaper at any stage it shares: IMDCT ~1,600 cycles (ours 608), synthesis
  ~3,400 (ours 2,000), Huffman and dequantisation with its patch ~3,700 by subtraction (ours
  1,830). The other decoders are slower overall; their stages have not been timed.

## Smaller experiments, same day

- **Profile-guided optimisation:** 0 to 4% with AVX2, 1 to 6% with SSE2. Not adopted.
- **Window on 2, 3 or 6 time slots at once:** 3 gives 0 to 3% with AVX2 and 3 to 5% with SSE2;
  6 is up to 13% slower. Not applied.
- **Gain array:** writing 32 lines unconditionally per band, in place of 8 at a time in a loop,
  gives 2 to 3% with AVX2 and nothing with SSE2, bit-identical. That is about half of the array's
  estimated ~280 cycles at most; the time of the step itself was not measured again. 16 lines did
  no better than 32 with AVX2, and 64 would run past the end of the array.

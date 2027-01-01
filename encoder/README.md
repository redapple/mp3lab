# mp3lab encoder (prototype)

- `analysis.rs`: the forward transforms, samples in, 576 lines per granule and channel out. Long,
  start, short, stop and mixed blocks.
- `quant.rs` (AVX2 only): the inner loops of a bit-allocation search, x^(3/4) and the error left by a
  step size. The minimal encoder does not use the latter yet.
- `encode.rs` (AVX2 only): the smallest complete encoder. MPEG-1 stereo, short blocks
  for attacks, M/S stereo by frame, and a bit reservoir.
- `attack.rs` (AVX2 only): finds the attacks, on the 16-bit samples of both channels at once.
- `shape.rs` (AVX2 only): the step of each scale factor band, from the levels of the bands.

It uses the decoder's vector layer, short DCTs and tables from `../decoder/src`.

    cargo test --release -- --nocapture
    cargo run --release --bin mp3enc -- in.wav out.mp3 170    # larger: coarser, smaller file
    cargo run --release --bin fwdbench -- samples.f32    # interleaved stereo float, 44.1 kHz

The tests compare with the standard's formulas in f64, and pass the lines through the decoder's
synthesis: 84 dB, the limit of the standard's filterbank.

One core of a cloud Xeon, 505 s of 44.1 kHz stereo music, long blocks, best of 15:

| | ns per granule and channel | times realtime |
|---|--:|--:|
| This, 32 subbands | 834 | 7,831 |
| This, 24 subbands | 785 | 8,319 |
| Helix's, gcc -O3, 32 subbands | 3,399 | 1,921 |
| Helix's, `-march=native -ffast-math`, 32 subbands | 2,990 | 2,184 |

The lines match Helix's, scale and signs included, with a difference 121 dB down.
Not tried: the `sse2` feature, ARM.

## Quantise and measure

The 1.2 to 1.4 million calls that Helix's search makes on 125 s of music (7 tracks), recorded and
replayed from cache, best of 15, same Xeon. Helix's version also takes a logarithm.

| | 128k | V75 | 256k |
|---|--:|--:|--:|
| `noise`, ns per call | 8.3 | 8.2 | 8.6 |
| Helix's, gcc -O3 | 20.5 | 20.2 | 22.5 |
| `pow34`, ms in all | 3.2 | 3.2 | 3.2 |
| Helix's | 7.4 | 7.3 | 7.4 |

All but 5 of the 4 million answers are within 0.02 dB of Helix's. In those 5, a line falls on a rounding
boundary.

A call covers 12 lines on average, and a third are for 4 lines, so 8 lanes are mostly not full.

Tried and dropped, no faster on this trace:

- Picking a register lookup instead of a gather when all values are below 8 or 16: 9.9 ns per call
  against 8.9 in the same run. The branch costs more than the gather. A CPU with slow gathers may differ.
- One step per lane, 8 steps at once: the search only tries 2.1 steps per band.
- The 11 lowest bands of a granule in one pass, 8 steps each.

## The minimal encoder

1,515 s of 44.1 kHz stereo music, one core of the same Xeon, CPU time of the whole program, best of 9:

| | kbit/s | times realtime |
|---|--:|--:|
| `mp3enc`, gain 170 | 107 | 3,069 |
| the same without M/S and reservoir | 124 | 3,394 |
| Helix, `-V75` | 136 | 559 |
| Helix, `-V75`, built with `-march=native -ffast-math` | 136 | 681 |

Without reading and writing files it is about 3,600 times. Transforms take 37% of that, the level, M/S and
quantisation 32%, Huffman coding and putting the file together 23%, reading samples 7%.

## Bit reservoir and M/S

File sizes for the same steps, so the same noise, on two sets of music (one song; 7 other tracks):

| gain 171.7 | the song | 7 tracks |
|---|--:|--:|
| Neither | 130.7 kbit/s | 108.6 |
| Bit reservoir | 118.7 | 99.1 |
| and M/S | 113.8 | 94.4 |

- The reservoir brings padding from 9% of the file to 0.2% or less.
- M/S is chosen for a frame by comparing sums of log2(1 + |line| / step). This gets 95 to 97% of what
  the best choice for every frame would save. The same on |line|^(3/4) was no better, and 10% slower overall
  for its square roots.

## Noise shaping by frequency

Each scale factor band gets its own step, straight from the levels of the bands (`src/shape.rs`). Nothing is
quantised twice and no noise is measured. For each granule and channel:

1. Sum |x|^(3/4) in each band, which the quantiser needs anyway, and take log2.
2. Let a band rise by at most 3 dB a granule (`attack`): with long blocks, the noise of an attack is heard
   before it.
3. Nothing counts as more than 33 dB below the granule's level (`floor`).
4. Smooth with the two neighbours: 1/4, 1/2, 1/4.
5. The step follows the granule's level entirely, and the band's level within it by 0.65, plus 12 dB more at
   the top than at the bottom (`tilt`). Below 2 kHz it is finer still, by 9 dB in the first band (`bass`).
6. Send it as a global gain and scale factors. The second granule reuses groups of the first when equal.

Steps 1, 3, 4 and the tilt are those of LC3's spectral noise shaping, the Bluetooth LE Audio codec.
AC-3 also derives its allocation from the levels alone. Less noise for tonal bands, as in the standard's
models, was tried and made no difference.

Means at the same average bitrate, on 20 passages of 6 s that were not used for tuning (14 of 7 tracks, 6 of
one song):

| | 2f, 130 kbit/s | Zimtohrli | 2f, 98 kbit/s | Zimtohrli |
|---|--:|--:|--:|--:|
| No shaping | 83.9 | 4.47 | 70.2 | 4.06 |
| Shaping | 97.1 | 4.85 | 79.7 | 4.63 |
| Helix | 91.1 | 4.82 | 76.1 | 4.66 |

These scores were also the target of the tuning, on other passages of the same music, and `follow` was
settled with some of these. Nobody has listened yet.

It costs 6% of the speed: 2,800 times realtime against 2,980, at 134 and 128 kbit/s, same Xeon. The first version cost twice that; what helped was summing the bands without loops, computing steps
with a vector exponential instead of a table, and giving lines their band's step with one permutation in
the quantiser.

## Short blocks

A granule takes short blocks when the sum of |x[i] - 2 x[i-1] + x[i-2]| over 2.2 ms rises by a factor of 4.
The samples are searched 128 ahead of the granule: without that, an attack in its first 3 ms got its short
blocks a granule too late. Each of the 3 windows has its own levels and steps, limited in how fast they rise
from one to the next, and steps are 4.5 dB finer than in long blocks.

Noise over 1.5 kHz in the 12 ms before sharp attacks, against the music there, in the half of a song with 84
of them that was not used for tuning:

| | Median, 130 kbit/s | Over 6 dB worse than Helix | Median, 98 kbit/s | Over 6 dB worse |
|---|--:|--:|--:|--:|
| Long blocks only | -9.6 dB | 57% | -6.3 dB | 52% |
| Short blocks | -13.7 dB | 6% | -10.6 dB | 8% |
| Helix | -16.4 dB | | -12.8 dB | |

2f and Zimtohrli move by less than 1 point and 0.02: they average over seconds. The cost is 3% of the speed,
2,710 times realtime against 2,800, with 2.3% of the granules short. In a blind test of 3 passages chosen
for this pre-echo, before it was fixed, the listener did not hear it.

## Huffman regions

The large values of a granule are cut in 3 regions, each with its own code table. They used to be equal
thirds of the bands. `cut` in `src/encode.rs` now looks for the cheapest cut: it adds up, band by band, what
each of 13 tables and the two with linbits would take, 16 sums in one vector, so any region costs a
subtraction and a minimum. For each end of the first region it counts the most promising end of the second,
then all 8 for the best one. Files are 1.3 to 1.6% smaller at 125 to 137 kbit/s, 0.9 to 1.0% at 92 to 96, and decode to the
same samples. Counting every cut gives 1.4 to 1.7% and 1.0 to 1.2%. It costs 9% of the speed: 2,450 times realtime
against 2,680. `--thirds` (`search_regions` in the library) turns it off.

## Why the step follows the level

With a fixed step, loud music took the bits that quiet passages needed. In a blind test of 6 passages of
one song, one listener, at the same average bitrate as Helix, Helix was preferred in 5 and there was no
difference in the loudest, where the fixed step had spent 241 kbit/s against 129.

Mean excess of noise over a crude masking threshold, in dB, at about 130 and 124 kbit/s:

| | that song | 7 other tracks |
|---|--:|--:|
| Fixed step | 2.53 | 2.06 |
| Step follows the level | 1.65 | 1.45 |
| Helix | 1.27 | 0.84 |

This threshold model is crude, and published metrics put the encoder further behind Helix. Their scores are
in [the plan](../plans/encoder.md); `scripts/quality.py` computes them.

The tests decode the files with `../decoder` and find exactly the samples that the quantised lines give.

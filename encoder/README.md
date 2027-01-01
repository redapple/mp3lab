# mp3lab encoder (prototype)

- `analysis.rs`: the forward transforms, samples in, 576 lines per granule and channel out. Long,
  start, short, stop and mixed blocks.
- `quant.rs` (AVX2 only): the inner loops of a bit-allocation search, x^(3/4) and the error left by a
  step size. The minimal encoder does not use the latter yet.
- `encode.rs` (AVX2 only): the smallest complete encoder. MPEG-1 stereo, long blocks, no scale factors.
  Each granule and channel has one step size for all lines, which follows its level. M/S stereo by
  frame, and a bit reservoir.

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

What is left is mostly the distribution over frequency, which needs scale factors.

This threshold model is crude, and published metrics put the encoder further behind Helix. Their scores are
in [the plan](../plans/encoder.md); `scripts/quality.py` computes them.

The tests decode the files with `../decoder` and find exactly the samples that the quantised lines give.

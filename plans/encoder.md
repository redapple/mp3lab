# A fast MP3 encoder

State on 1 January 2027: `encoder/` makes valid files at about 2,450 times realtime on one core of a cloud
Xeon, where Helix 5.2.4 (gcc -O3) makes 560. What it does and the measurements are in
[its README](../encoder/README.md).

## Listening

One listener, six passages of 8 s of one song, blind, against Helix at the same average bitrate (about 130
kbit/s, one passage about 98). None of these had the reservoir and M/S.

| | Helix preferred | No difference |
|---|--:|--:|
| Fixed step | 5 | 1 |
| Step follows the level | 1 (the one at 98) | 5 |

Nobody has listened to the version with the reservoir and M/S.

## Scores

`scripts/quality.py` gives perceptual scores: the 2f model and ViSQOL (from `sori-metrics`) and Zimtohrli.
Means over the same six passages, whole song at the bitrate shown:

| | kbit/s | 2f (0 to 100) | Zimtohrli (1 to 5) |
|---|--:|--:|--:|
| Helix | 130 | 90 | 4.8 |
| With reservoir and M/S | 130 | 77 | 4.2 |
| Step follows the level | 131 | 67 | 3.9 |
| Helix | 98 | 75 | 4.6 |
| With reservoir and M/S | 98 | 63 | 3.8 |
| Step follows the level | 99 | 56 | 3.5 |

That was before noise shaping by frequency. With it, the scores are above Helix's at 130 kbit/s, and mixed at
98: higher on 2f, slightly lower on Zimtohrli, where quiet passages (1:44 of the song) are the weakest. See
[the README](../encoder/README.md). 

Third blind test, noise shaping with long blocks only, 6 passages of two songs chosen where the encoder should
struggle, 3 at 130 and 3 at 98 kbit/s: Helix 2, no difference 4. The listener called the 2 "really minor".
Both are in the same song, and in both the encoder's noise below 300 Hz is 7 to 9 dB over Helix's, and 2 to 5
dB from 300 to 2000 Hz. 2f scored the encoder higher in both. So the tilt, which was tuned with 2f, may take too much from the
low bands: to be tried by ear.

Fourth blind test, `bass` at 1.5 (noise below 300 Hz about 6 dB lower, near Helix's at 130 kbit/s) against 0, at
the same bitrate: 5 passages at 98 kbit/s, cleaner bass 2, current 0, no difference 3; 1 at 130, current 1. Too few to
prove anything. It is now on by default, as planned before the test unless the current version won.

Fifth blind test, with all of the above, against LAME 4.1 at its default 128 kbit/s CBR; files of the encoder
average 128 kbit/s per song; levels matched, since LAME's CBR turns the sound down to 0.95. 6 passages of 5 songs:
encoder 2, LAME 0, no difference 4, "all are very close". So no sign that it is worse, from one listener and
mostly songs used in development. LAME's VBR, unseen music and difficult recordings are still to be tried.

An earlier noise-to-mask model of our own, also used to tune the
encoder, had put it about level: do not use that one.

How far to trust them: in the 12 blind comparisons above, all preferred Helix in the 6 where the listener
did. The difference in score was larger where the listener heard one than where not in 35 of 36 pairs for
Zimtohrli, 34 for 2f, 33 for ViSQOL and 31 for the noise-to-mask ratio. That is one listener and one song,
too little to rank the metrics. They also see differences of 11 to 31 points of 2f where the listener heard
none. Use them to catch regressions and find weak passages, on more music than this, and listen before
deciding. ViSQOL's absolute values are odd: 2.6 for Helix at 130 kbit/s in one passage.

## Is the noise what the formula expects?

Measured in every band, on 4 pop files and the 70 of the EBU's SQAM, at 129 and 87 kbit/s on average: the
median is 0.3 dB or less under what the steps that were asked for should give. 4% of the bands in pop and 6%
in SQAM are over 3 dB louder in one granule, mostly those of 4 lines, where chance alone gives 8%. Before the
last change to the rounding of the scale factors, 0.03% and 0.9% stayed so over half a second, and most of the
large errors in SQAM came from `FINEST`, at about -101 dBFS. So a check of the noise with a correction is not
worth its time. It says nothing of whether the limits themselves are right.

## Next

1. **Blind test at about 96 kbit/s**, with other music too.
2. **Noise by frequency:** done, by direct formula. To be confirmed by ear.
3. **Short blocks** for attacks: done. Next, less noise in the low bands (see the third blind test).
4. **Better choices with the time left:** rate-distortion optimised quantisation (trellis).
5. Times on the i7-1370P and the Ryzen. The noise loop of `quant.rs` uses gathers, which may be slow there.
6. NEON and SSE2. The transforms are written for them but were not tried; the rest is AVX2 only.
7. Mono, MPEG-2 rates, gapless information, encoding as a stream.

## Origin of the code

The formulas are the standard's, and the code tables come from `decoder/src/tables.rs`, so from FFmpeg's
copies. No code is from Helix (RPSL/RCSL), which was the reference for speed and noise. Its source, the
noise loop and transforms included, was read before these were written, so this is not a clean-room
implementation.

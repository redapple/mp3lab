# A fast MP3 encoder

State on 1 January 2027: `encoder/` makes valid files at about 3,000 times realtime on one core of a cloud
Xeon, where Helix 5.2.4 (gcc -O3) makes 560. What it does and the measurements are in
[its README](../encoder/README.md).

## Listening

One listener, six passages of 8 s of one song, blind, against Helix at the same average bitrate (about 130
kbit/s, one passage about 98). None of these had the reservoir and M/S.

| | Helix preferred | No difference |
|---|--:|--:|
| Fixed step | 5 | 1 |
| Step follows the level | 1 (the one at 98) | 5 |

With the reservoir and M/S, a crude noise-to-mask model puts it about level with Helix at 98 and 124 to 130
kbit/s. Nobody has listened to that version. The model was also used to tune the encoder, and it was wrong
about one of the six passages.

## Next

1. **Blind test at about 96 kbit/s**, with other music too.
2. **Noise by frequency:** a step per band from a simple masking estimate, sent as scale factors, without a
   search.
3. **Short blocks** for attacks. The transforms have them, the encoder does not use them yet.
4. **Better choices with the time left:** rate-distortion optimised quantisation (trellis).
5. Times on the i7-1370P and the Ryzen. The noise loop of `quant.rs` uses gathers, which may be slow there.
6. NEON and SSE2. The transforms are written for them but were not tried; the rest is AVX2 only.
7. Mono, MPEG-2 rates, gapless information, encoding as a stream.

## Origin of the code

The formulas are the standard's, and the code tables come from `decoder/src/tables.rs`, so from FFmpeg's
copies. No code is from Helix (RPSL/RCSL), which was the reference for speed and noise. Its source, the
noise loop and transforms included, was read before these were written, so this is not a clean-room
implementation.

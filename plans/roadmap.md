# Roadmap

The decoder's state and what could come next. Speeds are times realtime on one core of a cloud
Xeon, two-minute synthetic 44.1 kHz stereo track, from `scripts/race.py`.

| | 128k | V0 | 320k |
|---|--:|--:|--:|
| `mp3lab` | 4,747 | 4,396 | 4,601 |
| `mp3lab`, mono and half rate | 10,554 | 9,486 | 9,160 |
| FFmpeg with the Huffman patch | 2,583 | 2,145 | 2,162 |
| Fastest other decoder | 2,021 | 1,520 | 1,514 |

## Next, in order

1. **Real music on real machines.** Every number above comes from one synthetic track on one CPU.
   Run `scripts/race.py --core 0` on the i7-1370P and the Ryzen 7 7730U with a 128k, a V0 and a
   320k track. This can change the rest of the list.
2. **MPEG-2 and 2.5:** see [mpeg2.md](mpeg2.md).
3. **Resampling to 16 kHz**, for Whisper and similar models: from 22.05 or 24 kHz, after the
   half-rate decode. Compare the whole path with `ffmpeg -ac 1 -ar 16000`, for speed and for
   the model's transcripts.

## Later

- **Trim the encoder delay and padding** from the LAME tag, for gapless output.
- **Conformance:** run the ISO 11172-4 and 13818-4 test vectors.
- **AVX-512:** 16 lanes, so 4 stereo frames at a time. Guess: 25 to 40% faster, on servers only.
- **ARM (NEON):** 4 lanes hold one stereo frame. Needed for the Android app.
- **Runtime CPU detection**, instead of building for `x86-64-v3`.
- **Finish or drop the FFmpeg port** of the interleaved Huffman loop. The experiment gave 1.18× at
  128k and 1.33× at 320k over the first patch, but stopped without output on the V0 file, and it
  is not in the repository.

## Tried and dropped

On the cloud Xeon, best time in ms for the 128k / 320k track. Current code: 22.9 / 26.0.

| Idea | Result | Note |
|---|--:|---|
| Window on 6 time slots at once | 23.8 / 26.2 | 11% faster alone, not in the whole decoder |
| Vector reordering of short blocks | 22.9 / 26.1 | no difference |
| Gains filled 16 lines at a time | 22.7 / 25.8 | under 1%, within noise |
| Keep only the lanes needed between groups | 30.3 / 27.6 | less memory, but slower |
| Read neighbouring Huffman regions as one | 23.7 / 27.1 | slower, and the output was wrong |
| 5 Huffman streams instead of 4 | no gain | |

Memory is a large part of the limit: this CPU does about 1.6 multiply-adds per cycle from the L1
cache and 1.2 from L2, and the transforms' data does not fit in L1. Other CPUs may differ, so the
first three are worth another try on the i7 and the Ryzen.

## Traps

- **4K aliasing.** Addresses that share their low 12 bits slow each other down. The stack is
  pinned to a fixed place in its page for that reason (`Synth::run`), and the order of the fields
  of `Synth` matters. Time any change of layout over many runs.
- **`streams` must stay a fixed-size array.** As a slice it is 5% slower.

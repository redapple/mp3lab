# Roadmap

The decoder's state and what could come next. Speeds are times realtime on one core of a cloud
Xeon, two-minute synthetic 44.1 kHz stereo track, from `scripts/race.py`.

| | 128k | V0 | 320k |
|---|--:|--:|--:|
| `mp3lab` | 4,747 | 4,396 | 4,601 |
| `mp3lab`, mono and half rate | 10,554 | 9,486 | 9,160 |
| FFmpeg with the Huffman patch | 2,583 | 2,145 | 2,162 |
| Fastest other decoder | 2,021 | 1,520 | 1,514 |

On an i7-1370P, one performance core, two songs of real music (30 December 2026):

| | 128k | V0 | 320k |
|---|--:|--:|--:|
| `mp3lab` | 5,795 / 5,852 | 5,051 / 5,285 | 4,987 / 5,124 |
| FFmpeg with the Huffman patch | 3,231 / 3,220 | 2,646 / 2,729 | 2,485 / 2,509 |
| FFmpeg | 2,364 / 2,333 | 1,896 / 1,909 | 1,825 / 1,788 |

Built for baseline x86-64 (`sse2` feature, 30 December 2026), 20 real tracks, same i7. The others
are built without SIMD.

| | 128k | V0 | 320k |
|---|--:|--:|--:|
| `mp3lab`, SSE2 | 4,444 | 3,696 | 3,492 |
| `mp3lab`, one granule at a time, no SIMD (not kept) | 1,743 | 1,517 | 1,505 |
| FFmpeg with the Huffman patch | 1,886 | 1,580 | 1,514 |
| mpg123 with its patch | 1,715 | 1,347 | 1,259 |

## Next, in order

1. **Real music on real machines.** Every number above comes from one synthetic track on one CPU.
   Run `scripts/race.py --core 0` on the i7-1370P and the Ryzen 7 7730U with a 128k, a V0 and a
   320k track. This can change the rest of the list. Done on the i7 (above), the Ryzen is left.
2. **MPEG-2 and 2.5:** done, see [mpeg2.md](mpeg2.md).
3. **Resampling to 16 kHz**, for Whisper and similar models: from 22.05 or 24 kHz, after the
   half-rate decode. Compare the whole path with `ffmpeg -ac 1 -ar 16000`, for speed and for
   the model's transcripts.

## Later

- **Conformance:** run the ISO 11172-4 and 13818-4 test vectors.
- **AVX-512:** 16 lanes, so 4 stereo frames at a time. Guess: 25 to 40% faster, on servers only.
- **ARM (NEON):** done, `simd_neon.rs`. On a Cortex-A78, 2.7 to 3.2 times the speed of FFmpeg's
  `mp3float` (12 s synthetic track, ms, FFmpeg / with the 10-bit Huffman patch / this): 128k 9.08 / 7.85 / 3.33,
  V0 11.99 / 9.12 / 3.89, 320k 12.23 / 9.01 / 3.85. On a Galaxy S10e, six songs:
  1.90 times on the small cores, 1.84 on the medium ones, 3.0 on the big ones.
- **Runtime CPU detection:** done. The decoder is compiled for AVX2 and for SSE2, see `lib.rs`.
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

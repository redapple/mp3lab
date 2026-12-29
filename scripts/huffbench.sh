#!/usr/bin/env bash
# huffbench.sh file.mp3... : time the interleaved Huffman loop against the patch's loop (x86-64, AVX2)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
W="$ROOT/work"
[ -f "$W/host-fast/libavcodec/libavcodec.a" ] || "$ROOT/scripts/compare.sh"
${CC:-cc} -O3 -mavx2 -mbmi -mbmi2 -mmovbe -I"$W/src-fast" -I"$W/host-fast" "$ROOT/bench/huffbench.c" -o "$W/huffbench" \
    "$W/host-fast"/libavcodec/libavcodec.a "$W/host-fast"/libavutil/libavutil.a -lm -lpthread
for f in "$@"; do "$W/huffbench" "$f"; done

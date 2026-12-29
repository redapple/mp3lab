#!/usr/bin/env bash
# build_ffmpeg.sh <dir> : fetch the pinned FFmpeg into <dir>/src-stock and a patched copy into <dir>/src-fast
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
mkdir -p "$1"
W="$(cd "$1" && pwd)"
if [ ! -d "$W/src-stock" ]; then
    git init -q "$W/src-stock"
    git -C "$W/src-stock" fetch -q --depth 1 https://github.com/FFmpeg/FFmpeg.git "$(cat "$ROOT/FFMPEG_COMMIT")"
    git -C "$W/src-stock" checkout -q FETCH_HEAD
fi
if [ ! -d "$W/src-fast" ]; then
    cp -r "$W/src-stock" "$W/src-fast"
    git -C "$W/src-fast" apply "$ROOT/patches/mp3-huffman-fast.patch"
fi

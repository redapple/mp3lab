#!/usr/bin/env bash
# compare.sh file.mp3... : stock and patched output hashes on this machine, both decoders
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
W="$ROOT/work"
"$ROOT/scripts/build_ffmpeg.sh" "$W"
for v in stock fast; do
    mkdir -p "$W/host-$v"
    (cd "$W/host-$v"
     [ -f ffbuild/config.mak ] || "../src-$v/configure" --disable-everything --disable-autodetect \
         --disable-doc --disable-programs --enable-decoder=mp3,mp3float --enable-demuxer=mp3 \
         --enable-parser=mpegaudio --enable-protocol=file > configure.log
     make -j"$(nproc)" > make.log)
    cc -O2 -I"$W/src-$v" -I"$W/host-$v" "$ROOT/bench/mp3bench.c" -o "$W/mp3bench-$v" \
        "$W/host-$v"/libavformat/libavformat.a "$W/host-$v"/libavcodec/libavcodec.a \
        "$W/host-$v"/libswresample/libswresample.a "$W/host-$v"/libavutil/libavutil.a -lm -lpthread
done
status=0
for f in "$@"; do
    for d in mp3float mp3; do
        a="$("$W/mp3bench-stock" "$f" 5 $d)"
        b="$("$W/mp3bench-fast" "$f" 5 $d)"
        echo "$f $d"; echo "  stock $a"; echo "  fast  $b"
        [ "${a##*hash=}" = "${b##*hash=}" ] || { echo "  OUTPUT DIFFERS"; status=1; }
    done
done
exit $status

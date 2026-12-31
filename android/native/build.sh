#!/usr/bin/env bash
# Cross-builds the decoders for arm64 Android into jniLibs: three FFmpeg builds and decoder/.
# They are named lib*.so so that Android installs them as executable files.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
: "${ANDROID_NDK_HOME:?set ANDROID_NDK_HOME}"
API=29
TC="$ANDROID_NDK_HOME/toolchains/llvm/prebuilt/linux-x86_64/bin"
CC="$TC/aarch64-linux-android$API-clang"
W="$ROOT/android/native/work"
OUT="$ROOT/android/app/src/main/jniLibs/arm64-v8a"
mkdir -p "$W" "$OUT"
"$ROOT/scripts/build_ffmpeg.sh" "$W"

build() { # name source extra-cflags
    mkdir -p "$W/$1"
    (cd "$W/$1"
     "$W/$2/configure" --target-os=android --arch=aarch64 --enable-cross-compile \
        --cc="$CC" --ar="$TC/llvm-ar" --ranlib="$TC/llvm-ranlib" --nm="$TC/llvm-nm" --strip="$TC/llvm-strip" \
        --disable-everything --disable-autodetect --disable-doc --disable-programs --disable-network \
        --enable-protocol=file --enable-demuxer=mp3 --enable-parser=mpegaudio \
        --enable-decoder=mp3float --extra-cflags="$3"
     make -j"$(nproc)")
    "$CC" -O2 -I"$W/$2" -I"$W/$1" "$ROOT/bench/mp3bench.c" -o "$OUT/libbench_$1.so" \
        "$W/$1/libavformat/libavformat.a" "$W/$1/libavcodec/libavcodec.a" \
        "$W/$1/libswresample/libswresample.a" "$W/$1/libavutil/libavutil.a" -lm
}
build stock src-stock ""
build fast11 src-fast "-DMPA_HUFF_FAST_BITS=11"
build fast10 src-fast "-DMPA_HUFF_FAST_BITS=10"

rustup target add aarch64-linux-android
CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER="$CC" cargo build --release --locked \
    --manifest-path "$ROOT/decoder/Cargo.toml" --target aarch64-linux-android --target-dir "$W/rust"
"$TC/llvm-strip" -o "$OUT/libbench_mp3lab.so" "$W/rust/aarch64-linux-android/release/mp3lab"

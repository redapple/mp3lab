#!/usr/bin/env python3
"""race.py [--core N] [--rounds N] file.mp3... : speed of MP3 decoders on this machine

Builds every decoder at a pinned version (first run: a few minutes and network access), then
decodes each file from memory on one core. Decoders take turns; the table keeps each one's best
time over its compilers and flags. Needs x86-64 Linux with AVX2, cargo, git, make, cmake, nasm
and gcc or clang, or both.

On a hybrid Intel CPU, --core should name a performance core (usually 0)."""
import argparse, os, re, shutil, subprocess, sys

REPOS = {
    "minimp3": ("https://github.com/lieff/minimp3", "928adbca79502dbeb4cd6dc8194c31c36228e221"),
    "dr_libs": ("https://github.com/mackron/dr_libs", "dfbebc36e7a17a0f9511798c1bd77d96f0e74413"),
    "mpg123": ("https://github.com/madebr/mpg123", "c7e837baeb98df666b6f42df603c4344ccc034c4"),
}
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
W = os.path.join(ROOT, "work", "race")
FLAGS = {"base": [], "v3": ["-march=x86-64-v3"]}


def sh(cmd, log, cwd=None, env=None):
    with open(os.path.join(W, log + ".log"), "a") as f:
        r = subprocess.run(cmd, cwd=cwd, env={**os.environ, **(env or {})}, stdout=f, stderr=f)
    if r.returncode:
        sys.exit(f"failed: {' '.join(cmd)}\nsee {f.name}")


def build():
    """Returns [(decoder, variant, command)]; the command takes a file and a repeat count."""
    os.makedirs(W, exist_ok=True)
    ccs = [c for c in ("gcc", "clang") if shutil.which(c)]
    missing = [t for t in ("cargo", "git", "make", "cmake", "nasm") if not shutil.which(t)]
    if missing or not ccs:
        sys.exit("missing: " + ", ".join(missing + ([] if ccs else ["gcc or clang"])))
    if not {"avx2", "fma", "bmi2"} <= set(open("/proc/cpuinfo").read().split()):
        sys.exit("this CPU has no AVX2, FMA or BMI2")
    runs = []

    print("building: C decoders", flush=True)
    for name, (url, commit) in REPOS.items():
        d = os.path.join(W, name)
        if not os.path.exists(os.path.join(d, ".done")):
            shutil.rmtree(d, ignore_errors=True)
            sh(["git", "init", "-q", d], name)
            sh(["git", "fetch", "-q", "--depth", "1", url, commit], name, d)
            sh(["git", "checkout", "-q", "FETCH_HEAD"], name, d)
            open(os.path.join(d, ".done"), "w").close()
    m = os.path.join(W, "mpg123-build")
    sh(["cmake", "-S", os.path.join(W, "mpg123/ports/cmake"), "-B", m, "-DCMAKE_BUILD_TYPE=Release",
        "-DBUILD_SHARED_LIBS=OFF", "-DBUILD_PROGRAMS=OFF", "-DBUILD_LIBOUT123=OFF"], "mpg123")
    sh(["cmake", "--build", m, "-j"], "mpg123")
    for cc in ccs:
        for v, flags in FLAGS.items():
            exe = os.path.join(W, f"c-{cc}-{v}")
            sh([cc, "-O3", "-w", *flags, "-I", W + "/minimp3", "-I", W + "/dr_libs", "-I", W + "/mpg123/src/include",
                os.path.join(ROOT, "bench/race/cbench.c"), m + "/src/libmpg123/libmpg123.a", "-lm", "-o", exe], "c")
            runs += [(n, f"{cc} {v}", [exe, n]) for n in ("minimp3", "dr_mp3")]
    runs += [(n, ccs[0], [exe, n]) for n in ("mpg123", "mpg123-mono-half")]

    print("building: Rust decoders", flush=True)
    for v, cpu in (("base", "x86-64"), ("v3", "x86-64-v3")):
        t = os.path.join(W, "rust-" + v)
        sh(["cargo", "build", "--release", "--locked", "--target-dir", t] + (["--features", "ours"] if v == "v3" else []),
           "rust", os.path.join(ROOT, "bench/race"), {"RUSTFLAGS": "-C target-cpu=" + cpu})
        names = ["rusty_mp3", "nanomp3", "symphonia"] + (["mp3lab", "mp3lab-2", "mp3lab-mono-half"] if v == "v3" else [])
        runs += [(n, v, [t + "/release/race", n]) for n in names]

    print("building: FFmpeg, stock and patched", flush=True)
    sh([os.path.join(ROOT, "scripts/build_ffmpeg.sh"), os.path.join(ROOT, "work")], "ffmpeg")
    for cc in ccs:
        for v in ("stock", "fast"):
            src, d = os.path.join(ROOT, "work/src-" + v), os.path.join(W, f"ffmpeg-{v}-{cc}")
            os.makedirs(d, exist_ok=True)
            if not os.path.exists(d + "/ffbuild/config.mak"):
                sh([src + "/configure", "--cc=" + cc, "--disable-everything", "--disable-autodetect", "--disable-doc",
                    "--disable-programs", "--enable-decoder=mp3float", "--enable-demuxer=mp3",
                    "--enable-parser=mpegaudio", "--enable-protocol=file"], "ffmpeg", d)
            sh(["make", f"-j{os.cpu_count()}"], "ffmpeg", d)
            exe = f"{d}/mp3bench"
            sh([cc, "-O2", "-I", src, "-I", d, os.path.join(ROOT, "bench/mp3bench.c"), "-o", exe]
               + [f"{d}/lib{x}/lib{x}.a" for x in ("avformat", "avcodec", "swresample", "avutil")]
               + ["-lm", "-lpthread"], "ffmpeg")
            runs.append(("ffmpeg" if v == "stock" else "ffmpeg + patch", cc, [exe]))
    return runs


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--core", type=int, default=0)
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("files", nargs="+")
    a = p.parse_args()
    for f in a.files:
        if not os.path.isfile(f):
            sys.exit(f"no such file: {f}")
    runs = build()
    cpu = re.search(r"model name\s*: (.*)", open("/proc/cpuinfo").read())
    print(f"\n{cpu[1] if cpu else 'unknown CPU'}, core {a.core}, best of {a.rounds} rounds\n")
    ours = {"mp3lab": "mp3lab, 8 frames", "mp3lab-2": "mp3lab, 2 frames"}
    for f in a.files:
        best, secs = {}, None
        for r in range(a.rounds):
            for i, (name, variant, cmd) in enumerate(runs):
                args = [f, "3", "mp3float"] if name.startswith("ffmpeg") else [f, "3"]
                o = subprocess.run(["taskset", "-c", str(a.core), *cmd, *args], capture_output=True, text=True).stdout
                t = re.match(r"([\d.]+) ms", o)
                if s := re.search(r"seconds=([\d.]+)", o):
                    secs = float(s[1])
                if t and not re.search(r"samples 0$", o.strip()) and (name not in best or float(t[1]) < best[name][0]):
                    best[name] = (float(t[1]), variant)
        print(f"{os.path.basename(f)}, {secs or 0:.0f} s, {os.path.getsize(f) * 8 / 1000 / (secs or 1):.0f} kbps")
        if not secs or not best:
            print("  FFmpeg could not decode this file\n")
            continue
        for half in (False, True):
            if half:
                print("  mixed to mono, at half the sample rate:")
            for name, (ms, variant) in sorted(best.items(), key=lambda x: x[1]):
                if name.endswith("-mono-half") == half:
                    name = ours.get(name, name).removesuffix("-mono-half")
                    print(f"  {name:18} {ms:9.2f} ms {secs * 1000 / ms:7.0f}x   {variant}")
        for name in {n for n, _, _ in runs} - set(best):
            print(f"  {ours.get(name, name):18} could not decode this file")
        print()


main()

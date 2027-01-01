#!/usr/bin/env python3
"""quality.py [--at S,S,...] [--length S] original.wav encoded.mp3... : perceptual scores of MP3 files

Decodes each file with ffmpeg, finds its delay, and compares it with the original. Without --at,
scores the whole file; with it, passages starting at those seconds, then their mean.

  2f     estimated MUSHRA score, 0 to 100    worst  lowest 2f of any second
  zimt   Zimtohrli's approximate MOS, 1 to 5 nmr    total noise-to-mask ratio, dB, lower is better
  visqol ViSQOL audio mode, 1 to about 4.7

These find regressions and weak passages. They do not replace listening: see plans/encoder.md.
Needs cargo, g++, git, ffmpeg and numpy. The first run builds the tools in work/quality."""
import argparse, os, subprocess, sys, tempfile
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
W = os.path.join(ROOT, "work/quality")
ZIMT = ("https://github.com/google/zimtohrli", "3cd63cae0a8a3b533cbdb4ac3562caa64b908710")
RATE = 44100
NAMES = ("2f", "worst", "nmr", "visqol", "zimt")


def sh(cmd, **k):
    r = subprocess.run(cmd, capture_output=True, **k)
    if r.returncode:
        sys.exit(f"failed: {' '.join(cmd)}\n{r.stderr.decode(errors='replace')[-2000:]}")
    return r.stdout


def build():
    src, exe = os.path.join(W, "zimtohrli"), os.path.join(W, "zimt")
    sh(["cargo", "build", "--release", "--locked", "--target-dir", W + "/target"], cwd=ROOT + "/bench/quality")
    cc = ROOT + "/bench/quality/zimt.cc"
    if not os.path.exists(exe) or os.path.getmtime(exe) < os.path.getmtime(cc):
        print("building Zimtohrli", file=sys.stderr)
        sh(["git", "init", "-q", src])
        sh(["git", "-C", src, "fetch", "-q", "--depth", "1", *ZIMT])
        sh(["git", "-C", src, "checkout", "-q", "FETCH_HEAD"])
        sh(["git", "-C", src, "submodule", "update", "--init", "--depth", "1", "third_party/highway"])
        hwy = src + "/third_party/highway"
        sh(["g++", "-std=c++20", "-O3", "-I", src + "/cpp", "-I", hwy, cc, src + "/cpp/zimt/zimtohrli.cc",
            *(f"{hwy}/hwy/{f}.cc" for f in ("abort", "aligned_allocator", "per_target", "print", "targets")), "-o", exe])
    return W + "/target/release/quality", exe


def decode(path):
    # +skip_manual keeps the encoder delay, so every file is treated the same, with or without a LAME tag
    out = sh(["ffmpeg", "-v", "error", "-flags2", "+skip_manual", "-i", path, "-f", "f32le", "-ac", "2", "-ar", str(RATE), "-"])
    return np.frombuffer(out, "<f4").reshape(-1, 2)


def delay(ref, test, reach=8192):
    """Samples by which test is late, from the correlation on the loudest 10 s."""
    n = min(10 * RATE, len(ref))
    e = np.concatenate([[0], np.cumsum((ref ** 2).sum(1, dtype=np.float64))])
    s = int(np.argmax(e[n:] - e[:-n]))
    a, b = ref[s:s + n].sum(1), test[s:s + n + reach].sum(1)
    size = 1 << (n + reach).bit_length()
    c = np.fft.irfft(np.fft.rfft(b, size) * np.conj(np.fft.rfft(a, size)), size)[:reach]
    return int(np.argmax(c))


def write(a, path):
    sh(["ffmpeg", "-v", "error", "-y", "-f", "f32le", "-ar", str(RATE), "-ac", "2", "-i", "-",
        "-af", "aresample=48000:filter_size=128", "-f", "f32le", path], input=a.tobytes())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--at", help="passages to score, start times in seconds")
    p.add_argument("--length", type=float, default=8, help="length of a passage, in seconds (8)")
    p.add_argument("original")
    p.add_argument("encoded", nargs="+")
    o = p.parse_args()
    os.makedirs(W, exist_ok=True)
    quality, zimt = build()
    ref = decode(o.original)
    spans = [(0, len(ref))]
    if o.at:
        spans = [(int(float(s) * RATE), int((float(s) + o.length) * RATE)) for s in o.at.split(",")]
        if any(b > len(ref) for _, b in spans):
            sys.exit("a passage ends after the end of the file")
    print(f"{'':28}{'at':>6}{'kbit/s':>8}" + "".join(f"{n:>8}" for n in NAMES))
    with tempfile.TemporaryDirectory() as d:
        for i, (a, b) in enumerate(spans):
            write(ref[a:b], f"{d}/r{i}")
        for f in o.encoded:
            y = decode(f)
            late = delay(ref, y)
            kbps = os.path.getsize(f) * 8 / (len(ref) / RATE) / 1000
            rows = []
            for i, (a, b) in enumerate(spans):
                write(y[a + late:b + late], d + "/t")
                q = [float(v) for v in sh([quality, f"{d}/r{i}", d + "/t"]).split()]
                rows.append(q + [float(sh([zimt, f"{d}/r{i}", d + "/t"]))])
                show(f, f"{a // RATE // 60}:{a // RATE % 60:02}", kbps, rows[-1])
            if len(rows) > 1:
                show(f, "mean", kbps, np.mean(rows, 0))


def show(f, at, kbps, r):
    print(f"{os.path.basename(f)[-27:]:28}{at:>6}{kbps:8.1f}" + "".join(f"{v:8.{k}f}" for v, k in zip(r, (1, 1, 1, 2, 2))), flush=True)


if __name__ == "__main__":
    main()

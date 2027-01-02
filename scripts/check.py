#!/usr/bin/env python3
"""check.py [--before mp3lab] audio... : compares decoder/ with FFmpeg's mp3float, sample by sample

Encodes 5 seconds of each input with LAME at the 9 sample rates of Layer III, in mono, joint and
plain stereo, at a low and a high bitrate, then patches copies into what LAME does not make:
intensity stereo and mixed blocks. With intensity stereo, FFmpeg gets the last band wrong: those
files are only checked against themselves (mono, batch sizes), scripts/check_iso.py does the rest. Needs a release build of decoder/, ffmpeg with libmp3lame to encode, and git, make and a C compiler:
the reference is the FFmpeg of FFMPEG_COMMIT, built on the first run.
With --before, another build's output on the same files must be identical where it decodes them."""
import argparse, array, os, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
W = os.path.join(ROOT, "work", "check")
MP3LAB = os.path.join(ROOT, "decoder/target/release/mp3lab")
REF = os.path.join(W, "ffmpeg/ffmpeg")
LIMIT = 5e-6  # of full scale, or of the peak where patched files are louder
RATES = {44100: (64, 320), 48000: (64, 320), 32000: (64, 320),
         22050: (24, 160), 24000: (24, 160), 16000: (24, 160),
         11025: (16, 64), 12000: (16, 64), 8000: (8, 64)}
MODES = {"mono": ["-ac", "1"], "joint": ["-ac", "2", "-joint_stereo", "1"], "stereo": ["-ac", "2", "-joint_stereo", "0"]}


def build_reference():
    if os.path.exists(REF):
        return
    print("building FFmpeg", flush=True)
    subprocess.run([os.path.join(ROOT, "scripts/build_ffmpeg.sh"), os.path.join(ROOT, "work")], check=True)
    d = os.path.dirname(REF)
    os.makedirs(d, exist_ok=True)
    for cmd in ([os.path.join(ROOT, "work/src-stock/configure"), "--disable-everything", "--disable-autodetect",
                 "--disable-doc", "--disable-x86asm", "--disable-ffprobe", "--disable-ffplay",
                 "--enable-decoder=mp3float", "--enable-demuxer=mp3", "--enable-parser=mpegaudio",
                 "--enable-encoder=pcm_f32le", "--enable-muxer=pcm_f32le", "--enable-filter=aresample",
                 "--enable-protocol=file,pipe"], ["make", f"-j{os.cpu_count()}"]):
        subprocess.run(cmd, cwd=d, check=True, stdout=subprocess.DEVNULL)


def encode(src, i):
    files = []
    for rate, kbps in RATES.items():
        for mode, opts in MODES.items():
            for k in kbps:
                out = os.path.join(W, f"{i}-{rate}-{mode}-{k}.mp3")
                subprocess.run(["ffmpeg", "-v", "error", "-y", "-t", "5", "-i", src, "-map", "0:a", "-ar", str(rate),
                                *opts, "-c:a", "libmp3lame", "-b:a", f"{k}k", out], check=True)
                files.append(out)
    return files


def frames(d):
    """Yields (offset, length) of each Layer III frame."""
    at = 0
    if d[:3] == b"ID3":
        at = 10 + (d[6] << 21 | d[7] << 14 | d[8] << 7 | d[9])
    while at + 4 <= len(d):
        h = d[at:at + 4]
        version, kbps, rate = h[1] >> 3 & 3, h[2] >> 4, h[2] >> 2 & 3
        if h[0] != 0xff or h[1] & 0xe6 != 0xe2 or version == 1 or kbps in (0, 15) or rate == 3:
            at += 1
            continue
        lsf = version != 3
        table = (0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160) if lsf else \
                (0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320)
        hz = (44100, 48000, 32000)[rate] >> {3: 0, 2: 1, 0: 2}[version]
        n = (72000 if lsf else 144000) * table[kbps] // hz + (h[2] >> 1 & 1)
        yield at, n
        at += n


def get(d, p, n):
    return int("".join(str(d[(p + i) >> 3] >> (7 - (p + i) % 8) & 1) for i in range(n)), 2)


def granules(d, at):
    """Bit positions of the side info of each granule and channel of the frame at `at`."""
    lsf = d[at + 1] >> 3 & 3 != 3
    ch = 1 if d[at + 3] >> 6 == 3 else 2
    start = (at + 4 + (0 if d[at + 1] & 1 else 2)) * 8
    pos = start + (8 + ch if lsf else 9 + (5 if ch == 1 else 3) + 4 * ch)
    size, sfc = (63, 9) if lsf else (59, 4)
    return lsf, sfc, [pos + i * size for i in range((1 if lsf else 2) * ch)]


def no_big_values(d, pos):
    """A patch that changes the number of scale factor bits leaves garbage to the Huffman decoder.
    Without big values it stays decodable: decoders differ on what overruns."""
    for p in range(pos + 12, pos + 21):
        d[p >> 3] &= ~(0x80 >> p % 8)


def patch_intensity(d):
    d = bytearray(d)
    for at, _ in frames(d):
        if d[at + 3] >> 6 == 1:
            d[at + 3] |= 0x10
            lsf, _, pos = granules(d, at)
            if lsf:  # the right channel reads its scale factors differently
                no_big_values(d, pos[1])
    return d


def patch_mixed(d):
    """Sets mixed_block_flag on the granules with short blocks. Returns None if there is none."""
    d = bytearray(d)
    found = False
    for at, _ in frames(d):
        _, sfc, positions = granules(d, at)
        for pos in positions:
            p = pos + 12 + 9 + 8 + sfc  # window_switching_flag
            if get(d, p, 1) and get(d, p + 1, 2) == 2:
                d[(p + 3) >> 3] |= 0x80 >> (p + 3) % 8
                no_big_values(d, pos)
                found = True
    return d if found else None


def patched(files):
    out = []
    for f in files:
        d = open(f, "rb").read()
        for name, p in (("intensity", patch_intensity), ("mixed", patch_mixed)):
            if name == "intensity" and "-joint-" not in f:
                continue
            if (x := p(d)) is not None and x != d:
                path = f.removesuffix(".mp3") + f"-{name}.mp3"
                open(path, "wb").write(x)
                out.append(path)
    return out


def samples(data):
    a = array.array("f")
    a.frombytes(data)
    return a


def ffmpeg(f, gapless=False):
    keep = [] if gapless else ["-flags2", "skip_manual"]  # keep the encoder delay
    return samples(subprocess.run([REF, "-v", "quiet", *keep, "-c:a", "mp3float", "-i", f,
                                   "-f", "f32le", "-c:a", "pcm_f32le", "-"], capture_output=True, check=True).stdout)


def mp3lab(exe, f, *args):
    out = os.path.join(W, "out.f32")
    if os.path.exists(out):
        os.remove(out)
    r = subprocess.run([exe, "dump", f, out, *args], capture_output=True)
    if r.returncode == 0:
        return samples(open(out, "rb").read())
    if r.returncode == 1:  # no frame it knows
        return None
    sys.exit(f"{exe} failed on {f}: {r.stderr.decode()}")


def peak(a):
    return max(1.0, max(map(abs, a), default=0.0))


def error(a, b, scale):
    if len(a) != len(b):
        return float("inf")
    return max((abs(x - y) for x, y in zip(a, b)), default=0.0) / scale


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--before", help="another build of mp3lab")
    p.add_argument("files", nargs="+")
    a = p.parse_args()
    os.makedirs(W, exist_ok=True)
    build_reference()
    files = [f for i, src in enumerate(a.files) for f in encode(src, i)]
    files += patched(files)
    failed, worst, same = [], {}, 0
    for f in files:
        name = os.path.basename(f)
        kind = name.removesuffix(".mp3").split("-")
        kind = kind[4] if len(kind) > 4 else "plain"
        ours = mp3lab(MP3LAB, f, "--no-gapless")
        ref = ours if kind == "intensity" else ffmpeg(f)
        if ours is None:
            failed.append(f"{name}: not decoded")
            continue
        e = error(ref, ours, peak(ref))
        worst[kind] = max(worst.get(kind, 0), e)
        if e > LIMIT:
            failed.append(f"{name}: {len(ours)} samples for {len(ref)}, largest error {e:.1e}")
        trimmed = mp3lab(MP3LAB, f)
        expected = trimmed if kind == "intensity" else ffmpeg(f, gapless=True)
        if (e := error(expected, trimmed, peak(ref))) > LIMIT:
            failed.append(f"{name}: gapless, {len(trimmed)} samples for {len(expected)}, largest error {e:.1e}")
        # LAME was given 5 s: that many samples come back
        channels, rate = 1 if "-mono-" in name else 2, int(name.split("-")[1])
        if len(trimmed) != 5 * rate * channels or len(mp3lab(MP3LAB, f, "--half")) // channels not in (5 * rate // 2, (5 * rate + 1) // 2):
            failed.append(f"{name}: gapless gives {len(trimmed) // channels} samples, not {5 * rate}")
        for frames_ in ("1", "3", "32"):
            if mp3lab(MP3LAB, f, frames_) != trimmed:
                failed.append(f"{name}: differs with {frames_} frames per batch")
        if "-mono-" not in name:
            mixed = array.array("f", ((x + y) * 0.5 for x, y in zip(ref[::2], ref[1::2])))
            if (e := error(mixed, mp3lab(MP3LAB, f, "--mono", "--no-gapless"), peak(ref))) > LIMIT:
                failed.append(f"{name}: --mono, largest error {e:.1e}")
        half, limited = mp3lab(MP3LAB, f, "--half"), mp3lab(MP3LAB, f, "--min-rate=16000")
        if limited != (half if rate >= 32000 else trimmed):
            failed.append(f"{name}: --min-rate=16000 gives the wrong output")
        if a.before:
            for args in ((), ("--mono",), ("--half",)):
                if (old := mp3lab(a.before, f, *args)) is not None:
                    same += 1
                    if old != mp3lab(MP3LAB, f, *args, "--no-gapless"):
                        failed.append(f"{name} {' '.join(args)}: differs from --before")
    print(f"{len(files)} files; largest error: " + ", ".join(f"{k} {v:.1e}" for k, v in worst.items()))
    if a.before:
        print(f"{same} outputs compared with --before")
    print("\n".join(failed) if failed else "all passed")
    sys.exit(bool(failed))


main()

#!/usr/bin/env python3
"""check_iso.py [mp3lab] : compares decoder/ with the reference output of the ISO test files

The files come with minimp3, at the version that scripts/gen_tables.py uses. Their samples have 16
bits, so the largest error is about 1/32768. l3-test45 and l3-test46 are the ones with intensity stereo.
Left out: files that change between mono and stereo, free format, and damaged ones."""
import array, os, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VECTORS = os.path.join(ROOT, "work", "minimp3-tables", "vectors")
MP3LAB = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "decoder/target/release/mp3lab")
LIMIT = 3.2e-5
# samples that the reference output leaves out at the start
FILES = {"M2L3_bitrate_16_all": 0, "M2L3_bitrate_22_all": 0, "M2L3_bitrate_24_all": 0, "M2L3_compl24": 0,
         "M2L3_noise": 0, "l3-compl": 0, "l3-he_32khz": 0, "l3-he_44khz": 0, "l3-he_48khz": 0, "l3-hecommon": 0,
         "l3-si": 0, "l3-si_block": 0, "l3-si_huff": 0, "l3-sin1k0db": 4608, "l3-test45": 0, "l3-test46": 0}

if not os.path.isdir(VECTORS):
    subprocess.run([sys.executable, os.path.join(ROOT, "scripts/gen_tables.py")], check=True, stdout=subprocess.DEVNULL)
out = os.path.join(ROOT, "work", "iso.f32")
failed = 0
for name, skip in FILES.items():
    path = os.path.join(VECTORS, name)
    subprocess.run([MP3LAB, "dump", path + ".bit", out, "--no-gapless"], check=True, stdout=subprocess.DEVNULL)
    ours, ref = array.array("f"), array.array("h")
    with open(out, "rb") as f:
        ours.frombytes(f.read())
    with open(path + ".pcm", "rb") as f:
        ref.frombytes(f.read())
    del ours[:skip]
    e = max(abs(min(max(x, -1), 32767 / 32768) - y / 32768) for x, y in zip(ours, ref))
    ok = e < LIMIT and 0 <= len(ours) - len(ref) <= 2304  # some references stop before the last frames
    failed += not ok
    print(f"{name:22} {e:.1e} {'ok' if ok else f'FAILED, {len(ours)} samples for {len(ref)}'}")
sys.exit(failed > 0)

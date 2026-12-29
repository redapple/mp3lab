#!/usr/bin/env python3
"""corrupt.py out_dir count in.mp3... : damaged copies of MP3 files, for output comparison."""
import os
import random
import sys

out, count, inputs = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
os.makedirs(out, exist_ok=True)
random.seed(1)
for i in range(count):
    with open(random.choice(inputs), "rb") as f:
        data = bytearray(f.read(60000))
    rate = random.choice([2000, 500, 100, 40])
    for _ in range(len(data) // rate):
        if len(data) < 2000:
            break
        p = random.randrange(600, len(data))
        if random.random() < 0.9:
            data[p] = random.randrange(256)
        else:
            del data[p:p + random.randrange(1, 40)]
    with open(os.path.join(out, f"{i}.mp3"), "wb") as f:
        f.write(data)

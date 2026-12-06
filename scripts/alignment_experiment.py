#!/usr/bin/env python3
"""Tests whether the slowdown of the column-walking order is triggered by rows that are a
whole number of 64-byte cache lines, by padding rows in both directions:
slow sizes (n divisible by 8) padded to unaligned rows, fast sizes padded to aligned rows.

Each point is the fastest of three separate runs of the native scalar build on one P-core.
Rows are appended to results/results.csv with the label win_align_pad<P>.

    python scripts/alignment_experiment.py
"""
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parent.parent
EXE = str(ROOT / "build" / "win" / "mm_scalar.exe")
CORE = "10"
REPS = 3
# (n, paddings): n divisible by 8 first, then sizes that are not.
CASES = [(800, [0, 1, 2, 4, 8]), (1000, [0, 1, 2, 4, 8]), (1016, [0, 1, 4]),
         (850, [0, 6]), (900, [0, 4]), (950, [0, 2])]

out = ROOT / "results" / "results.csv"
for n, pads in CASES:
    for pad in pads:
        best = None
        for _ in range(REPS):
            res = subprocess.run([EXE, "--kernel", "jki", "--n", str(n), "--pad", str(pad),
                                  "--core", CORE, "--max-time", "10"],
                                 capture_output=True, text=True, check=True)
            line = res.stdout.strip().splitlines()[-1]
            if best is None or float(line.split(",")[8]) < float(best.split(",")[8]):
                best = line
        with out.open("a", newline="") as f:
            f.write(f"win_align_pad{pad},{best}\n")
        aligned = (n + pad) % 8 == 0
        print(f"jki n={n} pad={pad} row={(n + pad) * 8} B ({'whole lines' if aligned else 'not aligned'}): "
              f"{best.split(',')[8]} ns", flush=True)

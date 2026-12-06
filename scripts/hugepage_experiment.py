#!/usr/bin/env python3
"""Column-walking orders with 4 KB pages and with 2 MB transparent huge pages (Linux only).

Huge pages need Linux, so this runs the gcc build in WSL2, where a measurement can land on
either core type. To compare the two page sizes under the same conditions, the runs are
interleaved (4 KB, 2 MB, 4 KB, 2 MB, ...) and the fastest of REPS runs is kept for each.
Rows are appended to results/results.csv with the labels wsl_4k and wsl_2m.

    python scripts/hugepage_experiment.py
"""
import shlex
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXE = shlex.split("wsl -d Ubuntu-22.04 --cd /mnt/d/comp554-tiling-matmul -- ./build/mm_scalar")
SIZES = [500, 750, 800, 900, 1000, 1250, 1500, 2000]
KERNELS = ["jki", "ijk"]
REPS = 3
CONDITIONS = {"wsl_4k": [], "wsl_2m": ["--hugepages"]}


def measure(kernel: str, n: int, extra: list[str]) -> str:
    cmd = EXE + ["--kernel", kernel, "--n", str(n), "--core", "2", "--min-reps", "1",
                 "--max-reps", "1", "--min-time", "0", *extra]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return res.stdout.strip().splitlines()[-1]


out = ROOT / "results" / "results.csv"
for n in SIZES:
    for kernel in KERNELS:
        best: dict[str, str] = {}
        for _ in range(REPS):
            for label, extra in CONDITIONS.items():
                line = measure(kernel, n, extra)
                ns = float(line.split(",")[8])
                if label not in best or ns < float(best[label].split(",")[8]):
                    best[label] = line
        with out.open("a", newline="") as f:
            for label, line in best.items():
                f.write(f"{label},{line}\n")
        print(f"{kernel} n={n}: 4 KB {best['wsl_4k'].split(',')[8]} ns, "
              f"2 MB {best['wsl_2m'].split(',')[8]} ns", flush=True)

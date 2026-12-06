#!/usr/bin/env python3
"""Runs the benchmark sweeps and appends one CSV row per measured point.

Each point is a separate run of the benchmark binary, so every measurement
starts from a fresh address space. Points already present in the output file
are skipped, which makes an interrupted sweep resumable.

Examples
    python scripts/run_experiments.py --exe build/mm_scalar --label scalar --exp orders tiles tiled
    python scripts/run_experiments.py --label scalar --exp orders \
        --exe "wsl -d Ubuntu-22.04 --cd ~/comp554-tiling-matmul -- ./build/mm_scalar"
"""
import argparse
import csv
import shlex
import subprocess
import sys
import time
from pathlib import Path

SIZES = list(range(50, 751, 50)) + [1000, 1250, 1500, 2000]
ORDERS = ["ijk", "jik", "kij", "ikj", "jki", "kji"]
TILED = ["tiled_ijk", "tiled_ikj", "tiled_reg"]
TILES = [4, 8, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512]
# 1024 is included on purpose: a power-of-two row length makes column walks
# land in the same cache set, which is worth comparing against n = 1000.
TILE_SWEEP_SIZES = [1000, 1024, 2000]
FIXED_TILE = 64
# Sizes on both sides of powers of two, for the conflict-miss experiment.
POW2_SIZES = [1000, 1008, 1016, 1024, 1032, 1040, 2000, 2040, 2048, 2056]
# Sizes around the point where the column-walking orders slow down, for the TLB experiment.
TLB_SIZES = [500, 600, 700, 750, 800, 850, 900, 950, 1000, 1250, 1500, 2000]

COLUMNS = ["label", "kernel", "n", "tile", "cpu", "eff_class", "reps", "best_sec", "mean_sec",
           "ns_per_iter", "tsc_per_iter", "checksum"]


def points(exp, sizes):
    """Yields (kernel, n, tile) for one experiment."""
    if exp == "orders":
        for n in sizes:
            for k in ORDERS:
                yield k, n, 0
    elif exp == "tiles":
        for n in TILE_SWEEP_SIZES:
            for k in TILED:
                for t in TILES + [n]:
                    yield k, n, t
    elif exp == "tiled":
        for n in sizes:
            for k in TILED:
                yield k, n, FIXED_TILE
    elif exp in ("pow2", "pad"):
        for n in POW2_SIZES if exp == "pow2" else [1024, 2048]:
            yield "ijk", n, 0
            yield "jki", n, 0
            yield "tiled_ijk", n, FIXED_TILE
    elif exp == "tlb":
        for n in TLB_SIZES:
            for k in ("ijk", "jki", "kji"):
                yield k, n, 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--exe", required=True, help="benchmark command (may include a launcher prefix)")
    ap.add_argument("--label", required=True, help="build label stored with every row, e.g. scalar")
    ap.add_argument("--exp", nargs="+", required=True, choices=["orders", "tiles", "tiled", "pow2", "pad", "tlb"])
    ap.add_argument("--out", default="results/results.csv")
    ap.add_argument("--core", default="p", help="p, e, or a logical CPU number")
    ap.add_argument("--kernels", help="comma-separated subset of kernels to run")
    ap.add_argument("--max-n", type=int, help="skip matrix sizes above this")
    ap.add_argument("--max-time", type=float, default=20.0, help="seconds per point")
    args = ap.parse_args()

    cmd = shlex.split(args.exe)
    if Path(cmd[0]).exists():          # Windows does not resolve relative paths with '/'
        cmd[0] = str(Path(cmd[0]).resolve())
    keep = set(args.kernels.split(",")) if args.kernels else None
    sizes = [n for n in SIZES if not args.max_n or n <= args.max_n]

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        with out.open(newline="") as f:
            for row in csv.DictReader(f):
                done.add((row["label"], row["kernel"], int(row["n"]), int(row["tile"])))
    else:
        with out.open("w", newline="") as f:
            csv.writer(f).writerow(COLUMNS)

    todo = []
    for exp in args.exp:
        for k, n, t in points(exp, sizes):
            key = (args.label, k, n, t)
            if (keep is None or k in keep) and key not in done and key not in todo:
                todo.append(key)

    start = time.time()
    for i, (label, k, n, t) in enumerate(todo, 1):
        run = cmd + ["--kernel", k, "--n", str(n), "--core", args.core,
                     "--max-time", str(args.max_time)]
        if t:
            run += ["--tile", str(t)]
        res = subprocess.run(run, capture_output=True, text=True)
        line = res.stdout.strip().splitlines()[-1] if res.stdout.strip() else ""
        if res.returncode != 0 or line.count(",") != len(COLUMNS) - 2:
            sys.exit(f"benchmark failed for {k} n={n} tile={t}: {res.stderr.strip() or line}")
        with out.open("a", newline="") as f:
            f.write(f"{label},{line}\n")
        ns = line.split(",")[8]
        print(f"[{i}/{len(todo)} {time.time() - start:6.0f}s] {label} {k:9s} n={n:<5d} "
              f"tile={t:<4d} {ns} ns/iter", flush=True)


if __name__ == "__main__":
    main()

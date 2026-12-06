#!/usr/bin/env python3
"""Reference point: an optimized BLAS (the OpenBLAS that ships with numpy) multiplying the
same double-precision matrices on one thread pinned to the same P-core as the benchmark.

Rows go to results/results.csv with label win_blas and kernel openblas_dgemm, in the same
units as the C benchmark (ns per inner-loop iteration = time / n^3).

    python scripts/blas_reference.py
"""
import ctypes
import os
import sys
import time
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"     # must be set before numpy loads OpenBLAS
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np  # noqa: E402

CORE = 10
SIZES = [250, 500, 1000, 1500, 2000]
REPS = 7

if sys.platform == "win32":
    k32 = ctypes.windll.kernel32
    k32.SetThreadAffinityMask(k32.GetCurrentThread(), ctypes.c_size_t(1 << CORE))
    k32.SetPriorityClass(k32.GetCurrentProcess(), 0x00000080)   # HIGH_PRIORITY_CLASS

config = np.show_config(mode="dicts")["Build Dependencies"]["blas"]
print(f"numpy {np.__version__}, BLAS: {config.get('name')} {config.get('version')}")

out = Path(__file__).resolve().parent.parent / "results" / "results.csv"
rng = np.random.default_rng(1)
for n in SIZES:
    a, b = rng.random((n, n)), rng.random((n, n))
    times = []
    for _ in range(REPS):
        t0 = time.perf_counter()
        c = a @ b
        times.append(time.perf_counter() - t0)
    best, mean = min(times), sum(times) / len(times)
    ns = best * 1e9 / n ** 3
    with out.open("a", newline="") as f:
        f.write(f"win_blas,openblas_dgemm,{n},0,{CORE},1,{REPS},{best:.9f},{mean:.9f},{ns:.4f},0,"
                f"{float(c.sum()):.10e}\n")
    print(f"n={n}: {ns:.4f} ns per inner iteration ({2 * n ** 3 / best / 1e9:.1f} GFLOP/s)", flush=True)

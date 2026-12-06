# Tiling matrix multiply

COMP/ELEC 554 (Computer Systems Architecture, Rice University, Fall 2026) course project by
Qinzhen Ma. It measures how loop order, tiling and register blocking change the speed of an
n x n double-precision matrix multiply on an Intel Core Ultra 9 275HX laptop processor, which
has performance cores (P-cores) and efficiency cores (E-cores) with different caches.

The final report is `report.pdf`.

## Results in brief

One P-core, nanoseconds per inner-loop iteration (time / n^3), n = 2000:

| Kernel | Build | ns | GFLOP/s |
|---|---|---|---|
| kji (worst loop order) | scalar | 5.406 | 0.4 |
| ikj (best loop order) | scalar | 0.586 | 3.4 |
| tiled ikj, T = 32 | scalar | 0.154 | 13.0 |
| tiled ikj, T = 512 | vectorized | 0.078 | 25.6 |
| tiled + 4 x 8 register block, T = 128 | vectorized | 0.0319 | 62.7 |
| OpenBLAS dgemm, one thread | library | 0.0299 | 66.9 |

- Loop order alone changes the time by 9.2x, close to the 8x predicted from cache misses.
- The best tile is T = 32 on a P-core (three blocks fit in the 48 KB L1) and T = 24 to 32 on
  an E-core (32 KB L1).
- The register-blocked kernel matches OpenBLAS on one core: 169x faster than kji with the
  same arithmetic.
- n = 1024 and 2048 are 3 to 5 times slower than nearby sizes (cache-set conflicts); padding
  each row by one double fixes it.
- Rejected hypotheses: the column-walking orders do not slow down because rows are a whole
  number of cache lines, and TLB misses (tested with 2 MB huge pages) are only 13 to 17% of
  their cost.
- In a WSL2 virtual machine repeated runs differed by 21% in the median; pinned natively to
  one P-core they differ by 0.3%.

## Layout

| Path | What it is |
|---|---|
| `src/mm.c` | The benchmark: six loop orders, tiled ijk, tiled ikj and a register-blocked tiled kernel. One run measures one (kernel, n, tile) point on one pinned core and prints one CSV line. |
| `scripts/build_native.py` | Builds native Windows binaries with `zig cc` into `build/win/`. |
| `build.sh` | Builds the Linux binaries with gcc (used in WSL2 for the huge-page experiment). |
| `build.bat` | MSVC build (needs the Windows SDK). |
| `scripts/check.sh` | Verifies every kernel against the reference result (Linux build). |
| `scripts/run_experiments.py` | Runs the sweeps and appends to `results/results.csv`. Resumable. |
| `scripts/alignment_experiment.py` | The row-padding test of the column-walking order. |
| `scripts/hugepage_experiment.py` | 4 KB against 2 MB pages in WSL2, interleaved, best of three. |
| `scripts/blas_reference.py` | OpenBLAS (from numpy) on one pinned thread, same units. |
| `scripts/plot.py` | Draws `figures/*.png` and prints the best tile per size. |
| `scripts/make_tiling_figures.py` | Draws the five figures of `report.pdf` from `results/results.csv` (into `report/figures/`). |
| `report.pdf` | The final report (IEEE conference format). |
| `results/results.csv` | Every measurement; the `label` column says which build, core and options. |
| `results/machine.json` | Cache sizes of the test machine. |

## Build

Native Windows build (no Visual Studio needed):

```bash
python -m venv --system-site-packages .venv
```

```bash
.venv/Scripts/python -m pip install ziglang
```

```bash
.venv/Scripts/python scripts/build_native.py
```

This produces `mm_scalar.exe` (vectorization disabled), `mm_vec.exe` (`-O3 -march=native`) and
`mm_vec_nofma.exe` (as `mm_vec`, without fused multiply-add). On Linux, `bash build.sh` builds
the same three variants with gcc.

## Run

One point, pinned to the first performance core:

```bash
build/win/mm_vec.exe --header --kernel tiled_reg --n 1000 --tile 128 --core p
```

`--core` takes `p`, `e` or a logical CPU number; `--info` prints the core classes and caches.
`--pad P` stores rows with a stride of n + P doubles, `--hugepages` (Linux only) backs the
matrices with 2 MB pages, and `--check` compares the result with the reference kernel.

The main native sweep (about an hour):

```bash
python scripts/run_experiments.py --label win_scalar --core 10 --exe build/win/mm_scalar.exe --exp orders tiles tiled pow2 tlb
```

The other labels in `results/results.csv` come from the same command with other options:
`win_scalar_pad1/8/64` (`--exe "build/win/mm_scalar.exe --pad P" --exp pad`), `win_vec`
(`--exp tiles tiled` and `--exp orders --kernels ijk,ikj`), `win_vec_nofma`
(`--exp orders --kernels ijk,ikj`), `win_ecore_scalar` (`--core 14`), and `win_scalar_r2`
(a repeat). `win_align_pad*`, `wsl_4k`/`wsl_2m` and `win_blas` come from the three
experiment scripts. Labels without the `win_` prefix are the first round in WSL2, kept to
document its run-to-run variation.

## Kernels

| Kernel | Inner loop |
|---|---|
| `ijk`, `jik` | a row of A, a column of B |
| `kij`, `ikj` | a row of B, a row of C |
| `jki`, `kji` | a column of A, a column of C |
| `tiled_ijk` | T x T tiles, `ijk` inside (the structure on the lecture slide) |
| `tiled_ikj` | T x T tiles, `ikj` inside |
| `tiled_reg` | T x T tiles, each computed in 4 x 8 blocks of C held in registers |

The lecture slide's tiled listing increments `i`, `j`, `k` in its inner loops; here they are
`i1`, `j1`, `k1`, and edge tiles are clipped so n need not be a multiple of T.

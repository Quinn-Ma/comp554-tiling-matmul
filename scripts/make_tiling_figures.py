#!/usr/bin/env python3
"""Column-width figures (3.45 in, 8 pt labels) for the final Tiling report.

Usage: python scripts/make_tiling_figures.py [results.csv] [output directory]
Defaults: results/results.csv and report/figures/ in this repository.
"""
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator, NullLocator

REPO = Path(__file__).resolve().parents[1]
DATA = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO / "results" / "results.csv"
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else REPO / "report" / "figures"
BLUE, ORANGE, AQUA, VIOLET, MAGENTA, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#4a3aa7", "#e87ba4", "#555555"
MAIN = set(range(50, 751, 50)) | {1000, 1250, 1500, 2000}

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 8, "axes.linewidth": 0.6, "lines.linewidth": 1.2, "lines.markersize": 3,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "legend.fontsize": 7, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})
OUT.mkdir(parents=True, exist_ok=True)
rows = list(csv.DictReader(DATA.open()))


def series(label, kernel, tile=0, x="n", n=None, sizes=None):
    """Points of one line; tile=None keeps every tile size (for a tile sweep)."""
    return sorted((int(r[x]), float(r["ns_per_iter"])) for r in rows
                  if r["label"] == label and r["kernel"] == kernel
                  and (tile is None or int(r["tile"]) == tile)
                  and (n is None or int(r["n"]) == n) and (sizes is None or int(r["n"]) in sizes))


def log_y(ax):
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_locator(NullLocator())


OUT.mkdir(exist_ok=True)

# Fig. 2: the six loop orders.
fig, ax = plt.subplots(figsize=(3.45, 1.9))
for kernel, color, style in (("ijk", BLUE, "-"), ("jik", BLUE, "--"), ("kij", ORANGE, "-"),
                             ("ikj", ORANGE, "--"), ("jki", AQUA, "-"), ("kji", AQUA, "--")):
    xs, ys = zip(*series("win_scalar", kernel, sizes=MAIN))
    ax.plot(xs, ys, style, color=color, marker="o" if style == "-" else "s",
            markerfacecolor=color if style == "-" else "white", label=kernel)
for n_cache, name in ((362, "L2"), (1254, "L3")):
    ax.axvline(n_cache, color="#bbbbbb", linewidth=0.6, zorder=0)
    ax.text(n_cache + 15, 5.3, name, fontsize=7, color=GRAY)
ax.set_xlabel("Matrix size n")
ax.set_ylabel("Time per inner iteration (ns)")
ax.set_xlim(0, 2050)
ax.set_ylim(0, 5.8)
ax.legend(ncols=3, loc="center left", bbox_to_anchor=(0.02, 0.6), handlelength=2.2, columnspacing=1.0)
fig.savefig(OUT / "t1_orders.png")
plt.close(fig)

# Fig. 3: tile size at n = 2000 on a P-core and an E-core.
fig, ax = plt.subplots(figsize=(3.45, 1.95))
for label, kernel, color, style, name in (
        ("win_scalar", "tiled_ijk", BLUE, "-", "P-core, ijk in tile"),
        ("win_scalar", "tiled_ikj", ORANGE, "-", "P-core, ikj in tile"),
        ("win_ecore_scalar", "tiled_ijk", BLUE, "--", "E-core, ijk in tile"),
        ("win_ecore_scalar", "tiled_ikj", ORANGE, "--", "E-core, ikj in tile")):
    xs, ys = zip(*[p for p in series(label, kernel, tile=None, n=2000, x="tile") if p[0] <= 512])
    ax.plot(xs, ys, style, color=color, marker="o", markerfacecolor=color if style == "-" else "white",
            label=name)
for t in (45, 36):
    ax.axvline(t, color="#bbbbbb", linewidth=0.6, zorder=0)
ax.text(47, 0.52, "P-core L1\nbound", fontsize=6.5, color=GRAY)
ax.text(34.5, 0.52, "E-core L1\nbound", fontsize=6.5, color=GRAY, ha="right")
ax.set_xscale("log", base=2)
ax.set_xticks([4, 8, 16, 32, 64, 128, 256, 512])
ax.set_xticklabels(["4", "8", "16", "32", "64", "128", "256", "512"])
ax.minorticks_off()
ax.set_xlabel("Tile size T (n = 2000)")
ax.set_ylabel("Time per inner iteration (ns)")
ax.set_ylim(0, 0.62)
ax.legend(ncols=2, loc="upper center", bbox_to_anchor=(0.5, 1.22), handlelength=2.2, columnspacing=1.0)
fig.savefig(OUT / "t2_tiles.png")
plt.close(fig)

# Fig. 4: the optimization ladder across matrix sizes.
fig, ax = plt.subplots(figsize=(3.45, 2.25))
ladder = [("win_scalar", "kji", 0, AQUA, "kji (worst order)"),
          ("win_scalar", "ikj", 0, ORANGE, "ikj (best order)"),
          ("win_scalar", "tiled_ikj", 64, BLUE, "tiled ikj, T = 64"),
          ("win_vec", "tiled_ikj", 64, VIOLET, "tiled ikj, vectorized"),
          ("win_vec", "tiled_reg", 64, MAGENTA, "tiled + 4 x 8 register block"),
          ("win_blas", "openblas_dgemm", 0, "#111111", "OpenBLAS dgemm")]
for label, kernel, tile, color, name in ladder:
    pts = series(label, kernel, tile=tile, sizes=MAIN | {250})
    xs, ys = zip(*[p for p in pts if p[0] >= 100])
    style = "--" if kernel == "openblas_dgemm" else "-"
    ax.plot(xs, ys, style, color=color, marker="o", label=name)
log_y(ax)
ax.set_xlabel("Matrix size n")
ax.set_ylabel("Time per inner iteration (ns)")
ax.set_xlim(0, 2050)
ax.legend(ncols=2, loc="upper center", bbox_to_anchor=(0.5, 1.27), handlelength=2.0, columnspacing=0.8)
fig.savefig(OUT / "t3_ladder.png")
plt.close(fig)
print("tiling figures written to", OUT)

# Fig. 1: run-to-run differences, virtual machine against native.
def repeat_diffs(first, second):
    base = {(r["kernel"], r["n"], r["tile"]): float(r["ns_per_iter"]) for r in rows if r["label"] == first}
    return sorted(abs(float(r["ns_per_iter"]) - base[k]) / base[k] * 100
                  for r in rows if r["label"] == second
                  for k in [(r["kernel"], r["n"], r["tile"])] if k in base)


fig, ax = plt.subplots(figsize=(3.45, 1.6))
for first, second, color, name in (("scalar", "scalar_r2", ORANGE, "WSL2 virtual machine"),
                                   ("win_scalar", "win_scalar_r2", BLUE, "native, one P-core")):
    d = repeat_diffs(first, second)
    ys = [(i + 1) / len(d) for i in range(len(d))]
    ax.step([max(x, 0.01) for x in d], ys, where="post", color=color, label=name)
ax.set_xscale("log")
ax.set_xticks([0.01, 0.1, 1, 10, 100])
ax.set_xticklabels(["0.01", "0.1", "1", "10", "100"])
ax.minorticks_off()
ax.set_xlabel("Difference between two runs of the same point (%)")
ax.set_ylabel("Share of points")
ax.set_ylim(0, 1.02)
ax.legend(loc="upper left")
fig.savefig(OUT / "t4_repeat.png")
plt.close(fig)

# Fig. 5: matrix sizes around 1024 and 2048.
fig, axes = plt.subplots(1, 2, figsize=(3.45, 1.8), sharey=True)
for ax, (lo, hi, p2) in zip(axes, ((990, 1050, 1024), (1990, 2066, 2048))):
    for kernel, tile, color, name in (("jki", 0, AQUA, "jki"), ("ijk", 0, BLUE, "ijk"),
                                      ("tiled_ijk", 64, ORANGE, "tiled ijk, T = 64")):
        xs, ys = zip(*[p for p in series("win_scalar", kernel, tile=tile) if lo <= p[0] <= hi])
        ax.plot(xs, ys, color=color, marker="o", label=name)
    ax.axvline(p2, color="#bbbbbb", linewidth=0.6, zorder=0)
    log_y(ax)
    ax.set_xlabel(f"Matrix size n (near {p2})")
axes[0].set_ylabel("Time per inner iteration (ns)")
axes[0].legend(loc="upper center", bbox_to_anchor=(1.05, 1.3), ncols=3, handlelength=1.8, columnspacing=0.8)
fig.savefig(OUT / "t5_pow2.png")
plt.close(fig)
print("figures 4 and 5 written")

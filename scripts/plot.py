#!/usr/bin/env python3
"""Draws the figures from results/results.csv into figures/ and prints a summary table.

    python scripts/plot.py [--results results/results.csv] [--machine results/machine.json]
"""
import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator, NullLocator

# Chart chrome and the first three categorical slots (validated all-pairs for CVD).
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"

# The size grid of the main sweep; the later experiments add sizes the figures 1 and 3
# leave out (powers of two, TLB sizes).
MAIN_SIZES = set(range(50, 751, 50)) | {1000, 1250, 1500, 2000}

BUILD_NAMES = {"scalar": "scalar build (inner loops not vectorized)",
               "vec": "vectorized build (-O3 -march=native)",
               "ecore_scalar": "scalar build on an efficiency core"}
ROW_NAMES = {"scalar": "P-core, scalar", "vec": "P-core, vectorized", "ecore_scalar": "E-core, scalar"}
# Labels in results.csv are PREFIX + build name; "win_" selects the native Windows runs.
PREFIX = "win_"


def L(name):
    return PREFIX + name


def style():
    plt.rcParams.update({
        "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 9,
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "y", "axes.axisbelow": True,
        "grid.color": GRID, "grid.linewidth": 0.6,
        "xtick.color": AXIS, "ytick.color": AXIS,
        "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
        "axes.labelcolor": INK2, "text.color": INK, "axes.titlecolor": INK,
        "axes.titlesize": 9.5, "axes.titleweight": "semibold", "axes.titlelocation": "left",
        "legend.frameon": False, "legend.fontsize": 8.5,
        "lines.linewidth": 2, "lines.solid_capstyle": "round", "lines.markersize": 5.5,
        "savefig.dpi": 200,
    })


def load(path):
    rows = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            rows.append({"label": r["label"], "kernel": r["kernel"], "n": int(r["n"]),
                         "tile": int(r["tile"]), "ns": float(r["ns_per_iter"])})
    return rows


def series(rows, label, kernel, tile=None, n=None, x="n", sizes=None):
    """Sorted (x, ns) points for one line."""
    pts = [(r[x], r["ns"]) for r in rows
           if r["label"] == label and r["kernel"] == kernel
           and (tile is None or r["tile"] == tile) and (n is None or r["n"] == n)
           and (sizes is None or r["n"] in sizes)]
    return sorted(pts)


def draw(ax, pts, color, dashed=False, marker="o", label=None):
    xs, ys = zip(*pts)
    ax.plot(xs, ys, color=color, linestyle=(0, (4, 2)) if dashed else "-", marker=marker,
            markerfacecolor=SURFACE if dashed else color, markeredgecolor=color if dashed else SURFACE,
            markeredgewidth=1.2, label=label)


def end_label(ax, pts, text, dy=0):
    x, y = pts[-1]
    ax.annotate(text, (x, y), xytext=(8, dy), textcoords="offset points", va="center",
                color=INK2, fontsize=8.5)


def vline(ax, x, text):
    ax.axvline(x, color=AXIS, linewidth=0.8, zorder=0)
    ax.annotate(text, (x, 1.0), xycoords=("data", "axes fraction"), xytext=(3, -2),
                textcoords="offset points", va="top", color=MUTED, fontsize=8)


def header(fig, title, *subtitles):
    """Title and subtitle lines at fixed distances from the top; returns the free top fraction."""
    h = fig.get_figheight()
    fig.text(0.012, 1 - 0.10 / h, title, fontsize=12, fontweight="semibold", va="top")
    for i, line in enumerate(subtitles):
        fig.text(0.012, 1 - (0.36 + 0.19 * i) / h, line, fontsize=8.5, color=INK2, va="top")
    return 1 - (0.42 + 0.19 * len(subtitles)) / h


def fig_loop_orders(rows, machine, out):
    """Six loop orders against matrix size, in the style of the CS:APP figure."""
    label = L("scalar")
    groups = [("ijk", "jik", BLUE), ("kij", "ikj", ORANGE), ("jki", "kji", AQUA)]
    if not series(rows, label, "ijk"):
        return
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    ymax = max(r["ns"] for r in rows
               if r["label"] == label and r["tile"] == 0 and r["n"] in MAIN_SIZES)
    for first, second, color in groups:
        p1, p2 = series(rows, label, first, sizes=MAIN_SIZES), series(rows, label, second, sizes=MAIN_SIZES)
        draw(ax, p1, color, label=first)
        draw(ax, p2, color, dashed=True, marker="s", label=second)
        # End labels closer than a text line would overlap, so the pair shares one.
        if abs(p1[-1][1] - p2[-1][1]) < 0.05 * ymax:
            end_label(ax, [(p1[-1][0], (p1[-1][1] + p2[-1][1]) / 2)], f"{first}, {second}")
        else:
            end_label(ax, p1, first)
            end_label(ax, p2, second)
    # Sizes at which the three n x n double matrices stop fitting in each cache level.
    for name, kb in (("L2", machine["l2_kb"]), ("L3", machine["l3_kb"])):
        vline(ax, math.sqrt(kb * 1024 / 24), name)
    xmax = max(x for x, _ in series(rows, label, "ijk", sizes=MAIN_SIZES))
    ax.set_xlim(0, xmax * 1.13)
    ax.set_ylim(0, None)
    ax.set_xlabel("matrix size n")
    ax.set_ylabel("ns per inner-loop iteration")
    ax.legend(ncols=3, loc="upper left", bbox_to_anchor=(0.0, 0.9), columnspacing=1.4,
              handlelength=3.2)
    top = header(fig, "Loop order decides how matrix multiply scales",
                 f"{BUILD_NAMES['scalar']} · {machine['cpu']}",
                 "vertical lines: n at which the three matrices together outgrow L2 and L3")
    fig.tight_layout(rect=(0, 0, 1, top))
    fig.savefig(out / "fig1_loop_orders.png")
    plt.close(fig)


def fig_tile_size(rows, machine, out):
    """Time against tile size, one panel per matrix size, one row per build."""
    builds = [b for b in BUILD_NAMES if any(r["label"] == L(b) and r["kernel"] == "tiled_ijk"
                                            and r["tile"] != 64 for r in rows)]
    labels = [L(b) for b in builds]
    if not labels:
        return
    sizes = sorted({r["n"] for r in rows if r["label"] == labels[0] and r["kernel"] == "tiled_ijk"
                    and len(series(rows, labels[0], "tiled_ijk", n=r["n"], x="tile")) > 3})
    fig, axes = plt.subplots(len(labels), len(sizes), figsize=(3.3 * len(sizes), 2.9 * len(labels) + 0.7),
                             sharey="row", squeeze=False)
    for row, label in enumerate(labels):
        values = []
        for col, n in enumerate(sizes):
            ax = axes[row][col]
            for kernel, color, name in (("tiled_ijk", BLUE, "ijk inside each tile"),
                                        ("tiled_ikj", ORANGE, "ikj inside each tile")):
                pts = series(rows, label, kernel, n=n, x="tile")
                if pts:
                    draw(ax, pts, color, label=name)
                    values += [y for _, y in pts]
            ax.set_xscale("log", base=2)
            ax.set_xticks([4, 16, 64, 256, 1024])
            ax.set_xticklabels(["4", "16", "64", "256", "1024"])
            ax.minorticks_off()
            # Log scale: the untiled end of a line can be ten times its best tile.
            ax.set_yscale("log")
            ax.set_ylim(min(values) * 0.75, max(values) * 1.6)
            ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 3, 5)))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            ax.yaxis.set_minor_locator(NullLocator())
            # Largest tile for which three T x T double tiles still fit in the cache level.
            core = "ecore_" if builds[row].startswith("ecore") else ""
            for name, kb in (("L1d", machine[f"{core}l1d_kb"]), ("L2", machine[f"{core}l2_kb"])):
                vline(ax, math.sqrt(kb * 1024 / 24), name)
            ax.set_title(f"n = {n}")
            if row == len(labels) - 1:
                ax.set_xlabel("tile size T")
            if col == 0:
                ax.set_ylabel(f"{ROW_NAMES[builds[row]]}\nns per inner-loop iteration")
    handles, names = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, names, loc="upper right", ncols=2, handlelength=2.4,
               bbox_to_anchor=(0.995, 1 - 0.04 / fig.get_figheight()))
    top = header(fig, "Tile size sweep: where blocking pays off",
                 f"T x T tiles; the rightmost point of each line is T = n, i.e. untiled · {machine['cpu']}",
                 "vertical lines: largest T for which three T x T tiles fit in L1d and in L2 · log y-axis")
    fig.tight_layout(rect=(0, 0, 1, top))
    fig.savefig(out / "fig2_tile_size.png")
    plt.close(fig)


def fig_tiled_vs_untiled(rows, machine, out, tile=64):
    """Tiled against untiled across matrix sizes, one panel per build."""
    labels = [L(b) for b in ("scalar", "vec") if series(rows, L(b), "tiled_ijk", tile=tile)
              and series(rows, L(b), "ijk")]
    if not labels:
        return
    fig, axes = plt.subplots(1, len(labels), figsize=(5.2 * len(labels), 4.5), sharey=True,
                             squeeze=False)
    for ax, label in zip(axes[0], labels):
        sizes = {x for x, _ in series(rows, label, "ijk", sizes=MAIN_SIZES)}
        lines = [("ijk", None, BLUE, True, "ijk"), ("ikj", None, ORANGE, True, "ikj"),
                 ("tiled_ijk", tile, BLUE, False, f"tiled ijk, T={tile}"),
                 ("tiled_ikj", tile, ORANGE, False, f"tiled ikj, T={tile}")]
        for kernel, t, color, dashed, name in lines:
            # The tile sweep adds sizes (n = 1024) that the untiled lines do not have.
            pts = [p for p in series(rows, label, kernel, tile=t) if p[0] in sizes]
            if pts:
                draw(ax, pts, color, dashed=dashed, marker="s" if dashed else "o", label=name)
        xmax = max(sizes)
        for name, kb in (("L2", machine["l2_kb"]), ("L3", machine["l3_kb"])):
            vline(ax, math.sqrt(kb * 1024 / 24), name)
        ax.set_xlim(0, xmax * 1.03)
        ax.set_ylim(0, None)
        ax.set_xlabel("matrix size n")
        ax.set_title(BUILD_NAMES[label[len(PREFIX):]])
    axes[0][0].set_ylabel("ns per inner-loop iteration")
    axes[0][0].legend(loc="upper left", bbox_to_anchor=(0.0, 0.92), ncols=2, handlelength=3.2)
    top = header(fig, "Tiling keeps the cost per iteration flat as matrices outgrow the caches",
                 f"dashed = untiled, solid = tiled with T = {tile} · {machine['cpu']}",
                 "vertical lines: n at which the three matrices together outgrow L2 and L3")
    fig.tight_layout(rect=(0, 0, 1, top))
    fig.savefig(out / "fig3_tiled_vs_untiled.png")
    plt.close(fig)


def _log_axis(ax):
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_locator(NullLocator())


def fig_pow2_padding(rows, machine, out, tile=64):
    """Power-of-two sizes and the effect of padding each row."""
    if not series(rows, L("scalar"), "ijk", n=1024):
        return
    kernels = [("ijk", 0, BLUE, "ijk"), ("jki", 0, AQUA, "jki"),
               ("tiled_ijk", tile, ORANGE, f"tiled ijk, T={tile}")]
    pads = [0, 1, 8, 64]
    fig, axes = plt.subplots(2, 2, figsize=(9.6, 6.6), sharey=True)
    for col, (lo, hi, p2) in enumerate(((990, 1050, 1024), (1990, 2066, 2048))):
        ax = axes[0][col]
        for kernel, t, color, name in kernels:
            pts = [p for p in series(rows, L("scalar"), kernel, tile=t or None) if lo <= p[0] <= hi]
            if pts:
                draw(ax, pts, color, label=name)
        vline(ax, p2, "")
        _log_axis(ax)
        ax.set_title(f"Matrix sizes around {p2}, unpadded rows")
        ax.set_xlabel("matrix size n")
        ax = axes[1][col]
        for kernel, t, color, name in kernels:
            pts = []
            for i, pad in enumerate(pads):
                label = L("scalar") if pad == 0 else L(f"scalar_pad{pad}")
                found = series(rows, label, kernel, tile=t or None, n=p2)
                if found:
                    pts.append((i, found[0][1]))
            if pts:
                draw(ax, pts, color, label=name)
        ax.set_xticks(range(len(pads)))
        ax.set_xticklabels([str(p) for p in pads])
        ax.set_xlim(-0.3, len(pads) - 0.7)
        _log_axis(ax)
        ax.set_title(f"n = {p2}, each row padded")
        ax.set_xlabel("padding per row (doubles; 8 doubles = one 64-byte line)")
    for row in axes:
        row[0].set_ylabel("ns per inner-loop iteration")
    handles, names = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, names, loc="upper right", ncols=3, handlelength=2.4,
               bbox_to_anchor=(0.995, 1 - 0.04 / fig.get_figheight()))
    top = header(fig, "Powers of two: a size or padding change of one cache line",
                 f"scalar build, log y-axis · {machine['cpu']}")
    fig.tight_layout(rect=(0, 0, 1, top))
    fig.savefig(out / "fig4_pow2_padding.png")
    plt.close(fig)


def fig_hugepages(rows, machine, out):
    """Column-walking orders with 4 KB pages and with 2 MB transparent huge pages."""
    if not series(rows, "wsl_2m", "jki"):
        return
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    for kernel, color in (("jki", AQUA), ("ijk", BLUE)):
        small = series(rows, "wsl_4k", kernel)
        large = series(rows, "wsl_2m", kernel)
        if small:
            draw(ax, small, color, label=f"{kernel}, 4 KB pages")
        if large:
            draw(ax, large, color, dashed=True, marker="s", label=f"{kernel}, 2 MB pages")
    for name, kb in (("L2", machine["l2_kb"]), ("L3", machine["l3_kb"])):
        vline(ax, math.sqrt(kb * 1024 / 24), name)
    ax.set_ylim(0, None)
    ax.set_xlabel("matrix size n")
    ax.set_ylabel("ns per inner-loop iteration")
    ax.legend(ncols=3, loc="upper left", bbox_to_anchor=(0.0, 0.92), handlelength=3.2)
    top = header(fig, "Huge pages help the column-walking order only from n = 1000 on",
                 "scalar build under Linux in WSL2, best of 3 interleaved runs; dashed = 2 MB transparent huge pages",
                 "vertical lines: n at which the three matrices together outgrow L2 and L3")
    fig.tight_layout(rect=(0, 0, 1, top))
    fig.savefig(out / "fig5_hugepages.png")
    plt.close(fig)


def summary(rows):
    """Prints the best tile per size and the speedup over the untiled orders."""
    for label in map(L, BUILD_NAMES):
        sizes = sorted({r["n"] for r in rows if r["label"] == label and r["kernel"] == "tiled_ijk"})
        for n in sizes:
            line = [f"{label:6s} n={n:<5d}"]
            for kernel in ("tiled_ijk", "tiled_ikj"):
                pts = series(rows, label, kernel, n=n, x="tile")
                if len(pts) < 4:
                    continue
                best_t, best = min(pts, key=lambda p: p[1])
                untiled = dict(pts).get(n)
                line.append(f"{kernel}: best T={best_t} {best:.3f} ns"
                            + (f", untiled {untiled:.3f} ns, speedup {untiled / best:.2f}x"
                               if untiled else ""))
            if len(line) > 1:
                print("  ".join(line))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", default="results/results.csv")
    ap.add_argument("--machine", default="results/machine.json")
    ap.add_argument("--out", default="figures")
    args = ap.parse_args()

    style()
    rows = load(args.results)
    machine = json.loads(Path(args.machine).read_text(encoding="utf-8"))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fig_loop_orders(rows, machine, out)
    fig_tile_size(rows, machine, out)
    fig_tiled_vs_untiled(rows, machine, out)
    fig_pow2_padding(rows, machine, out)
    fig_hugepages(rows, machine, out)
    summary(rows)


if __name__ == "__main__":
    main()

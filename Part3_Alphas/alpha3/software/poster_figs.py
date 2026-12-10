"""Poster figures for Alpha 3 (colors follow the poster theme).

    python poster_figs.py   -> ../figs/alpha3_skipmap.png, ../figs/alpha3_curve.png

Needs hardware/runs/baseline and hardware/runs/gl_0.01 (run_hw.py) and the result/*/stats.json files.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "..", "hardware", "runs")
FIGS = os.path.join(HERE, "..", "figs")
INK, BLUE, ORANGE, GRAY, LIGHT, MUTED = "#12263A", "#2A78D6", "#EB6834", "#B9B8B2", "#EEF5FC", "#5B6B7A"
plt.rcParams.update({"font.family": "Calibri", "font.size": 15, "text.color": INK,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED})


def nz_channels(path):
    """Number of non-zero channels per padded position (6x6) from activation_tile0.txt."""
    rows = [l.strip() for l in open(path) if not l.startswith("#")]
    return [[sum(int(rows[r * 6 + c][4 * k:4 * k + 4], 2) != 0 for k in range(8)) for c in range(6)]
            for r in range(6)]


def draw_map(ax, grid, title):
    for r in range(6):
        for c in range(6):
            pad = r in (0, 5) or c in (0, 5)
            n = grid[r][c]
            color = GRAY if pad else (ORANGE if n == 0 else BLUE)
            ax.add_patch(Rectangle((c, 5 - r), 0.92, 0.92, color=color, alpha=0.35 if pad else 1))
            if not pad:
                ax.text(c + 0.46, 5 - r + 0.46, str(n), ha="center", va="center", fontsize=15,
                        color="white", fontweight="bold")
    ax.set_xlim(-0.1, 6); ax.set_ylim(-0.1, 6); ax.set_aspect("equal"); ax.axis("off")
    ax.set_title(title, fontsize=16, fontweight="bold", color=INK, pad=6)


def skipmap():
    base = nz_channels(os.path.join(RUNS, "baseline", "img0", "activation_tile0.txt"))
    a3 = nz_channels(os.path.join(RUNS, "gl_0.01", "img0", "activation_tile0.txt"))
    nb = sum(base[r][c] == 0 for r in range(1, 5) for c in range(1, 5))
    na = sum(a3[r][c] == 0 for r in range(1, 5) for c in range(1, 5))
    fig = plt.figure(figsize=(10.2, 3.7))
    ax1 = fig.add_axes([0.0, 0.08, 0.27, 0.80])
    ax2 = fig.add_axes([0.33, 0.08, 0.27, 0.80])
    draw_map(ax1, base, f"Alpha 1+2: {nb}/16 real skipped")
    draw_map(ax2, a3, f"+ Alpha 3: {na}/16 real skipped")
    fig.text(0.295, 0.47, "→", fontsize=30, ha="center", va="center", color=MUTED)
    lx = 0.65
    items = [(BLUE, 1, "computed: n = non-zero channels (of 8)"),
             (ORANGE, 1, "all-zero real vector: skipped"),
             (GRAY, 0.35, "zero padding: skipped")]
    for i, (col, al, txt) in enumerate(items):
        y = 0.80 - i * 0.13
        fig.patches.append(Rectangle((lx, y - 0.035), 0.022, 0.06, color=col, alpha=al,
                                     transform=fig.transFigure, figure=fig))
        fig.text(lx + 0.032, y, txt, fontsize=14, va="center", color=INK)
    fig.text(lx, 0.33, "Input of features[27], test image 0.\nScattered zeros (left) cannot skip a cycle;\n"
             "the group-lasso cost turns them into\nwhole zero vectors (right).",
             fontsize=14, va="top", color=MUTED, linespacing=1.3)
    fig.savefig(os.path.join(FIGS, "alpha3_skipmap.png"), dpi=300)
    plt.close(fig)


def curve():
    pts = [("base", json.load(open(os.path.join(HERE, "result", "baseline_stats.json"))))]
    for lam in ("0.001", "0.003", "0.01", "0.03"):
        pts.append((lam, json.load(open(os.path.join(HERE, "result", f"gl_{lam}", "stats.json")))))
    acc = [p["acc"] for _, p in pts]
    zv = [100 * p["zero_vec_frac_core"] for _, p in pts]
    fig, ax = plt.subplots(figsize=(5.1, 4.6))
    ax.plot(acc, zv, color=BLUE, alpha=0.35, lw=2)
    for (lab, _), a, z in zip(pts, acc, zv):
        final = lab == "0.01"
        ax.scatter(a, z, s=260 if final else 55, marker="*" if final else "o",
                   color=ORANGE if final else BLUE, zorder=3)
        txt = "Alpha 1+2" if lab == "base" else f"λ={lab}"
        off = {"base": (8, -4), "0.001": (8, -4), "0.003": (8, -6), "0.01": (-12, 10), "0.03": (-8, -22)}[lab]
        ax.annotate(txt + (" (final)" if final else ""), (a, z), textcoords="offset points", xytext=off,
                    fontsize=14, color=ORANGE if final else INK, fontweight="bold" if final else "normal",
                    ha="right" if lab in ("0.01", "0.03") else "left")
    ax.axvline(90, color=GRAY, ls="--", lw=1.2)
    ax.text(89.9, 3, "90% target", fontsize=13, color=MUTED, ha="left")
    ax.invert_xaxis()
    ax.set_xlabel("CIFAR-10 test accuracy (%)", fontsize=15)
    ax.set_ylabel("all-zero real vectors (%)", fontsize=15)
    ax.set_title("Larger λ: more skipped vectors, lower accuracy", fontsize=15, color=INK)
    ax.set_ylim(-3, 88)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRAY)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "alpha3_curve.png"), dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(FIGS, exist_ok=True)
    skipmap()
    curve()
    print("wrote figs/alpha3_skipmap.png, figs/alpha3_curve.png")

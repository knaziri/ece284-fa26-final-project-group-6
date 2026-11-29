"""Poster figures for Alpha 1 (pipelining). Run from the repository root:

    python figs/alpha1_figs.py

Writes figs/alpha1_pipeline_stages.png, figs/alpha1_fmax.png and figs/alpha1_cost_benefit.png
(plus .svg copies). The numbers below are copied from the Quartus reports, see
hardware/Alpha1-Pipelining.md for where each one comes from.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, PathPatch, Rectangle
from matplotlib.path import Path

# ---- results (Cyclone IV GX EP4CGX150DF31I7AD, Slow 1200mV 100C, timing-closed runs) --------
STEPS = [  # (label, Fmax MHz, clock target ns)
    ("Baseline", 127.57, 8.0),
    ("+ L0 output\nregister", 130.91, 7.7),
    ("+ OFIFO input\nregister", 147.82, 7.1),
    ("+ 2-stage MAC\n(all three)", 192.83, 5.25),
]
# clock = constrained clock (MHz) the power number was computed at; p_iso = total power at 125 MHz
BASE = dict(fmax=127.57, clock=125.0, le=17325, reg=12099, p_total=619.40, p_iso=619.40, latency=51)
PIPE = dict(fmax=192.83, clock=190.48, le=17735, reg=12839, p_total=759.06, p_iso=608.82, latency=54)
OPS = 128                      # 64 MACs x (1 multiply + 1 add) per cycle
BASE_PATH_NS = (7.84, 7.80)    # baseline: L0 -> tile register, tile register -> OFIFO storage

# ---- style ----------------------------------------------------------------------------------
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e6e5e0"
BLUE, ORANGE, GRAY, LIGHT = "#2a78d6", "#eb6834", "#b9b8b2", "#f3f2ee"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 15, "text.color": INK,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "svg.fonttype": "none",
})
OUT = os.path.dirname(os.path.abspath(__file__))


def save(fig, name):
    for ext in ("png", "svg"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), dpi=300, facecolor="white",
                    bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    print("wrote", name)


def rounded_bar(ax, x0, y0, w, h, r_x, r_y, color, horizontal=False):
    """Bar that is square at the baseline and rounded at the data end."""
    k = 0.5523
    x1, y1 = x0 + w, y0 + h
    if horizontal:   # grows to the right from x0
        v = [(x0, y0), (x1 - r_x, y0), (x1 - r_x + k * r_x, y0), (x1, y0 + r_y - k * r_y), (x1, y0 + r_y),
             (x1, y1 - r_y), (x1, y1 - r_y + k * r_y), (x1 - r_x + k * r_x, y1), (x1 - r_x, y1),
             (x0, y1), (x0, y0)]
    else:            # grows up from y0
        v = [(x0, y0), (x0, y1 - r_y), (x0, y1 - r_y + k * r_y), (x0 + r_x - k * r_x, y1), (x0 + r_x, y1),
             (x1 - r_x, y1), (x1 - r_x + k * r_x, y1), (x1, y1 - r_y + k * r_y), (x1, y1 - r_y),
             (x1, y0), (x0, y0)]
    c = [Path.MOVETO, Path.LINETO, Path.CURVE4, Path.CURVE4, Path.CURVE4, Path.LINETO,
         Path.CURVE4, Path.CURVE4, Path.CURVE4, Path.LINETO, Path.CLOSEPOLY]
    ax.add_patch(PathPatch(Path(v, c), facecolor=color, edgecolor="none", zorder=3))


# ---- figure 1: where the registers go ---------------------------------------------------------
def fig_stages():
    fig, ax = plt.subplots(figsize=(13, 5.6))
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 5.6)
    ax.axis("off")
    yc = 3.55

    def block(x, w, text, h=1.5):
        ax.add_patch(FancyBboxPatch((x, yc - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.12",
                                    facecolor=LIGHT, edgecolor=GRAY, linewidth=1.2, zorder=2))
        ax.text(x + w / 2, yc, text, ha="center", va="center", fontsize=14, zorder=4)

    def reg(x, label, new, h=1.25):
        ax.add_patch(Rectangle((x - 0.11, yc - h / 2), 0.22, h, facecolor=ORANGE if new else GRAY,
                               edgecolor="none", zorder=3))
        ax.text(x, yc - h / 2 - 0.1, label, ha="center", va="top", fontsize=13,
                fontweight="bold" if new else "normal", color=INK if new else INK2, zorder=4)

    def op(x, sym):
        ax.add_patch(plt.Circle((x, yc), 0.36, facecolor="white", edgecolor=INK2, linewidth=1.5, zorder=3))
        ax.text(x, yc - 0.02, sym, ha="center", va="center", fontsize=22, zorder=4)

    def arrow(x0, x1, y0=None, y1=None):
        ax.add_patch(FancyArrowPatch((x0, yc if y0 is None else y0), (x1, yc if y1 is None else y1),
                                     arrowstyle="-|>", mutation_scale=14, color=INK2, linewidth=1.5,
                                     shrinkA=0, shrinkB=0, zorder=1))

    # MAC tile outline
    ax.add_patch(FancyBboxPatch((3.8, yc - 1.25), 5.7, 2.75, boxstyle="round,pad=0,rounding_size=0.15",
                                facecolor="white", edgecolor=GRAY, linewidth=1.2, zorder=0))
    ax.text(3.98, yc + 1.38, "MAC tile (x64)", ha="left", va="top", fontsize=13, color=INK2)

    block(0.25, 2.25, "L0 FIFO\n64:1 read mux")
    x_r1, x_ab, x_mul, x_r2, x_add, x_r3 = 3.1, 4.85, 5.95, 7.1, 8.25, 10.15
    reg(x_r1, "R1", True)
    reg(x_ab, "act, weight", False)
    op(x_mul, "×")
    reg(x_r2, "R2", True)
    op(x_add, "+")
    reg(x_r3, "R3", True)
    block(10.75, 2.0, "OFIFO\n8 x 64 words")

    arrow(2.5, x_r1 - 0.11)
    arrow(x_r1 + 0.11, x_ab - 0.11)
    arrow(x_ab + 0.11, x_mul - 0.36)
    arrow(x_mul + 0.36, x_r2 - 0.11)
    arrow(x_r2 + 0.11, x_add - 0.36)
    arrow(x_add + 0.36, x_r3 - 0.11)
    arrow(x_r3 + 0.11, 10.75)
    # psum from the tile above (existing register) into the adder
    ax.add_patch(Rectangle((x_add - 0.45, yc + 0.72), 0.9, 0.2, facecolor=GRAY, edgecolor="none", zorder=3))
    ax.text(x_add - 0.58, yc + 0.82, "psum from row above", ha="right", va="center", fontsize=12.5, color=INK2)
    arrow(x_add, x_add, yc + 0.72, yc + 0.36)

    # one-cycle spans
    def span(x0, x1, y, color):
        ax.plot([x0 + 0.06, x1 - 0.06], [y, y], color=color, linewidth=6, solid_capstyle="butt", zorder=2)

    x_l0, x_of = 1.375, 11.75
    y_b, y_a = 1.3, 0.45
    span(x_l0, x_ab, y_b, GRAY)
    span(x_ab, x_of, y_b, GRAY)
    ax.text(0.25, y_b, "Before", ha="left", va="center", fontsize=14, fontweight="bold")
    ax.text((x_l0 + x_ab) / 2, y_b + 0.16, f"{BASE_PATH_NS[0]:.2f} ns", ha="center", va="bottom", fontsize=13.5)
    ax.text((x_ab + x_of) / 2, y_b + 0.16, f"{BASE_PATH_NS[1]:.2f} ns: multiply + add + FIFO write in one cycle",
            ha="center", va="bottom", fontsize=13.5)
    for a, b in [(x_l0, x_r1), (x_r1, x_ab), (x_ab, x_r2), (x_r2, x_r3), (x_r3, x_of)]:
        span(a, b, y_a, BLUE)
    ax.text(0.25, y_a, "After", ha="left", va="center", fontsize=14, fontweight="bold")
    ax.text((x_ab + x_of) / 2, y_a + 0.16, f"every stage ≤ {1000 / PIPE['fmax']:.2f} ns", ha="center",
            va="bottom", fontsize=13.5)

    # legend
    ax.add_patch(Rectangle((0.3, 5.18), 0.2, 0.3, facecolor=ORANGE, edgecolor="none"))
    ax.text(0.62, 5.33, "new pipeline register", ha="left", va="center", fontsize=13)
    ax.add_patch(Rectangle((3.75, 5.18), 0.2, 0.3, facecolor=GRAY, edgecolor="none"))
    ax.text(4.07, 5.33, "existing register", ha="left", va="center", fontsize=13)
    save(fig, "alpha1_pipeline_stages")


# ---- figure 2: Fmax after each stage ----------------------------------------------------------
def fig_fmax():
    fig, ax = plt.subplots(figsize=(8.2, 5.4))
    w = 0.34
    for i, (label, f, _) in enumerate(STEPS):
        rounded_bar(ax, i - w / 2, 0, w, f, 0.04, 3.0, GRAY if i == 0 else BLUE)
        txt = f"{f:.1f}" if i == 0 else f"{f:.1f}\n+{(f / STEPS[0][1] - 1) * 100:.0f}%"
        ax.text(i, f + 4, txt, ha="center", va="bottom", fontsize=15, linespacing=1.15,
                fontweight="bold" if i == len(STEPS) - 1 else "normal")
    ax.set_xlim(-0.6, len(STEPS) - 0.4)
    ax.set_ylim(0, 235)
    ax.set_xticks(range(len(STEPS)))
    ax.set_xticklabels([s[0] for s in STEPS], fontsize=13.5, color=INK)
    ax.set_yticks([0, 50, 100, 150, 200])
    ax.tick_params(length=0)
    ax.yaxis.grid(True, color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.set_ylabel("Fmax (MHz)")
    ax.set_title("Fmax after each pipeline stage", loc="left", fontsize=18, fontweight="bold", pad=30)
    ax.text(0, 1.03, "Cyclone IV GX, Slow 1200mV 100C corner, 8x8 array", transform=ax.transAxes,
            fontsize=12.5, color=INK2, va="bottom")
    save(fig, "alpha1_fmax")


# ---- figure 3: what it costs, what it buys (pipelined / baseline) -----------------------------
def fig_cost_benefit():
    def gops(d):
        return OPS * d["fmax"] / 1000

    def eff(d):          # at each design's own constrained clock
        return OPS * d["clock"] / 1000 / (d["p_total"] / 1000)

    rows = [
        ("Throughput", gops(PIPE) / gops(BASE), f"{gops(BASE):.1f} → {gops(PIPE):.1f} GOPS"),
        ("Energy efficiency", eff(PIPE) / eff(BASE), f"{eff(BASE):.1f} → {eff(PIPE):.1f} GOPS/W"),
        ("Power at 125 MHz", PIPE["p_iso"] / BASE["p_iso"], f"{BASE['p_iso']:.0f} → {PIPE['p_iso']:.0f} mW"),
        ("Logic elements", PIPE["le"] / BASE["le"], f"{BASE['le']:,} → {PIPE['le']:,}"),
        ("Registers", PIPE["reg"] / BASE["reg"], f"{BASE['reg']:,} → {PIPE['reg']:,}"),
        ("Array latency", PIPE["latency"] / BASE["latency"],
         f"{BASE['latency']} → {PIPE['latency']} cycles per kernel position"),
    ]
    fig, ax = plt.subplots(figsize=(10.5, 4.9))
    h = 0.36
    for i, (name, ratio, detail) in enumerate(rows):
        y = len(rows) - 1 - i
        rounded_bar(ax, 0, y - h / 2, ratio, h, 0.022, h / 2 * 0.55, BLUE if i < 2 else GRAY, horizontal=True)
        ax.text(ratio + 0.03, y, f"×{ratio:.2f}", ha="left", va="center", fontsize=15, fontweight="bold")
        ax.text(ratio + 0.31, y, detail, ha="left", va="center", fontsize=13, color=INK2)
    ax.axvline(1.0, color=INK2, linewidth=1.2, zorder=4)
    ax.text(1.025, len(rows) - 0.45, "baseline = 1.0", ha="left", va="bottom", fontsize=12.5, color=INK2)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows][::-1], fontsize=14.5, color=INK)
    ax.set_xlim(0, 2.9)
    ax.set_ylim(-0.6, len(rows) - 0.1)
    ax.set_xticks([0, 0.5, 1.0, 1.5])
    ax.tick_params(length=0)
    ax.xaxis.grid(True, color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    ax.spines["bottom"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("pipelined / baseline", loc="left")
    ax.set_title("Pipelined vs. baseline", loc="left", fontsize=18, fontweight="bold", pad=14)
    save(fig, "alpha1_cost_benefit")


if __name__ == "__main__":
    fig_stages()
    fig_fmax()
    fig_cost_benefit()

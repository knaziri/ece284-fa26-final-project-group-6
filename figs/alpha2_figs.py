"""Poster figures for Alpha 2 (sparsity). Run from the repository root:

    python figs/alpha2_figs.py

Writes figs/alpha2_arch.png, figs/alpha2_breakdown.png and figs/alpha2_cost_benefit.png
(plus .svg copies), matching the exact visual style of figs/alpha1_figs.py.
All numbers come from bit-exact Icarus Verilog simulations on real VGG16 features[27]
weights and activations (see hardware/Alpha2-Sparsity.md).
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, PathPatch, Rectangle
from matplotlib.path import Path

# ---- measured results on real VGG16 features[27] (0 errors across all 8 tests) -------------
MAC_TOTAL   = 20736   # 9 kij x 36 nij x 64 PEs
MAC_SKIPPED = 9216    # 9 kij x 16 non-zero nij x 64 PEs (after hardware zero-vector skip)
MAC_ACTIVE  = 3142    # non-zero (a!=0 && w!=0) multiplies after PE zero-gating

# Cycle breakdown (matching core_tb.v stage counters)
STAGES = [
    ("Act XMEM→L0",     342, 183),
    ("Array Execute",   513, 333),
    ("OFIFO→PMEM",      342, 162),
    ("SFU Acc + WB",    243, 199),
    ("SFU ReLU",         64,   0),   # 0 with fused ReLU (64 with separate ReLU)
]

BASE_CYCLES_TOTAL = 2078
A2_CYCLES_SEP     = 1515
A2_CYCLES_FUSED   = 1451
BASE_DF_CYCLES    = 1504   # Act->L0 + Exec + OFIFO->PMEM + SFU Acc + SFU ReLU
A2_DF_SEP         = 941
A2_DF_FUSED       = 877

BASE_SRAM = 792            # 324 XMEM act rd + 324 PMEM wr + 144 SFU PMEM rd
A2_SRAM   = 408            # 164 XMEM act rd + 144 PMEM wr + 100 SFU PMEM rd

# VCD switching activity across all 64 MAC tiles
BASE_MUL_IN  = 14306       # 11976 (a) + 2330 (b)
A2_MUL_IN    = 7216        # 4886 (a_iso) + 2330 (b_s stationary)
A1_PQ_TOG    = 24018       # Alpha 1 product register p_q toggles
A12_PQ_TOG   = 7774        # Alpha 1 + Alpha 2 gated p_q toggles
BASE_MAC_OUT = 77764
A2_MAC_OUT   = 45740

# Wall-clock time combining Alpha 1 Fmax (192.83 MHz) vs Baseline (127.57 MHz)
BASE_US = BASE_CYCLES_TOTAL / 127.57   # 16.29 us
A1_US   = BASE_CYCLES_TOTAL / 192.83   # 10.78 us
A12_US  = A2_CYCLES_FUSED   / 192.83   #  7.52 us

# ---- style (identical to figs/alpha1_figs.py) ----------------------------------------------
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e6e5e0"
BLUE, ORANGE, GRAY, LIGHT = "#2a78d6", "#eb6834", "#b9b8b2", "#f3f2ee"
TEAL = "#1f9d8b"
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
    if w <= 0 or h <= 0:
        return
    r_x = min(r_x, w * 0.48)
    r_y = min(r_y, h * 0.48)
    k = 0.5523
    x1, y1 = x0 + w, y0 + h
    if horizontal:
        v = [(x0, y0), (x1 - r_x, y0), (x1 - r_x + k * r_x, y0), (x1, y0 + r_y - k * r_y), (x1, y0 + r_y),
             (x1, y1 - r_y), (x1, y1 - r_y + k * r_y), (x1 - r_x + k * r_x, y1), (x1 - r_x, y1),
             (x0, y1), (x0, y0)]
    else:
        v = [(x0, y0), (x0, y1 - r_y), (x0, y1 - r_y + k * r_y), (x0 + r_x - k * r_x, y1), (x0 + r_x, y1),
             (x1 - r_x, y1), (x1 - r_x + k * r_x, y1), (x1, y1 - r_y + k * r_y), (x1, y1 - r_y),
             (x1, y0), (x0, y0)]
    c = [Path.MOVETO, Path.LINETO, Path.CURVE4, Path.CURVE4, Path.CURVE4, Path.LINETO,
         Path.CURVE4, Path.CURVE4, Path.CURVE4, Path.LINETO, Path.CLOSEPOLY]
    ax.add_patch(PathPatch(Path(v, c), facecolor=color, edgecolor="none", zorder=3))


# ---- figure 1: two-level sparsity architecture diagram --------------------------------------
def fig_arch():
    fig, ax = plt.subplots(figsize=(13.2, 5.8))
    ax.set_xlim(0, 13.2)
    ax.set_ylim(0, 5.8)
    ax.axis("off")
    yc = 3.65

    def block(x, w, text, h=1.45, fc=LIGHT, ec=GRAY, fw="normal", tc=INK, fs=13):
        ax.add_patch(FancyBboxPatch((x, yc - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.12",
                                    facecolor=fc, edgecolor=ec, linewidth=1.4, zorder=2))
        ax.text(x + w / 2, yc, text, ha="center", va="center", fontsize=fs, fontweight=fw, color=tc, zorder=4)

    def arrow(x0, x1, y0=None, y1=None, color=INK2, lw=1.5):
        ax.add_patch(FancyArrowPatch((x0, yc if y0 is None else y0), (x1, yc if y1 is None else y1),
                                     arrowstyle="-|>", mutation_scale=14, color=color, linewidth=lw,
                                     shrinkA=0, shrinkB=0, zorder=2))

    # Left: Level 2 (Vector-level Zero-Skipping)
    ax.add_patch(FancyBboxPatch((0.15, yc - 1.32), 4.75, 2.85, boxstyle="round,pad=0,rounding_size=0.15",
                                facecolor="white", edgecolor=ORANGE, linewidth=1.4, linestyle="--", zorder=0))
    ax.text(0.30, yc + 1.40, "Level 2 · Zero-Vector Skip (corelet.v)", ha="left", va="top",
            fontsize=11.5, fontweight="bold", color=ORANGE)

    block(0.35, 1.35, "XMEM\n36 act", h=1.35)
    block(2.05, 1.55, "Zero Det.\n& 64b Map", h=1.35, fc="#fff3ed", ec=ORANGE, fw="bold", fs=12.5)
    block(3.92, 0.85, "L0\nFIFO", h=1.35, fs=12.5)
    arrow(1.70, 2.05)
    arrow(3.60, 3.92)
    ax.text(2.82, yc - 0.85, "skips 20/36 (55.6%)\nall-zero vectors", ha="center", va="top",
            fontsize=11.5, color=ORANGE, fontweight="bold")

    # Right: Level 1 (PE-level Zero-Gating)
    ax.add_patch(FancyBboxPatch((5.25, yc - 1.32), 6.25, 2.85, boxstyle="round,pad=0,rounding_size=0.15",
                                facecolor="white", edgecolor=BLUE, linewidth=1.4, zorder=0))
    ax.text(5.45, yc + 1.40, "Level 1 · Zero-Gated MAC Tile (x64, mac_tile.v)", ha="left", va="top",
            fontsize=12.5, fontweight="bold", color=BLUE)

    # Inside MAC tile: a_q -> zero gate -> x -> gated p_q -> +/bypass -> out_s
    x_aq, x_iso, x_mul, x_pq, x_add, x_mux = 5.65, 6.65, 7.65, 8.65, 9.65, 10.75

    # a_q register
    ax.add_patch(Rectangle((x_aq - 0.12, yc - 0.55), 0.24, 1.1, facecolor=GRAY, edgecolor="none", zorder=3))
    ax.text(x_aq, yc - 0.65, "a_q", ha="center", va="top", fontsize=12, color=INK2)

    # a_iso gate box (orange)
    ax.add_patch(FancyBboxPatch((x_iso - 0.42, yc - 0.45), 0.84, 0.90, boxstyle="round,pad=0,rounding_size=0.10",
                                facecolor="#fff3ed", edgecolor=ORANGE, linewidth=1.4, zorder=3))
    ax.text(x_iso, yc, "a_iso\ngate", ha="center", va="center", fontsize=11.5, fontweight="bold", color=INK, zorder=4)

    # Multiplier
    ax.add_patch(plt.Circle((x_mul, yc), 0.34, facecolor="white", edgecolor=INK2, linewidth=1.5, zorder=3))
    ax.text(x_mul, yc - 0.02, "×", ha="center", va="center", fontsize=20, zorder=4)
    # Stationary weight b_q entering multiplier from below
    ax.add_patch(Rectangle((x_mul - 0.50, yc - 1.12), 1.00, 0.28, facecolor=LIGHT, edgecolor=GRAY, lw=1.2, zorder=3))
    ax.text(x_mul, yc - 0.98, "b_q (static)", ha="center", va="center", fontsize=10.5, color=INK2, zorder=4)
    arrow(x_mul, x_mul, yc - 0.84, yc - 0.34)

    # Gated p_q register
    ax.add_patch(Rectangle((x_pq - 0.14, yc - 0.55), 0.28, 1.1, facecolor=ORANGE, edgecolor="none", zorder=3))
    ax.text(x_pq, yc - 0.65, "p_q\n(CE)", ha="center", va="top", fontsize=11.5, fontweight="bold", color=INK)

    # Adder
    ax.add_patch(plt.Circle((x_add, yc), 0.34, facecolor="white", edgecolor=INK2, linewidth=1.5, zorder=3))
    ax.text(x_add, yc - 0.02, "+", ha="center", va="center", fontsize=20, zorder=4)

    # Bypass mux
    ax.add_patch(FancyBboxPatch((x_mux - 0.38, yc - 0.45), 0.76, 0.90, boxstyle="round,pad=0,rounding_size=0.10",
                                facecolor="#fff3ed", edgecolor=ORANGE, linewidth=1.4, zorder=3))
    ax.text(x_mux, yc, "nz\nmux", ha="center", va="center", fontsize=11.5, fontweight="bold", color=INK, zorder=4)

    # psum from row above + bypass wire
    ax.add_patch(Rectangle((x_add - 0.45, yc + 0.78), 0.9, 0.20, facecolor=GRAY, edgecolor="none", zorder=3))
    ax.text(x_add - 0.55, yc + 0.88, "psum above (c_q)", ha="right", va="center", fontsize=11.5, color=INK2)
    arrow(x_add, x_add, yc + 0.78, yc + 0.34)
    # Bypass path from c_q over adder to mux
    ax.plot([x_add, x_mux], [yc + 0.60, yc + 0.60], color=ORANGE, lw=1.5, zorder=2)
    arrow(x_mux, x_mux, yc + 0.60, yc + 0.45, color=ORANGE)
    ax.text((x_add + x_mux) / 2, yc + 0.65, "bypass", ha="center", va="bottom", fontsize=10.5, color=ORANGE, fontweight="bold")

    # Main horizontal arrows
    arrow(4.77, x_aq - 0.12)
    arrow(x_aq + 0.12, x_iso - 0.42)
    arrow(x_iso + 0.42, x_mul - 0.34)
    arrow(x_mul + 0.34, x_pq - 0.14)
    arrow(x_pq + 0.14, x_add - 0.34)
    arrow(x_add + 0.34, x_mux - 0.38)

    # OFIFO + SFU block on far right
    block(11.75, 1.30, "OFIFO\n& SFU\n(-31% rd)", h=1.45, fs=12)
    arrow(x_mux + 0.38, 11.75)

    # Bottom sparsity funnel bar: 20,736 -> 9,216 -> 3,142
    bx0, bw_full = 2.15, 10.65
    y1, y2, y3 = 1.48, 0.88, 0.28
    bh = 0.34
    ax.text(0.15, y1 + bh / 2, "Vanilla", ha="left", va="center", fontsize=13.5, fontweight="bold")
    rounded_bar(ax, bx0, y1, bw_full, bh, 0.12, bh * 0.45, GRAY, horizontal=True)
    ax.text(bx0 + bw_full / 2, y1 + bh / 2, "20,736 MAC ops (100%)", ha="center", va="center",
            fontsize=12.5, fontweight="bold", color=INK, zorder=5)

    w2 = bw_full * (MAC_SKIPPED / MAC_TOTAL)
    ax.text(0.15, y2 + bh / 2, "+ Zero-Skip", ha="left", va="center", fontsize=13.5, fontweight="bold", color=ORANGE)
    rounded_bar(ax, bx0, y2, w2, bh, 0.12, bh * 0.45, ORANGE, horizontal=True)
    ax.text(bx0 + w2 + 0.18, y2 + bh / 2, "9,216 slots (-55.6% vectors skipped, -48.5% SRAM ops)",
            ha="left", va="center", fontsize=12.5, color=INK)

    w3 = bw_full * (MAC_ACTIVE / MAC_TOTAL)
    ax.text(0.15, y3 + bh / 2, "+ Zero-Gate", ha="left", va="center", fontsize=13.5, fontweight="bold", color=BLUE)
    rounded_bar(ax, bx0, y3, w3, bh, 0.12, bh * 0.45, BLUE, horizontal=True)
    ax.text(bx0 + w3 + 0.18, y3 + bh / 2, "3,142 active multiplies (-84.8% ops, -67.6% p_q toggles)",
            ha="left", va="center", fontsize=12.5, fontweight="bold", color=BLUE)

    # Legend at top
    ax.add_patch(Rectangle((0.2, 5.36), 0.22, 0.26, facecolor=ORANGE, edgecolor="none"))
    ax.text(0.52, 5.49, "new sparsity logic (zero_skip + zero_gate)", ha="left", va="center", fontsize=12.5)
    ax.add_patch(Rectangle((5.65, 5.36), 0.22, 0.26, facecolor=GRAY, edgecolor="none"))
    ax.text(5.97, 5.49, "existing register / datapath", ha="left", va="center", fontsize=12.5)

    save(fig, "alpha2_arch")


# ---- figure 2: stage-by-stage cycle breakdown (Vanilla vs Alpha 2) --------------------------
def fig_breakdown():
    fig, ax = plt.subplots(figsize=(9.2, 5.2))
    w = 0.34
    for i, (label, b_cyc, a2_cyc) in enumerate(STAGES):
        rounded_bar(ax, i - w - 0.02, 0, w, b_cyc, 0.04, 10.0, GRAY)
        rounded_bar(ax, i + 0.02, 0, w, a2_cyc, 0.04, 10.0, BLUE)
        ax.text(i - w / 2 - 0.02, b_cyc + 8, str(b_cyc), ha="center", va="bottom", fontsize=12.5, color=INK2)
        pct = 100.0 * (a2_cyc - b_cyc) / b_cyc
        txt = f"{a2_cyc}\n({pct:.0f}%)" if a2_cyc > 0 else "0\nfused"
        ax.text(i + w / 2 + 0.04, a2_cyc + 8, txt, ha="center", va="bottom",
                fontsize=12.5, fontweight="bold", color=BLUE, linespacing=1.1)

    ax.set_xlim(-0.65, len(STAGES) - 0.35)
    ax.set_ylim(0, 610)
    ax.set_xticks(range(len(STAGES)))
    ax.set_xticklabels([s[0] for s in STAGES], fontsize=13, color=INK)
    ax.set_yticks([0, 100, 200, 300, 400, 500])
    ax.tick_params(length=0)
    ax.yaxis.grid(True, color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.set_ylabel("Cycles (all 9 kij)")
    ax.set_title("Dataflow & compute cycles by stage", loc="left", fontsize=18, fontweight="bold", pad=30)
    ax.text(0, 1.03, "Real VGG16 features[27] (8×8 array, bit-exact 0 errors): 1,504 → 877 cycles (-41.7%)",
            transform=ax.transAxes, fontsize=12.5, color=INK2, va="bottom")

    # Compact legend top-right
    ax.add_patch(Rectangle((3.15, 535), 0.18, 22, facecolor=GRAY, edgecolor="none"))
    ax.text(3.38, 546, "Vanilla", va="center", fontsize=12.5, color=INK2)
    ax.add_patch(Rectangle((4.05, 535), 0.18, 22, facecolor=BLUE, edgecolor="none"))
    ax.text(4.28, 546, "Alpha 2", va="center", fontsize=12.5, color=BLUE, fontweight="bold")

    save(fig, "alpha2_breakdown")


# ---- figure 3: normalized cost/benefit (mirrors alpha1_cost_benefit.png) --------------------
def fig_cost_benefit():
    rows = [
        ("Active MAC multiplies",     MAC_ACTIVE / MAC_TOTAL,      f"{MAC_TOTAL:,} → {MAC_ACTIVE:,} (-84.8%)"),
        ("Product reg (p_q) toggles", A12_PQ_TOG / A1_PQ_TOG,      f"{A1_PQ_TOG:,} → {A12_PQ_TOG:,} (-67.6% vs A1)"),
        ("Multiplier input toggles",  A2_MUL_IN / BASE_MUL_IN,     f"{BASE_MUL_IN:,} → {A2_MUL_IN:,} (-49.6%)"),
        ("On-chip SRAM accesses",     A2_SRAM / BASE_SRAM,         f"{BASE_SRAM} → {A2_SRAM} ops (-48.5%)"),
        ("Dataflow + SFU cycles",     A2_DF_FUSED / BASE_DF_CYCLES,f"{BASE_DF_CYCLES:,} → {A2_DF_FUSED} (-41.7%, 1.71×)"),
        ("Total layer cycles",        A2_CYCLES_FUSED / BASE_CYCLES_TOTAL, f"{BASE_CYCLES_TOTAL:,} → {A2_CYCLES_FUSED:,} (-30.2%, 1.43×)"),
        ("Wall time (Alpha 1 + 2)",   A12_US / BASE_US,            f"{BASE_US:.2f} → {A12_US:.2f} µs (2.17× faster)"),
    ]
    fig, ax = plt.subplots(figsize=(10.8, 5.4))
    h = 0.38
    for i, (name, ratio, detail) in enumerate(rows):
        y = len(rows) - 1 - i
        col = ORANGE if i == len(rows) - 1 else BLUE
        rounded_bar(ax, 0, y - h / 2, ratio, h, 0.018, h / 2 * 0.55, col, horizontal=True)
        ax.text(ratio + 0.025, y, f"×{ratio:.2f}", ha="left", va="center", fontsize=14.5, fontweight="bold",
                color=col if i == len(rows) - 1 else INK)
        ax.text(1.06, y, detail, ha="left", va="center", fontsize=13, color=INK2)

    ax.axvline(1.0, color=INK2, linewidth=1.2, zorder=4)
    ax.text(1.02, len(rows) - 0.38, "baseline = 1.0 (lower is better)", ha="left", va="bottom",
            fontsize=12.5, color=INK2)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows][::-1], fontsize=14, color=INK)
    ax.set_xlim(0, 2.35)
    ax.set_ylim(-0.6, len(rows) - 0.05)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.tick_params(length=0)
    ax.xaxis.grid(True, color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    ax.spines["bottom"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Alpha 2 / baseline  (lower = greater reduction)", loc="left")
    ax.set_title("Sparsity-aware vs. baseline", loc="left", fontsize=18, fontweight="bold", pad=14)
    save(fig, "alpha2_cost_benefit")


if __name__ == "__main__":
    fig_arch()
    fig_breakdown()
    fig_cost_benefit()

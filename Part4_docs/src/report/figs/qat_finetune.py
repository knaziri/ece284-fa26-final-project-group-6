"""Report figure for Section 2: test accuracy during fine-tuning of the squeezed 4-bit VGG16.

Run from anywhere:

    python Part4_docs/src/report/figs/qat_finetune.py

Reads the training log saved in software/VGGNet_Squeezed_8x8.ipynb (section 3, the
" * Prec X%" line that validate() prints after each epoch) and writes qat_finetune.pdf
next to this script. Epochs are numbered from 1, as stored in the checkpoint.
"""
import json
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
NOTEBOOK = os.path.join(ROOT, "software", "VGGNet_Squeezed_8x8.ipynb")
OUT = os.path.join(HERE, "qat_finetune.pdf")

TARGET = 90.0
EXPECTED_BEST = (78, 92.15)    # value quoted in the report text and Part1_Vanilla/software/README.md

# ---- data -----------------------------------------------------------------------------------
nb = json.load(open(NOTEBOOK))
log = "".join("".join(o.get("text", [])) for c in nb["cells"] if c["cell_type"] == "code"
              for o in c.get("outputs", []))
acc = [float(x) for x in re.findall(r" \* Prec ([\d.]+)%", log)]
assert len(acc) > 50, f"training log not found in {NOTEBOOK}"
epochs = list(range(1, len(acc) + 1))
best = max(acc)
best_epoch = epochs[acc.index(best)]
assert (best_epoch, best) == EXPECTED_BEST, f"log says {best}% at epoch {best_epoch}"

# ---- style (palette of figs/alpha1_figs.py, sized for one ACL column) ------------------------
INK, INK2, GRID, BLUE = "#0b0b0b", "#52514e", "#e6e5e0", "#2a78d6"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Nimbus Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "text.color": INK,
    "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
})

fig, ax = plt.subplots(figsize=(3.0, 1.75))
ax.grid(axis="y", color=GRID, linewidth=0.6)
ax.set_axisbelow(True)

ax.axhline(TARGET, color=INK2, linewidth=0.8, linestyle=(0, (4, 3)))
ax.text(epochs[-1], TARGET - 0.25, "90% target", ha="right", va="top", fontsize=7, color=INK2)

ax.plot(epochs, acc, color=BLUE, linewidth=1.2, solid_capstyle="round")
ax.plot([best_epoch], [best], "o", markersize=4.5, color=BLUE, markeredgecolor="white", markeredgewidth=0.8)
ax.annotate(f"{best:.2f}% (epoch {best_epoch})", (best_epoch, best), xytext=(-6, 6),
            textcoords="offset points", ha="right", va="bottom", fontsize=7, color=INK)

ax.set_xlim(0, epochs[-1] + 1)
ax.set_ylim(84, 93.5)
ax.set_xlabel("Fine-tuning epoch")
ax.set_ylabel("Test accuracy (%)")

fig.tight_layout(pad=0.3)
fig.savefig(OUT)
print(f"wrote {OUT}: {len(acc)} epochs, best {best}% at epoch {best_epoch}, first {acc[0]}%")

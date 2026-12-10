"""Collect the lambda sweep (Python test-set stats + RTL runs) into one table and one figure.

    python summarize.py      -> prints a markdown table, writes ../figs/alpha3_tradeoff.png/.svg
"""
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "..", "hardware", "runs")
FIGS = os.path.join(HERE, "..", "figs")


def hw(tag):
    p = os.path.join(RUNS, tag, "summary.json")
    return json.load(open(p)) if os.path.exists(p) else None


rows = []
base = json.load(open(os.path.join(HERE, "result", "baseline_stats.json")))
rows.append(("baseline", 0.0, base, hw("baseline")))
for h in sorted(glob.glob(os.path.join(HERE, "result", "gl_*", "history.json")),
                key=lambda p: (json.load(open(p))["args"]["lam"], p)):
    d = json.load(open(h))
    tag = os.path.basename(os.path.dirname(h))
    # prefer the TF32-off re-evaluation (same setting as baseline_stats.json)
    sp = os.path.join(os.path.dirname(h), "stats.json")
    r = json.load(open(sp)) if os.path.exists(sp) else d["history"][-1]
    rows.append((tag, d["args"]["lam"], r, hw(tag)))

print("| model | lambda | test acc | zero real vectors | nz/16 | active MACs (test avg) "
      "| RTL cycles | RTL SRAM ops | RTL pass |")
print("|---|---|---|---|---|---|---|---|---|")
for tag, lam, r, h in rows:
    m = h["mean"] if h else None
    ok = ("all" if all(x["pass"] for x in h["results"]) else "FAIL") if h else "-"
    print(f"| {tag} | {lam:g} | {r['acc']:.2f}% | {100 * r['zero_vec_frac_core']:.1f}% "
          f"| {r['nz_count_mean']:.2f} | {r['active_macs_mean']:.0f} "
          f"| {m['total_cycles']:.0f} | {m['sram_ops']:.0f} | {ok} |" if m else
          f"| {tag} | {lam:g} | {r['acc']:.2f}% | {100 * r['zero_vec_frac_core']:.1f}% "
          f"| {r['nz_count_mean']:.2f} | {r['active_macs_mean']:.0f} | - | - | - |")

os.makedirs(FIGS, exist_ok=True)
fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
acc = [r["acc"] for _, _, r, _ in rows]
zv = [100 * r["zero_vec_frac_core"] for _, _, r, _ in rows]
mac = [r["active_macs_mean"] for _, _, r, _ in rows]
FINAL_LAM = 1e-2   # largest λ that keeps accuracy above 90%: the reported Alpha 3 model
labels = ["base"] + [f"λ={lam:g}" + ("\n(final)" if lam == FINAL_LAM else "") for _, lam, _, _ in rows[1:]]
final = [lam == FINAL_LAM for _, lam, _, _ in rows]
ax[0].plot(acc, zv, color="#2a6fdb", alpha=0.4)
for a, y, l, e in zip(acc, zv, labels, final):
    ax[0].scatter(a, y, color="#d62728" if e else "#2a6fdb", marker="*" if e else "o", s=110 if e else 30, zorder=3)
    ax[0].annotate(l.replace("\n", " "), (a, y), textcoords="offset points",
                   xytext=(-62, 4) if e else (4, 4), fontsize=8, color="#d62728" if e else "black")
ax[0].axvline(90, color="gray", ls="--", lw=0.8)
ax[0].set_xlabel("CIFAR-10 test accuracy (%)")
ax[0].set_ylabel("all-zero real vectors (%)")
ax[0].set_title("Skippable vectors vs. accuracy")
ax[0].invert_xaxis()
ax[1].bar(labels, mac, color=["#d62728" if e else "#e07b39" for e in final])
ax[1].tick_params(axis="x", labelsize=7)
ax[1].set_ylabel("active MACs / image (test avg)")
ax[1].set_title("Remaining MAC work")
for s in ("top", "right"):
    ax[0].spines[s].set_visible(False); ax[1].spines[s].set_visible(False)
fig.tight_layout()
for ext in ("png", "svg"):
    fig.savefig(os.path.join(FIGS, f"alpha3_tradeoff.{ext}"), dpi=200)
print("wrote figs/alpha3_tradeoff.png/.svg")

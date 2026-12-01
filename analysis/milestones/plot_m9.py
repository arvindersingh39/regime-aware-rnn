"""Redraw the M9 figure from analysis/m9_draft_grid_sp500.json (written by verify_m9.py); no training."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
res = json.loads((HERE / "m9_draft_grid_sp500.json").read_text())
scores, grid = res["scores"], res["grid"]
INK, MUTED, GRID, LINE, RED, GREY, LIGHT = "#1f2328", "#59636e", "#d8dee4", "#2f4f6f", "#b2283b", "#9aa4ae", "#7aa6c2"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlesize": 9.5})
SPLITS = ("train", "val", "test")
SPLIT_NAMES = ["Training\n1982–2014", "Validation\n2015–2023", "Test\n2024–2025"]

fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2), layout="constrained")

# (a) stage 1 by configuration
ax = axes[0, 0]
reg = [g for g in grid if g["model"] == "regime"]
cfg = [f"n_h={g['n_h']}, τ={g['tau']}" for g in reg]
y = np.arange(len(reg))
l1 = [float(g["best_val_stage1"]) for g in reg]
ax.scatter(l1, y, color=LINE, s=40, zorder=3)
for v, yy, g in zip(l1, y, reg):
    ax.text(v + 0.0006, yy, f"{v:.4f}  ({g['epochs_stage1']} epochs)", va="center", fontsize=7.5)
base = scores["val"]["regime log loss, KNS forecast"]
ax.axvline(base, color=GREY, linewidth=1.2, linestyle="--")
ax.text(base, len(reg) - 0.45, f"KNS forecast {base:.3f}", ha="right", va="center", fontsize=7.5, color=MUTED)
ax.set_yticks(y, cfg)
ax.set_ylim(-0.6, len(reg) - 0.2)
ax.set_xlim(0.368, 0.395)
ax.set_xlabel("Best validation regime log loss L1 (lower is better)")
ax.set_title("(a) Stage 1 (goal 1) for each draft configuration")
ax.grid(axis="x", color=GRID, linewidth=0.6)

# (b) stage 2 / vanilla by configuration
ax = axes[0, 1]
van = [g for g in grid if g["model"] == "vanilla"]
l2r = [float(g["best_val_stage2"]) for g in reg]
l2v = [float(g["best_val_stage2"]) for g in van]
ax.scatter(l2r, y + 0.12, color=LINE, s=40, zorder=3, label="Regime-aware RNN (stage 2)")
ax.scatter(l2v, y - 0.12, color=LIGHT, s=40, zorder=3, marker="D", label="Vanilla RNN")
zero = scores["val"]["RMSE zero"] ** 2
ax.axvline(zero, color=GREY, linewidth=1.2, linestyle="--")
ax.text(zero, len(reg) - 0.45, f"zero forecast {zero:.3f}", ha="right", va="center", fontsize=7.5, color=MUTED)
best = int(np.argmin(l2r))
ax.annotate("chosen", (l2r[best], best + 0.12), xytext=(l2r[best] - 0.008, best + 0.45), fontsize=7.5,
            color=LINE, arrowprops=dict(arrowstyle="-", color=LINE, linewidth=0.8))
ax.set_yticks(y, cfg)
ax.set_ylim(-0.6, len(reg) - 0.2)
ax.set_xlabel("Best validation return MSE L2 (%², lower is better)")
ax.set_title("(b) Stage 2 (goal 2) and the vanilla RNN")
ax.legend(frameon=False, fontsize=7.5, loc="lower right")
ax.grid(axis="x", color=GRID, linewidth=0.6)

# (c) goal 1 on every split, all days and switch days
ax = axes[1, 0]
xs = np.arange(3)
for i, (key, colour, lab) in enumerate((("regime log loss, KNS forecast", GREY, "KNS forecast, all days"),
                                         ("regime log loss, network", LINE, "Regime-aware RNN, all days"))):
    vals = [scores[s][key] for s in SPLITS]
    ax.bar(xs + (i - 0.5) * 0.36, vals, width=0.34, color=colour, label=lab)
    for xp, v in zip(xs + (i - 0.5) * 0.36, vals):
        ax.text(xp, v + 0.004, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5)
ax.set_ylim(0, 0.5)
ax.set_xticks(xs, SPLIT_NAMES)
ax.set_ylabel("Regime log loss (lower is better)")
ax.set_title("(c) Goal 1 with the chosen configuration")
ax.legend(frameon=False, fontsize=7.5, loc="upper left", ncols=2)
sw_text = " · ".join(f"{n}: {scores[s]['switch log loss, KNS forecast']:.2f} → {scores[s]['switch log loss, network']:.2f}"
                     for n, s in zip(("train", "val", "test"), SPLITS))
ax.text(0.0, -0.3, f"Switch days only (KNS → network): {sw_text}", transform=ax.transAxes, fontsize=7.5, color=RED)
ax.grid(axis="y", color=GRID, linewidth=0.6)

# (d) goal 2: RMSE relative to zero
ax = axes[1, 1]
names = (("RMSE training mean", "#c9cfd5", "Training mean"), ("RMSE vanilla RNN", LIGHT, "Vanilla RNN"),
         ("RMSE regime-aware RNN", LINE, "Regime-aware RNN"))
for i, (key, colour, lab) in enumerate(names):
    vals = [100 * (scores[s][key] / scores[s]["RMSE zero"] - 1) for s in SPLITS]
    xp = xs + (i - 1) * 0.26
    ax.bar(xp, vals, width=0.24, color=colour, label=lab)
    for x_, v in zip(xp, vals):
        ax.text(x_, v + (0.04 if v >= 0 else -0.04), f"{v:+.2f}%", ha="center", va="bottom" if v >= 0 else "top", fontsize=7)
ax.axhline(0, color=INK, linewidth=0.9)
ax.set_ylim(-1.4, 2.1)
ax.set_xticks(xs, SPLIT_NAMES)
ax.set_ylabel("RMSE change vs. the zero forecast (%)\n(below 0 = better than predicting 0)")
ax.set_title("(d) Goal 2: next-day return forecast")
ax.legend(frameon=False, fontsize=7.5, loc="upper left", ncols=3)
ax.grid(axis="y", color=GRID, linewidth=0.6)

fig.suptitle("M9 · Two-stage training with the draft grid on the S&P 500 (n_h ∈ {8, 16}, τ ∈ {8, 16}, η = 1e-3, ≤ 30 epochs)",
             x=0.01, ha="left", fontsize=10, fontweight="bold")
fig.savefig(HERE / "figures" / "m9_draft_grid_sp500.png", dpi=150, bbox_inches="tight")
print("written")

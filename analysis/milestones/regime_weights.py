"""Regime-specific weights of the selected S&P 500 network (smoothed labels, joint stage 2).

Retrains the configuration the study selected (n_h 8, tau 8, eta 1e-3, lambda 0.1, seed 0, draft
epochs), checks that its test forecasts match results/sp500/predictions.csv, saves the weights to
results/sp500/models/joint.pt and draws figures/h_regime_weights.png.

Run from the repo root:  PYTHONPATH=src python analysis/regime_weights.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from regrnn.figures import GRID, INK, MUTED, REGIME_LINE  # noqa: E402
from regrnn.joint import DRAFT, train_stage1, train_stage2  # noqa: E402
from regrnn.study import prepare_sp500, run_network  # noqa: E402

OUT = Path("results/sp500")
NAMES = ["calm", "turbulent", "crisis"]
INPUTS = ["r_t", "r_t²", "ξ calm", "ξ turb.", "ξ crisis"]
N_H, TAU, ETA, LAM, SEED = 8, 8, 1e-3, 0.1, 0     # selected in results/sp500/report.md

prep = prepare_sp500("data/sp500_daily_returns.csv", kns_json="results/kns_sp500_params.json", log=lambda *a: None)
model_path = OUT / "models" / "joint.pt"
m1, _ = train_stage1(prep.seq("train"), prep.seq("val"), prep.K, N_H, TAU, ETA, SEED, DRAFT["max_epochs"])
model, _ = train_stage2(m1, prep.seq("train"), prep.seq("val"), TAU, ETA, LAM, DRAFT["max_epochs"], "joint")
model_path.parent.mkdir(exist_ok=True)
torch.save(model.state_dict(), model_path)

# ---- the retrained copy must reproduce the study's forecasts
from regrnn.joint import FittedModel  # noqa: E402
out = run_network(FittedModel("regime", model, N_H, TAU, ETA, LAM, "joint"), prep)
pred = pd.read_csv(OUT / "predictions.csv")
t = prep.rows["test"]
gap = np.max(np.abs(out["yhat"][t] - pred.loc[t, "forecast | Regime-aware RNN (joint stage 2)"].to_numpy()))
print(f"max |retrained - study| test forecast: {gap:.2e}")
assert gap < 1e-6, "retrained network does not match the study"

W = {k: v.detach().numpy() for k, v in model.state_dict().items()}
Whh, Wxh, b, wy, c = W["W_hh"], W["W_xh"], W["b"], W["w_y"], W["c"]
K = Whh.shape[0]

# ---- summaries per regime
rho = [max(abs(np.linalg.eigvals(Whh[j]))) for j in range(K)]
in_r = [np.linalg.norm(Wxh[j][:, :2]) for j in range(K)]
mean_w = {n: np.mean(W[n], axis=0) for n in ("W_hh", "W_xh", "b", "w_y")}
rel = {n: [np.linalg.norm(W[n][j] - mean_w[n]) / np.linalg.norm(mean_w[n]) for j in range(K)]
       for n in ("W_hh", "W_xh", "w_y")}
# implied return forecast of each regime, averaged over test days, in % per day
mu = out["mu"][t]
summary = pd.DataFrame({"regime": NAMES, "spectral_radius_W_hh": rho, "input_norm_r_r2": in_r,
                        "rel_diff_W_hh": rel["W_hh"], "rel_diff_W_xh": rel["W_xh"], "rel_diff_w_y": rel["w_y"],
                        "c": c, "mean_mu_test": mu.mean(0), "sd_mu_test": mu.std(0)})
summary.to_csv(OUT / "regime_weights_summary.csv", index=False)
print(summary.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

# ---- figure
fig = plt.figure(figsize=(13, 10.2), layout="constrained")
gs = fig.add_gridspec(4, 3, height_ratios=[1.05, 1.3, 0.5, 1.0])
lim_x, lim_h = np.abs(Wxh).max(), np.abs(Whh).max()
for j, name in enumerate(NAMES):
    ax = fig.add_subplot(gs[0, j])
    im_x = ax.imshow(Wxh[j], cmap="RdBu_r", vmin=-lim_x, vmax=lim_x, aspect="auto")
    ax.set_xticks(range(len(INPUTS)), INPUTS, fontsize=7.5)
    ax.set_yticks(range(N_H), [f"h{i + 1}" for i in range(N_H)], fontsize=7.5)
    ax.set_title(f"(h{1 + j}) {name}: input weights W_xh", color=REGIME_LINE[3][j])
    ax = fig.add_subplot(gs[1, j])
    im_h = ax.imshow(Whh[j], cmap="RdBu_r", vmin=-lim_h, vmax=lim_h, aspect="equal")
    ax.set_xticks(range(N_H), [f"h{i + 1}" for i in range(N_H)], fontsize=7.5)
    ax.set_yticks(range(N_H), [f"h{i + 1}" for i in range(N_H)], fontsize=7.5)
    ax.set_xlabel("from (yesterday's state)", fontsize=8)
    ax.set_title(f"(h{4 + j}) {name}: recurrent weights W_hh\nspectral radius {rho[j]:.2f}",
                 color=REGIME_LINE[3][j])
    ax = fig.add_subplot(gs[2, j])
    ax.imshow(wy[j][None, :], cmap="RdBu_r", vmin=-np.abs(wy).max(), vmax=np.abs(wy).max(), aspect="auto")
    for i, v in enumerate(wy[j]):
        ax.text(i, 0, f"{v:+.2f}", ha="center", va="center", fontsize=7,
                color="white" if abs(v) > 0.6 * np.abs(wy).max() else INK)
    ax.set_xticks(range(N_H), [f"h{i + 1}" for i in range(N_H)], fontsize=7.5)
    ax.set_yticks([])
    ax.set_title(f"(h{7 + j}) {name}: return head w_y   (c = {c[j]:+.3f})", color=REGIME_LINE[3][j])
fig.colorbar(im_x, ax=fig.axes[0::3][:1] + [fig.axes[3], fig.axes[6]], location="right", shrink=0.8, label="W_xh")
fig.colorbar(im_h, ax=[fig.axes[1], fig.axes[4], fig.axes[7]], location="right", shrink=0.8, label="W_hh")

ax = fig.add_subplot(gs[3, 0])
x = np.arange(3)
for k, (key, lab) in enumerate((("rel_diff_W_hh", "W_hh"), ("rel_diff_W_xh", "W_xh"), ("rel_diff_w_y", "w_y"))):
    ax.bar(x + (k - 1) * 0.26, summary[key], width=0.24, color=["#9aa4ae", "#5b8fb0", "#2f4f6f"][k], label=lab)
ax.set_xticks(x, NAMES)
ax.set_ylabel("‖W_regime − W_mean‖ / ‖W_mean‖")
ax.set_title("(h10) Distance from the average weights")
ax.legend(frameon=False, fontsize=8)
ax.grid(axis="y", color=GRID, linewidth=0.6)

ax = fig.add_subplot(gs[3, 1])
ax.bar(x, rho, color=REGIME_LINE[3])
for xi_, v in zip(x, rho):
    ax.text(xi_, v, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
ax.axhline(1, color=MUTED, linestyle="--", linewidth=0.8)
ax.set_xticks(x, NAMES)
ax.set_ylabel("spectral radius of W_hh")
ax.set_title("(h11) Recurrent strength of W_hh")
ax.grid(axis="y", color=GRID, linewidth=0.6)

ax = fig.add_subplot(gs[3, 2])
parts = ax.violinplot([mu[:, j] for j in range(K)], positions=x, showextrema=False, widths=0.7)
for body, col in zip(parts["bodies"], REGIME_LINE[3]):
    body.set_facecolor(col)
    body.set_alpha(0.55)
ax.scatter(x, mu.mean(0), color=INK, s=14, zorder=3)
ax.axhline(0, color=MUTED, linewidth=0.8)
ax.set_xticks(x, NAMES)
ax.set_ylabel("μ_j, % per day")
ax.set_title("(h12) Return forecast μ_j per regime, test")
ax.grid(axis="y", color=GRID, linewidth=0.6)
fig.suptitle("Regime-aware RNN on the S&P 500 (smoothed KNS regimes, joint stage 2): one set of weights per regime",
             x=0.01, ha="left", fontweight="bold", fontsize=10.5)
fig.savefig(OUT / "figures" / "h_regime_weights.png")
print("wrote", OUT / "figures" / "h_regime_weights.png")

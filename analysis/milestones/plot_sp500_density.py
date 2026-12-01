"""Figure (f) for the S&P 500 study: goal 2 as a density forecast.

Point forecasts of tomorrow's return are no better than zero (figure d3). This figure shows what
the regime forecasts do add: a forecast of how *large* tomorrow's move will be.

Predictive distribution of a regime model: sum_j P(regime j tomorrow) * N(m, sigma_j^2), with the
KNS regime volatilities sigma_j (fitted on training dates). Point-forecast models get one Gaussian
with their training residual variance. Writes figures/f_density.png and density_scores.csv.

Run from the repo root:  PYTHONPATH=src python analysis/plot_sp500_density.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from regrnn import evaluate as ev  # noqa: E402
from regrnn.figures import GRID, INK, LINE, MUTED  # noqa: E402  (shared style)

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "results/sp500")
m = json.loads((OUT / "metrics.json").read_text())
d = pd.read_csv(OUT / "predictions.csv", parse_dates=["index"])
tr, te = d[d.split == "train"], d[d.split == "test"]
y = te.y_next.to_numpy()
mean, sig = m["kns"]["m"], np.array(m["kns"]["sigma"])
JOINT, KNS = "Regime-aware RNN (joint stage 2)", "KNS forecast (untrained head)"


def probs(df, name):
    return df[[f"P(k=+{j}) | {name}" for j in range(3)]].to_numpy()


# ---- per-day log scores on the test split
scores = {}
for name in ["Zero", "ARMA(0, 1)", "Vanilla RNN"]:
    var = np.mean((tr.y_next - tr[f"forecast | {name}"]) ** 2)
    scores[name] = ev.gaussian_log_score(y, te[f"forecast | {name}"].to_numpy(), var)
for label, name in [("KNS forecast + KNS σ", KNS), ("Joint RNN + KNS σ", JOINT)]:
    pi = probs(te, name)
    scores[label] = ev.mixture_log_score(y, pi, np.full_like(pi, mean), sig ** 2)
reported = m["returns"]["test"][JOINT]["log_score"]

rows = []
for name, s in scores.items():
    dm = ev.diebold_mariano(-s, -scores["Zero"]) if name != "Zero" else {"stat": np.nan, "p_value": np.nan}
    dk = (ev.diebold_mariano(-s, -scores["KNS forecast + KNS σ"]) if name == "Joint RNN + KNS σ"
          else {"stat": np.nan, "p_value": np.nan})
    rows.append({"model": name, "log_score": s.mean(), "dm_vs_zero": dm["stat"], "p_vs_zero": dm["p_value"],
                 "dm_vs_kns": dk["stat"], "p_vs_kns": dk["p_value"]})
table = pd.DataFrame(rows)
table.to_csv(OUT / "density_scores.csv", index=False)
print(table.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
print(f"joint RNN with its own fitted means/variances (report): {reported:.4f}")

# ---- predictive standard deviation of the joint network
pi = probs(te, JOINT)
sd_reg = np.sqrt(pi @ sig ** 2)                     # means are equal, so the mixture sd is this
sd_const = float(np.sqrt(np.mean((tr.y_next - tr["forecast | Zero"]) ** 2)))

fig = plt.figure(figsize=(13, 7.2), layout="constrained")
gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1], width_ratios=[1.25, 1])
ax = fig.add_subplot(gs[0, :])
ax.bar(te["index"], np.abs(y), width=1.0, color="#c9cfd5", label="|realised return|")
ax.plot(te["index"], 1.96 * sd_reg, color="#b2283b", linewidth=1.3,
        label="1.96 × predicted σ, regime mixture (joint RNN probabilities)")
ax.axhline(1.96 * sd_const, color=MUTED, linestyle="--", linewidth=1.1,
           label="1.96 × σ, one constant variance (zero, ARMA, vanilla RNN)")
ax.set_ylabel("Daily return, % (absolute)")
ax.set_title("(f1) Test set: the regime forecast predicts the size of tomorrow's move")
ax.legend(frameon=False, fontsize=8, loc="upper left")
ax.grid(axis="y", color=GRID, linewidth=0.6)

ax = fig.add_subplot(gs[1, 0])
order = table.sort_values("log_score")
cols = ["#b2283b" if "σ" in n else "#c9cfd5" for n in order.model]
yy = np.arange(len(order))
ax.barh(yy, order.log_score - order.log_score.min() + 0.02, left=order.log_score.min() - 0.02, color=cols)
for v, y_, p in zip(order.log_score, yy, order.p_vs_zero):
    ax.text(v + 0.004, y_, f" {v:.3f}" + ("" if np.isnan(p) else f"  (DM vs zero p {p:.1e})" if p < 1e-3
                                         else f"  (DM vs zero p {p:.2f})"), va="center", fontsize=7.5)
ax.axvline(reported, color=LINE, linestyle=":", linewidth=1)
ax.text(reported, 0.5, " joint RNN with its own\n fitted mixture (report): " + f"{reported:.3f}",
        fontsize=7, color=LINE, va="center")
ax.set_yticks(yy, order.model, fontsize=8)
ax.set_xlim(order.log_score.min() - 0.02, order.log_score.max() + 0.13)
ax.set_xlabel("Mean log predictive density, higher is better")
ax.set_title("(f2) Goal 2 as a density forecast (test)")
ax.grid(axis="x", color=GRID, linewidth=0.6)

ax = fig.add_subplot(gs[1, 1])
bins = pd.qcut(sd_reg, 5, labels=False, duplicates="drop")
pred = [sd_reg[bins == b].mean() for b in np.unique(bins)]
real = [np.sqrt(np.mean(y[bins == b] ** 2)) for b in np.unique(bins)]
lim = max(pred + real) * 1.1
ax.plot([0, lim], [0, lim], color=GRID, linewidth=1)
ax.plot(pred, real, marker="o", color="#b2283b", label="regime mixture, 5 bins of predicted σ")
ax.scatter([sd_const], [np.sqrt(np.mean(y ** 2))], color=MUTED, marker="s", zorder=3,
           label="constant variance (one bin)")
ax.set_xlim(0, lim)
ax.set_ylim(0, lim)
ax.set_xlabel("Predicted σ (%)")
ax.set_ylabel("Realised RMS return (%)")
ax.set_title("(f3) Calibration: predicted vs realised size")
ax.legend(frameon=False, fontsize=8, loc="upper left")
fig.savefig(OUT / "figures" / "f_density.png")
print("wrote", OUT / "figures" / "f_density.png")

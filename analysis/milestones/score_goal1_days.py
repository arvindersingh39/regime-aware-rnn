"""Goal 1 in days: how often each forecast names the wrong regime, and how many days after a
regime starts the forecast switches to it.

Forecast label = most likely regime of the forecast made at row t for day t+1; KNS label = the
smoothed KNS regime of day t+1. Writes results/sp500/goal1_days.csv, goal1_episodes.csv and
figures/g_goal1_days.png.

Run from the repo root:  PYTHONPATH=src python analysis/score_goal1_days.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from regrnn import evaluate as ev  # noqa: E402
from regrnn.figures import GRID, INK, LINE, MUTED, REGIME_LINE  # noqa: E402

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "results/sp500")
NAMES = ["calm", "turbulent", "crisis"]
MODELS = {"KNS forecast (untrained head)": "KNS forecast", "Persistence": "Persistence (today's regime)",
          "Logistic regression": "Logistic regression", "Counted chain": "Counted chain",
          "Regime-aware RNN (joint stage 2)": "Regime-aware RNN (joint)",
          "Regime-aware RNN (head-only stage 2)": "Regime-aware RNN (head-only)"}

d = pd.read_csv(OUT / "predictions.csv", parse_dates=["index"])
rows, eps_rows = [], []
for split in ("val", "test"):
    s = d[d.split == split].reset_index(drop=True)
    k = s.k_next.to_numpy()
    for col, label in MODELS.items():
        pred = s[[f"P(k=+{j}) | {col}" for j in range(3)]].to_numpy().argmax(1)
        eps = ev.switch_lags(pred, k)
        row = {"split": split, "model": label, **ev.wrong_days(pred, k, 3), **ev.lag_summary(eps)}
        for j, n in enumerate(NAMES):
            sub = ev.lag_summary([e for e in eps if e["regime"] == j])
            row[f"into_{n}_episodes"], row[f"into_{n}_mean_lag"], row[f"into_{n}_missed"] = (
                sub["episodes"], sub["mean_lag"], sub["missed"])
        rows.append(row)
        for e in eps:
            eps_rows.append({"split": split, "model": label, "date": s["index"][e["start_row"]].date(),
                             "into": NAMES[e["regime"]], "from": NAMES[e["from_regime"]],
                             "length_days": e["length"], "lag_days": e["lag"]})
table = pd.DataFrame(rows)
table.to_csv(OUT / "goal1_days.csv", index=False)
pd.DataFrame(eps_rows).to_csv(OUT / "goal1_episodes.csv", index=False)

show = ["model", "days", "wrong", "wrong_share", "wrong_in_regime0", "wrong_in_regime1", "wrong_in_regime2",
        "episodes", "mean_lag", "median_lag", "max_lag", "missed", "caught_by_day1",
        "into_crisis_episodes", "into_crisis_mean_lag", "into_crisis_missed"]
for split in ("val", "test"):
    print(f"\n=== {split} ===")
    print(table[table.split == split][show].to_string(index=False, float_format=lambda v: f"{v:.2f}"))

# ---- figure: wrong days and lags, validation and test side by side
fig, axes = plt.subplots(2, 2, figsize=(13, 6.6), layout="constrained")
labels = list(MODELS.values())
yy = np.arange(len(labels))[::-1]
for c, split in enumerate(("val", "test")):
    t = table[table.split == split].set_index("model").loc[labels]
    span = "2015–2023" if split == "val" else "2024–2025"
    ax = axes[0, c]
    left = np.zeros(len(labels))
    for j, n in enumerate(NAMES):
        v = t[f"wrong_in_regime{j}"].to_numpy()
        ax.barh(yy, v, left=left, color=REGIME_LINE[3][j], height=0.7, edgecolor="white", linewidth=1.5,
                label=f"KNS said {n}")
        left += v
    best = left.min()
    for y_, tot, sh in zip(yy, left, t.wrong_share):
        ax.text(tot, y_, f" {int(tot)} ({sh:.0%})", va="center", fontsize=7.5,
                fontweight="bold" if tot == best else None)
    ax.set_yticks(yy, labels if c == 0 else [""] * len(yy), fontsize=8)
    ax.set_xlim(0, left.max() * 1.22)
    ax.set_xlabel(f"Wrong days out of {int(t.days.iloc[0])}")
    ax.set_title(f"(g{1 + c}) Days the forecast named the wrong regime, {span}")
    ax.grid(axis="x", color=GRID, linewidth=0.6)

    ax = axes[1, c]
    ep = pd.DataFrame([e for e in eps_rows if e["split"] == split])
    for y_, lab in zip(yy, labels):
        e = ep[ep.model == lab]
        caught = e[e.lag_days.notna()]
        jit = np.random.default_rng(0).uniform(-0.18, 0.18, len(caught))
        ax.scatter(caught.lag_days.astype(float), y_ + jit, s=9, color=[REGIME_LINE[3][NAMES.index(i)] for i in caught["into"]],
                   alpha=0.75, linewidths=0)
        ax.plot([caught.lag_days.mean()] * 2, [y_ - 0.3, y_ + 0.3], color=INK, linewidth=2)
        tt = t.loc[lab]
        ax.text(15.8, y_,
                f"mean {tt.mean_lag:.2f} d · missed {int(tt.missed)}/{int(tt.episodes)}", va="center", fontsize=7.5)
    ax.set_xlim(-0.5, 22)
    ax.set_xticks(range(0, 16))
    ax.set_yticks(yy, labels if c == 0 else [""] * len(yy), fontsize=8)
    ax.set_xlabel("Days until the forecast names the new regime")
    ax.set_title(f"(g{3 + c}) Detection lag per regime switch, {span} (black bar: mean)")
    ax.grid(axis="x", color=GRID, linewidth=0.6)
from matplotlib.patches import Patch  # noqa: E402
fig.legend(handles=[Patch(color=REGIME_LINE[3][j], label=n) for j, n in enumerate(NAMES)],
           title="Bars: the KNS label on the wrong day.  Dots: the regime being entered.", title_fontsize=8,
           loc="outside upper center", ncols=3, frameon=False, fontsize=8)
fig.savefig(OUT / "figures" / "g_goal1_days.png")
print("\nwrote", OUT / "figures" / "g_goal1_days.png")

"""Goal 1 accuracy split by whether the KNS regime stays the same tomorrow or switches.

Stay day:   KNS label today == KNS label tomorrow (e.g. calm -> calm).
Switch day: they differ (e.g. calm -> turbulent).
Accuracy = share of days on which the forecast's most likely regime equals tomorrow's KNS label.
On switch days it also reports how often the forecast said "same as today" (the old regime).

Writes results/sp500/accuracy_stay_switch.csv and accuracy_by_transition.csv.
Run from the repo root:  python analysis/milestones/accuracy_stay_switch.py
"""

import sys
from pathlib import Path

import pandas as pd

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "results/sp500")
NAMES = ["calm", "turbulent", "crisis"]
MODELS = {"KNS forecast (untrained head)": "KNS forecast", "Persistence": "Persistence",
          "Logistic regression": "Logistic regression", "Counted chain": "Counted chain",
          "Regime-aware RNN (joint stage 2)": "Regime-aware RNN (joint)",
          "Regime-aware RNN (head-only stage 2)": "Regime-aware RNN (head-only)"}

d = pd.read_csv(OUT / "predictions.csv")
summary, by_tr = [], []
for split in ("val", "test"):
    s = d[d.split == split]
    today, tom = s.k_today.to_numpy(), s.k_next.to_numpy()
    stay = today == tom
    for col, label in MODELS.items():
        pred = s[[f"P(k=+{j}) | {col}" for j in range(3)]].to_numpy().argmax(1)
        ok = pred == tom
        summary.append({"split": split, "model": label,
                        "stay_days": int(stay.sum()), "stay_correct": int(ok[stay].sum()),
                        "stay_accuracy": ok[stay].mean(),
                        "switch_days": int((~stay).sum()), "switch_correct": int(ok[~stay].sum()),
                        "switch_accuracy": ok[~stay].mean(),
                        "switch_said_old_regime": (pred[~stay] == today[~stay]).mean(),
                        "overall_accuracy": ok.mean()})
        for a in range(3):
            for b in range(3):
                m = (today == a) & (tom == b)
                if m.any():
                    by_tr.append({"split": split, "model": label, "transition": f"{NAMES[a]} -> {NAMES[b]}",
                                  "days": int(m.sum()), "correct": int(ok[m].sum()), "accuracy": ok[m].mean()})
summary, by_tr = pd.DataFrame(summary), pd.DataFrame(by_tr)
summary.to_csv(OUT / "accuracy_stay_switch.csv", index=False)
by_tr.to_csv(OUT / "accuracy_by_transition.csv", index=False)
pct = lambda v: f"{v:.1%}"  # noqa: E731
for split in ("val", "test"):
    print(f"\n=== {split} ===")
    print(summary[summary.split == split].drop(columns="split").to_string(index=False, float_format=pct))
    wide = by_tr[by_tr.split == split].pivot(index="transition", columns="model", values="accuracy")
    wide.insert(0, "days", by_tr[by_tr.split == split].groupby("transition").days.first())
    print(wide[["days"] + list(MODELS.values())].to_string(float_format=pct))

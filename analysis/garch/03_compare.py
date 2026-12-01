"""Compare ARCH / GARCH / ARMA-GARCH with the vanilla RNN, KNS and the regime-aware RNN.

Every model's parameters come from the training split only. Three scores per split:
  RMSE      point forecast of tomorrow's return
  log score mean log predictive density of tomorrow's return (higher is better)
  QLIKE     variance forecast loss  r^2/h + log h  (lower is better)
Diebold-Mariano tests compare each model with the regime-aware RNN (joint stage 2).

Run from the repo root:  PYTHONPATH=src python analysis/garch/03_compare.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from regrnn import evaluate as ev

OUT = Path("results/sp500")
m = json.loads((OUT / "metrics.json").read_text())
d = pd.read_csv(OUT / "predictions.csv")
g = pd.read_csv(OUT / "garch" / "garch_forecasts.csv", check_names=False) if False else pd.read_csv(OUT / "garch" / "garch_forecasts.csv")
assert (g.row.values == d.row.values).all()
y = d.y_next.to_numpy()
tr = (d.split == "train").to_numpy()
mean_kns, sig = m["kns"]["m"], np.array(m["kns"]["sigma"])
JOINT, KNS = "Regime-aware RNN (joint stage 2)", "KNS forecast (untrained head)"


def probs(name):
    return d[[f"P(k=+{j}) | {name}" for j in range(3)]].to_numpy()


models = {}   # name -> dict(mean, var, logdens)
for name, label in [("Zero", "Zero"), ("ARMA(0, 1)", "ARMA(0,1)"), ("Vanilla RNN", "Vanilla RNN")]:
    f = d[f"forecast | {name}"].to_numpy()
    v = np.full_like(y, np.mean((y[tr] - f[tr]) ** 2))
    models[label] = dict(mean=f, var=v, logdens=ev.gaussian_log_score(y, f, v))
for name in ["ARCH(11)", "GARCH(2,1)", "ARMA(1,1)-GARCH(2,1)"]:
    models[name] = dict(mean=g[f"mean | {name}"].to_numpy(), var=g[f"sd | {name}"].to_numpy() ** 2,
                        logdens=g[f"logdens | {name}"].to_numpy())
for label, name, point in [("KNS (Markov switching)", KNS, None), ("Regime-aware RNN", JOINT, f"forecast | {JOINT}")]:
    pi = probs(name)
    models[label] = dict(mean=d[point].to_numpy() if point else np.full_like(y, mean_kns),
                         var=pi @ sig ** 2,     # equal component means, so mixture variance = sum pi sigma^2
                         logdens=ev.mixture_log_score(y, pi, np.full_like(pi, mean_kns), sig ** 2))

ref = models["Regime-aware RNN"]
rows = []
for split in ["val", "test"]:
    i = (d.split == split).to_numpy()
    yi = y[i]
    for name, md in models.items():
        se = (yi - md["mean"][i]) ** 2
        ls = md["logdens"][i]
        ql = yi ** 2 / md["var"][i] + np.log(md["var"][i])
        r = {"split": split, "model": name, "RMSE": np.sqrt(se.mean()), "log_score": ls.mean(), "QLIKE": ql.mean()}
        if name != "Regime-aware RNN":
            ref_se = (yi - ref["mean"][i]) ** 2
            ref_ql = yi ** 2 / ref["var"][i] + np.log(ref["var"][i])
            r["p_RMSE"] = ev.diebold_mariano(se, ref_se)["p_value"]
            r["p_log"] = ev.diebold_mariano(-ls, -ref["logdens"][i])["p_value"]
            r["p_QLIKE"] = ev.diebold_mariano(ql, ref_ql)["p_value"]
        rows.append(r)
tab = pd.DataFrame(rows)
tab.to_csv(OUT / "garch" / "comparison.csv", index=False)
pd.set_option("display.width", 200)
print(tab.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
print("\nGARCH with normal instead of t errors, test log score:")
te = (d.split == "test").to_numpy()
for name in ["ARCH(11)", "GARCH(2,1)", "ARMA(1,1)-GARCH(2,1)"]:
    print(f"  {name:22s} {g[f'logdens_norm | {name}'][te].mean():.4f}")
print("check: KNS and regime RNN test log scores in density_scores.csv are -1.2345 and -1.2302")

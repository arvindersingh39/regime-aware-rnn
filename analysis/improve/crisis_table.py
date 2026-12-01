"""RMSE and QLIKE for the five models: all test days (2024-2025) and crisis-regime days (2015-2025,
KNS regime of the forecast day = crisis). Diebold-Mariano p-values against the regime-aware RNN.
Run from the repo root:  PYTHONPATH=src python analysis/improve/crisis_table.py
"""
import json
import numpy as np, pandas as pd
from regrnn import evaluate as ev
d = pd.read_csv("results/sp500/predictions.csv"); g = pd.read_csv("results/sp500/garch/garch_forecasts.csv")
v = pd.read_csv("results/sp500/improve/vol_rnn_forecasts.csv")
m = json.load(open("results/sp500/improve/chosen.json"))["m"]
y = d.y_next.to_numpy()
M = {nm: (g[f"mean | {nm}"].to_numpy(), g[f"sd | {nm}"].to_numpy() ** 2) for nm in ["ARCH(11)", "GARCH(2,1)", "ARMA(1,1)-GARCH(2,1)"]}
for arch, nm in [("vanilla", "Vanilla RNN"), ("regime", "Regime-aware RNN")]:
    M[nm] = (np.full_like(y, m), np.stack([np.exp(v[f"logvar | {arch} | {s}"]) for s in range(3)]).mean(0))
blocks = {"all": (d.split == "test").to_numpy(),
          "crisis": (d.split.isin(["val", "test"]) & (d.k_today == 2)).to_numpy()}
rows = []
for b, i in blocks.items():
    ref = M["Regime-aware RNN"]
    ref_se, ref_ql = (y[i] - ref[0][i]) ** 2, y[i] ** 2 / ref[1][i] + np.log(ref[1][i])
    for nm, (mu, var) in M.items():
        se = (y[i] - mu[i]) ** 2; ql = y[i] ** 2 / var[i] + np.log(var[i])
        r = {"block": b, "n": int(i.sum()), "model": nm, "RMSE": np.sqrt(se.mean()), "QLIKE": ql.mean()}
        if nm != "Regime-aware RNN":
            r["p_RMSE"] = ev.diebold_mariano(se, ref_se)["p_value"]; r["p_QLIKE"] = ev.diebold_mariano(ql, ref_ql)["p_value"]
        rows.append(r)
t = pd.DataFrame(rows); t.to_csv("results/sp500/improve/crisis_table.csv", index=False)
print(t.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

"""RMSE and QLIKE on the synthetic test splits for ARCH / GARCH / ARMA-GARCH and the two RNNs.
RNN variance = training residual variance (their noise is homoscedastic by construction).
Run from the repo root:  PYTHONPATH=src python analysis/garch/06_synthetic_compare.py
"""
import numpy as np, pandas as pd
from regrnn import evaluate as ev
rows = []
for s in ["S1", "S2", "S3"]:
    d = pd.read_csv(f"results/paper/{s}/predictions.csv")
    g = pd.read_csv(f"results/paper/{s}/garch_forecasts.csv", check_names=False) if False else pd.read_csv(f"results/paper/{s}/garch_forecasts.csv")
    y = d.y_next.to_numpy(); tr = (d.split == "train").to_numpy(); te = (d.split == "test").to_numpy()
    M = {}
    for nm in ["ARCH(11)", "GARCH(2,1)", "ARMA(1,1)-GARCH(2,1)"]:
        M[nm] = (g[f"mean | {nm}"].to_numpy(), g[f"sd | {nm}"].to_numpy() ** 2)
    for col, nm in [("Vanilla RNN", "Vanilla RNN"), ("Regime-aware RNN (joint stage 2)", "Regime-aware RNN")]:
        f = d[f"forecast | {col}"].to_numpy()
        M[nm] = (f, np.full_like(y, np.mean((y[tr] - f[tr]) ** 2)))
    ref_se = (y[te] - M["Regime-aware RNN"][0][te]) ** 2
    ref_ql = y[te] ** 2 / M["Regime-aware RNN"][1][te]  # placeholder, replaced below
    def ql(mean, var):   # QLIKE on the forecast error: e^2 / h + log h
        e2 = (y[te] - mean[te]) ** 2
        return e2 / var[te] + np.log(var[te])
    ref_ql = ql(*M["Regime-aware RNN"])
    for nm, (mean, var) in M.items():
        se = (y[te] - mean[te]) ** 2; q = ql(mean, var)
        r = {"set": s, "model": nm, "RMSE": np.sqrt(se.mean()), "QLIKE": q.mean()}
        if nm != "Regime-aware RNN":
            r["p_RMSE"] = ev.diebold_mariano(se, ref_se)["p_value"]; r["p_QLIKE"] = ev.diebold_mariano(q, ref_ql)["p_value"]
        rows.append(r)
t = pd.DataFrame(rows); t.to_csv("results/paper/synthetic_comparison.csv", index=False)
print(t.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

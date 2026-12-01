"""Score every variance model overall and by regime, on validation, test, and both together.

Models: constant-variance (zero, ARMA, vanilla RNN point head), ARCH(11) / GARCH(2,1) / ARMA-GARCH (t errors),
KNS and the original regime-aware RNN (fixed sigma levels, normal or t components), and the new
variance-head RNNs (vanilla and regime-aware, seed ensemble of 3).

Regime strata:
  'by k_next'  the smoothed KNS regime of the forecast day itself (uses that day's return: favours high variance)
  'by k_today' the smoothed KNS regime of the day the forecast is made (does not use the outcome)

Run from the repo root:  PYTHONPATH=src python analysis/improve/compare_all.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import logsumexp

from regrnn import evaluate as ev

O = Path("results/sp500")
m = json.loads((O / "metrics.json").read_text())
d = pd.read_csv(O / "predictions.csv")
g = pd.read_csv(O / "garch" / "garch_forecasts.csv")
v = pd.read_csv(O / "improve" / "vol_rnn_forecasts.csv")
assert (d.row.values == g.row.values).all() and (d.row.values == v.row.values).all()
y = d.y_next.to_numpy()
tr = (d.split == "train").to_numpy()
sig, mk = np.array(m["kns"]["sigma"]), m["kns"]["m"]
JOINT, KNS = "Regime-aware RNN (joint stage 2)", "KNS forecast (untrained head)"
P = lambda n: d[[f"P(k=+{j}) | {n}" for j in range(3)]].to_numpy()


def mix_t(pi, nu):
    sc = sig * np.sqrt((nu - 2) / nu)
    return logsumexp(np.log(np.clip(pi, 1e-12, None)) + stats.t.logpdf((y[:, None] - mk) / sc, nu) - np.log(sc), axis=1)


def nu_on_train(pi):
    nus = np.arange(3, 40.01, 0.25)
    return nus[int(np.argmax([mix_t(pi, n)[tr].mean() for n in nus]))]


models = {}
for name, lab in [("Zero", "Zero"), ("ARMA(0, 1)", "ARMA(0,1)"), ("Vanilla RNN", "Vanilla RNN (point)")]:
    f = d[f"forecast | {name}"].to_numpy()
    var = np.full_like(y, np.mean((y[tr] - f[tr]) ** 2))
    models[lab] = dict(var=var, ld=ev.gaussian_log_score(y, f, var))
for name in ["ARCH(11)", "GARCH(2,1)", "ARMA(1,1)-GARCH(2,1)"]:
    models[name] = dict(var=g[f"sd | {name}"].to_numpy() ** 2, ld=g[f"logdens | {name}"].to_numpy())
for lab, name in [("KNS", KNS), ("Regime RNN (original)", JOINT)]:
    pi = P(name)
    models[lab] = dict(var=pi @ sig ** 2, ld=ev.mixture_log_score(y, pi, np.full_like(pi, mk), sig ** 2))
    models[lab + " + t"] = dict(var=pi @ sig ** 2, ld=mix_t(pi, nu_on_train(pi)))
for arch, lab in [("vanilla", "Vanilla RNN + variance head"), ("regime", "Regime RNN + variance head")]:
    lds = np.stack([v[f"logdens | {arch} | {s}"] for s in range(3)])
    vars_ = np.stack([np.exp(v[f"logvar | {arch} | {s}"]) for s in range(3)])
    models[lab] = dict(var=vars_.mean(0), ld=logsumexp(lds, axis=0) - np.log(3),       # equal-weight seed ensemble
                       ld_seeds=lds)

REF = "Regime RNN + variance head"
k_next, k_today = d.k_next.to_numpy(), d.k_today.to_numpy()
rows = []
for split in ["val", "test", "val+test"]:
    base = d.split.isin(split.split("+")).to_numpy()
    strata = [("all", base)] + [(f"by k_next={k}", base & (k_next == k)) for k in range(3)] + \
             [(f"by k_today={k}", base & (k_today == k)) for k in range(3)]
    for sname, i in strata:
        for name, md in models.items():
            ql = y[i] ** 2 / md["var"][i] + np.log(md["var"][i])
            r = {"split": split, "stratum": sname, "n": int(i.sum()), "model": name,
                 "log_score": md["ld"][i].mean(), "QLIKE": ql.mean()}
            if "ld_seeds" in md:
                s = md["ld_seeds"][:, i].mean(1)
                r["seed_min"], r["seed_max"] = s.min(), s.max()
            if name != REF and i.sum() > 5:
                ref = models[REF]
                r["p_log_vs_ref"] = ev.diebold_mariano(-md["ld"][i], -ref["ld"][i])["p_value"]
                r["p_QLIKE_vs_ref"] = ev.diebold_mariano(ql, y[i] ** 2 / ref["var"][i] + np.log(ref["var"][i]))["p_value"]
            rows.append(r)
tab = pd.DataFrame(rows)
tab.to_csv(O / "improve" / "comparison_all.csv", index=False)
pd.set_option("display.width", 220, "display.max_rows", 500)
for split in ["val", "test", "val+test"]:
    for sname in ["all", "by k_next=2", "by k_today=2", "by k_today=1", "by k_today=0"]:
        b = tab[(tab.split == split) & (tab.stratum == sname)]
        print(f"\n### {split} | {sname} | n = {b.n.iloc[0]}")
        print(b.drop(columns=["split", "stratum", "n"]).to_string(index=False, float_format=lambda x: f"{x:.4f}"))

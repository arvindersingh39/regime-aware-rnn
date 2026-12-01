"""Tables I and II in the layout of Ilhan et al. (2020): test RMSE and MAE per model.

Table I:  the paper's synthetic sets S1 (AR, deterministic switching), S2 (AR, Markovian),
          S3 (sinusoidal, Markovian), with the paper's reported numbers alongside.
Table II: the S&P 500 (the paper used USD/EUR, USD/GBP, USD/TRY). As in the paper's real-data
          protocol, it also shows forecasts recalibrated by a linear regression y ~ a + b*yhat
          fitted on the validation split.

Model names map to the paper's rows: ARMA <-> ARIMA (d = 0 chosen), MS-AR <-> MS-ARIMA,
KNS (constant mean m = training mean, so its point forecast is the training mean). TVTP was not
run. Writes results/paper_tables.md and paper_tables.csv.
Run from the repo root:  PYTHONPATH=src python analysis/milestones/paper_tables.py
"""

from __future__ import annotations

import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from regrnn import evaluate as ev

warnings.filterwarnings("ignore", category=np.exceptions.RankWarning)

OUT = Path("results")
ORDER = [("ARIMA", "ARMA"), ("MS-ARIMA", "MS-AR"), ("KNS", "Training mean"), ("TVTP", None),
         ("Vanilla RNN", "Vanilla RNN"), ("Markovian RNN", "Regime-aware RNN (joint stage 2)")]
EXTRA = [("Zero forecast", "Zero"), ("Regime-aware RNN, head-only stage 2", "Regime-aware RNN (head-only stage 2)")]
PAPER_I = {"ARIMA": (0.333, 0.228, 0.183, 0.148, 0.136, 0.108), "MS-ARIMA": (0.206, 0.145, 0.148, 0.120, 0.128, 0.103),
           "KNS": (0.447, 0.271, 0.196, 0.155, 0.142, 0.114), "TVTP": (0.206, 0.145, 0.160, 0.129, 0.136, 0.108),
           "Vanilla RNN": (0.193, 0.134, 0.146, 0.113, 0.126, 0.099),
           "Markovian RNN": (0.178, 0.120, 0.126, 0.097, 0.121, 0.091)}


def column(df: pd.DataFrame, key: str) -> str | None:
    """Forecast column for a model key (ARMA and MS-AR carry their selected order in the name)."""
    hits = [c for c in df.columns if c.startswith("forecast | ") and c[11:].split("(")[0].strip() == key.split("(")[0].strip()
            and (("head-only" in c) == ("head-only" in key)) and (("joint" in c) == ("joint" in key))]
    return hits[0] if hits else None


def scores(df: pd.DataFrame, col: str, calibrate: bool = False) -> tuple[float, float, float | None]:
    te, va = df[df.split == "test"], df[df.split == "val"]
    f = te[col].to_numpy()
    if calibrate:
        b, a = np.polyfit(va[col].to_numpy(), va.y_next.to_numpy(), 1) if va[col].std() > 0 else (0.0, va.y_next.mean())
        f = a + b * f
    y = te.y_next.to_numpy()
    p = None if col.endswith("| Zero") else ev.diebold_mariano((y - f) ** 2, y ** 2)["p_value"]
    return float(np.sqrt(np.mean((y - f) ** 2))), float(np.mean(np.abs(y - f))), p


def label(paper: str, ours: str | None, col: str | None) -> str:
    if ours is None:
        return f"{paper} (not run)"
    if paper == "KNS":
        return "KNS (= training mean)"
    order = re.search(r"\((\d+(?:, \d+)?)\)", col or "")
    return f"{paper} → {ours}" + (f" ({order.group(1)})" if order and paper in ("ARIMA", "MS-ARIMA") else "")


# ---------------------------------------------------------------- Table I
sets = {s: pd.read_csv(OUT / "paper" / s / "predictions.csv") for s in ("S1", "S2", "S3")}
rows_i = []
for paper, ours in ORDER + EXTRA:
    row = {"model": paper, "ours": ours}
    for s, df in sets.items():
        col = column(df, ours) if ours else None
        rmse, mae, _ = scores(df, col) if col else (np.nan, np.nan, None)
        order = re.search(r"\(([\d, ]+)\)", col or "")
        row.update({f"{s} RMSE": rmse, f"{s} MAE": mae, f"{s} order": order.group(1) if order and paper in ("ARIMA", "MS-ARIMA") else ""})
    rows_i.append(row)
t1 = pd.DataFrame(rows_i)

# ---------------------------------------------------------------- Table II
sp = pd.read_csv(OUT / "sp500" / "predictions.csv")
rows_ii = []
for paper, ours in ORDER + EXTRA:
    col = column(sp, ours) if ours else None
    row = {"model": label(paper, ours, col) if paper not in dict(EXTRA) else paper}
    for cal in (False, True):
        tag = "calibrated" if cal else "raw"
        rmse, mae, p = scores(sp, col, cal) if col else (np.nan, np.nan, None)
        row.update({f"{tag} RMSE": rmse, f"{tag} MAE": mae, f"{tag} DM p vs zero": p})
    rows_ii.append(row)
t2 = pd.DataFrame(rows_ii)


# ---------------------------------------------------------------- write
def fmt(v, digits=4):
    return "–" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{digits}f}"


def bold_min(values):
    vals = [v for v in values if not np.isnan(v)]
    return min(vals) if vals else None


lines = ["# Tables I and II (layout of Ilhan et al., 2020)", "",
         "Test-split RMSE and MAE, lower is better; the best value in each column is **bold**. Our rows are named after "
         "the paper's (ARIMA → ARMA with d = 0, MS-ARIMA → MS-AR, Markovian RNN → regime-aware RNN with joint stage 2). "
         "KNS has a constant mean equal to the training mean, so its point forecast is the training mean; the paper does not "
         "say how its KNS forecasts, and its numbers suggest it is not a constant, so that row is not comparable. "
         "TVTP was not run.",
         "", "## Table I · synthetic sets (ours, test split, one seed, draft grid)", "",
         "| Model | S1 RMSE | S1 MAE | S2 RMSE | S2 MAE | S3 RMSE | S3 MAE |", "|---|---|---|---|---|---|---|"]
main_i = t1[t1.model.isin([p for p, _ in ORDER])]
best = {c: bold_min(main_i[c].tolist()) for c in t1.columns if c.endswith(("RMSE", "MAE"))}
for _, r in t1.iterrows():
    missing = not isinstance(r.ours, str)
    name = r.model if missing or r.model in dict(EXTRA) else (
        "KNS (= training mean)" if r.model == "KNS" else f"{r.model} → {r.ours}")
    if r.model in ("ARIMA", "MS-ARIMA"):
        name += " (orders " + " / ".join(r[f"{s} order"] for s in sets) + ")"
    if r.model == "Zero forecast":
        lines.append("| *reference rows* | | | | | | |")
    cells = []
    for s in sets:
        for m in ("RMSE", "MAE"):
            v = r[f"{s} {m}"]
            cells.append(f"**{fmt(v)}**" if r.model not in dict(EXTRA) and best[f"{s} {m}"] is not None
                         and not np.isnan(v) and v == best[f"{s} {m}"] else fmt(v))
    lines.append(f"| {name}{' (not run)' if missing else ''} | " + " | ".join(cells) + " |")
lines += ["", "### Table I as reported in the paper (their random draws of the same generators)", "",
          "| Model | AR (det.) RMSE | MAE | AR (mar.) RMSE | MAE | Sinusoidal (mar.) RMSE | MAE |", "|---|---|---|---|---|---|---|"]
lines += [f"| {k} | " + " | ".join(f"{v:.3f}" for v in vals) + " |" for k, vals in PAPER_I.items()]
lines += ["", "## Table II · S&P 500 daily returns (%), test 2024–2025", "",
          "Raw: forecasts as trained. Calibrated: the paper's real-data protocol, y ≈ a + b·forecast fitted on validation "
          "(2015–2023) and applied to test. DM p: Diebold–Mariano test of squared error against the zero forecast.", "",
          "| Model | RMSE | MAE | DM p vs zero | RMSE, calibrated | MAE, calibrated | DM p, calibrated |",
          "|---|---|---|---|---|---|---|"]
main_ii = t2[~t2.model.isin(dict(EXTRA))]
best2 = {c: bold_min(main_ii[c].astype(float).tolist()) for c in t2.columns if c.endswith(("RMSE", "MAE"))}
for _, r in t2.iterrows():
    if r.model == "Zero forecast":
        lines.append("| *reference rows* | | | | | | |")
    cells = []
    for tag in ("raw", "calibrated"):
        for m in ("RMSE", "MAE"):
            v = r[f"{tag} {m}"]
            cells.append(f"**{fmt(v)}**" if r.model not in dict(EXTRA) and best2[f"{tag} {m}"] is not None
                         and not np.isnan(v) and v == best2[f"{tag} {m}"] else fmt(v))
        cells.append(fmt(r[f"{tag} DM p vs zero"], 2))
    cells = cells[:2] + [cells[2]] + cells[3:5] + [cells[5]]
    lines.append(f"| {r.model} | " + " | ".join(cells) + " |")
(OUT / "paper_tables.md").write_text("\n".join(lines) + "\n")
pd.concat([t1.assign(table="I"), t2.assign(table="II")]).to_csv(OUT / "paper_tables.csv", index=False)
print("\n".join(lines))

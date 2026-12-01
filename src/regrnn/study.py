"""The study (proposal §7-8): data, every model, every score, outputs and figures.

Two data sources share one layout (row t: inputs dated <= t, targets for t + 1):
    prepare_sp500(path, ...)   S&P 500 with KNS regimes fitted on the training dates
    prepare_paper_set(name)    the paper's S1-S3 with their true regimes as the predefined regimes
"""

from __future__ import annotations

import csv
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from regrnn import baselines as bl
from regrnn import evaluate as ev
from regrnn.checks import prepare_synthetic
from regrnn.joint import FittedModel, run_grid
from regrnn.kns import KNSParams, fit_kns, hamilton_filter, kim_smoother, smoothed_labels
from regrnn.data import load_returns
from regrnn.model import align_next_step, build_inputs
from regrnn.train import SeqData

SPLITS = ("train", "val", "test")
NAMES3 = ("calm", "turbulent", "crisis")


@dataclass
class Prepared:
    name: str
    index: pd.Index                 # date (S&P) or step (synthetic) of each row t
    x: np.ndarray                   # [N, d] network inputs (standardised, beliefs last)
    x_plain: np.ndarray             # [N, d0] inputs without regime columns (vanilla RNN, logistic)
    xi_filt: np.ndarray             # [N, K] regime belief at t
    xi_pred: np.ndarray             # [N, K] starting forecast of k_{t+1}
    k_next: np.ndarray              # [N]
    k_today: np.ndarray             # [N]
    y_next: np.ndarray              # [N] target series value at t + 1
    series: np.ndarray              # [N + 1] the series itself (for ARMA / MS-AR)
    rows: dict[str, np.ndarray]     # row indices per split
    K: int
    regime_names: tuple[str, ...]
    start_name: str                 # name of the starting regime forecast
    extra: dict = field(default_factory=dict)

    def seq(self, split: str, vanilla: bool = False) -> SeqData:
        i = self.rows[split]
        t = lambda a, dt=torch.float64: torch.as_tensor(np.ascontiguousarray(a), dtype=dt)
        if vanilla:
            ones = np.ones((len(i), 1))
            return SeqData(t(self.x_plain[i]), t(ones), t(ones), t(np.zeros(len(i)), torch.int64), t(self.y_next[i]))
        return SeqData(t(self.x[i]), t(self.xi_filt[i]), t(self.xi_pred[i]), t(self.k_next[i], torch.int64),
                       t(self.y_next[i]))


def prepare_sp500(path: str | Path, start: str = "1982-01-01", end: str = "2025-12-31",
                  train_end: str = "2014-12-31", val_end: str = "2023-12-31", kns_json: str | Path | None = None,
                  n_starts: int = 10, labels_from: str = "smoothed", log=print) -> Prepared:
    """labels_from="smoothed": targets are argmax xi_{t|T} (hindsight, the proposal's choice);
    "filtered": targets are argmax xi_{t|t}, the regime the real-time filter reports that evening."""
    if labels_from not in ("smoothed", "filtered"):
        raise ValueError(f"labels_from must be 'smoothed' or 'filtered', got {labels_from!r}")
    r = load_returns(path, start=start, end=end)
    dates = r.index[:-1]
    train_mask = np.asarray(dates <= pd.Timestamp(train_end))
    if kns_json and Path(kns_json).exists():
        saved = json.loads(Path(kns_json).read_text())
        params = KNSParams(m=saved["m"], sigma=np.array(saved["sigma"]), P=np.array(saved["P"]))
        loglik = saved.get("loglik_training")
        log(f"KNS parameters read from {kns_json}")
    else:
        t0 = time.perf_counter()
        params, loglik, _ = fit_kns(r.to_numpy()[: int(train_mask.sum()) + 1], K=3, n_starts=n_starts, seed=0)
        log(f"KNS fitted on {start} to {train_end} in {time.perf_counter() - t0:.0f} s")
    filt, pred_xi, _ = hamilton_filter(r.to_numpy(), params)
    smooth = kim_smoother(filt, pred_xi, params.P)
    labels = smoothed_labels(smooth if labels_from == "smoothed" else filt)
    log(f"Regime labels: {labels_from}")
    rows_ = align_next_step(r.to_numpy(), filt, params.P, labels)
    x, _ = build_inputs(rows_["r_t"], rows_["xi_filt"], train_mask)
    val_mask = np.asarray((dates > pd.Timestamp(train_end)) & (dates <= pd.Timestamp(val_end)))
    test_mask = np.asarray(dates > pd.Timestamp(val_end))
    rows = {"train": np.flatnonzero(train_mask), "val": np.flatnonzero(val_mask), "test": np.flatnonzero(test_mask)}
    kns = {"m": params.m, "sigma": params.sigma.tolist(), "P": params.P.tolist(), "loglik_training": loglik,
           "sigma_annualised_percent": (params.sigma * np.sqrt(252)).tolist()}
    return Prepared("sp500", dates, x, x[:, :2], rows_["xi_filt"], rows_["xi_pred"], rows_["k_next"],
                    labels[:-1].astype(np.int64), rows_["r_next"], r.to_numpy(), rows, 3, NAMES3,
                    "KNS forecast", {"kns": kns, "smoothed": smooth[:-1], "returns_index": r.index,
                                     "labels_from": labels_from})


def prepare_paper_set(name: str, n: int = 5000, seed: int = 0) -> Prepared:
    d = prepare_synthetic(name, n=n, seed=seed, labels="true")
    xi_pred = d["belief"] @ d["P"]
    series = np.r_[_first_value(name, n, seed), d["y"]]
    return Prepared(name, pd.RangeIndex(len(d["y"])), d["X_aware"], d["X_vanilla"], d["belief"], xi_pred,
                    d["k_next"].astype(np.int64), d["s_now"].astype(np.int64), d["y"], series, d["idx"], 2,
                    ("regime 1", "regime 2"), "counted chain", {"noise_std": d["noise_std"], "P": d["P"].tolist()})


def _first_value(name: str, n: int, seed: int) -> float:
    from regrnn.synth import generate
    return float(generate(name, n=n, seed=seed).x[0])


# ------------------------------------------------------------------ running the networks
def run_network(fm: FittedModel, prep: Prepared) -> dict[str, np.ndarray]:
    """pi [N, K] (regime models), mu [N, K], yhat [N] over all rows, hidden state carried through."""
    vanilla = fm.kind == "vanilla"
    outs = {"pi": [], "mu": [], "yhat": []}
    h = torch.zeros(fm.model.n_h)
    with torch.no_grad():
        for split in SPLITS:
            s = prep.seq(split, vanilla=vanilla)
            o = fm.model(s.x, s.xi_filt, s.xi_pred, h0=h)
            h = o["h_last"]
            for k in outs:
                outs[k].append(o[k].numpy())
    return {k: np.concatenate(v) for k, v in outs.items()}


def residual_variances(mu: np.ndarray, y: np.ndarray, k_next: np.ndarray, rows: np.ndarray) -> np.ndarray:
    pooled = np.mean((y[rows] - mu[rows].mean(1)) ** 2)
    out = []
    for j in range(mu.shape[1]):
        m = rows[k_next[rows] == j]
        out.append(np.mean((y[m] - mu[m, j]) ** 2) if len(m) > 1 else pooled)
    return np.array(out)


# ------------------------------------------------------------------ the whole study
def run(prep: Prepared, out: Path, draft: bool = True, seed: int = 0, log=print) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    order = np.concatenate([prep.rows[s] for s in SPLITS])
    assert np.array_equal(order, np.arange(len(order))), "splits must be contiguous and in order"
    tr, va = prep.rows["train"], prep.rows["val"]

    log(f"[{prep.name}] grid ({'draft' if draft else 'full'})")
    best = run_grid(prep.seq("train"), prep.seq("val"), prep.K, seed=seed, draft=draft,
                    stage2_modes=("joint", "head_only"), out_csv=out / "grid.csv", log=log,
                    vanilla_train=prep.seq("train", vanilla=True), vanilla_val=prep.seq("val", vanilla=True))
    nets = {"Regime-aware RNN (joint stage 2)": best["regime:joint"],
            "Regime-aware RNN (head-only stage 2)": best["regime:head_only"],
            "Vanilla RNN": best["vanilla"]}
    pred = {name: run_network(fm, prep) for name, fm in nets.items()}

    log(f"[{prep.name}] baselines")
    arma = bl.arma_forecast(prep.series, tr, va)
    try:
        msar = bl.msar_forecast(prep.series, tr, va, k_regimes=2)
    except Exception as e:                       # report, never hide
        log(f"  MS-AR failed: {e}")
        msar = None
    returns = {"Zero": bl.zero_forecast(len(prep.y_next)), "Training mean": bl.mean_forecast(prep.y_next, tr),
               f"ARMA{arma.order}": arma.forecast}
    if msar is not None:
        returns[f"MS-AR({msar.order}), 2 regimes"] = msar.forecast
    for name, p in pred.items():
        returns[name] = p["yhat"]
    k_train_path = np.r_[prep.k_today[tr], prep.k_next[tr][-1:]]
    regimes = {f"{prep.start_name} (untrained head)": bl.kns_forecast(prep.xi_pred),
               "Persistence": bl.persistence_forecast(prep.xi_filt),
               "Logistic regression": bl.logistic_forecast(prep.x, prep.k_next, tr, prep.K)}
    if prep.start_name != "counted chain":           # on S1-S3 the starting forecast is the chain
        regimes["Counted chain"] = bl.chain_forecast(prep.xi_filt, k_train_path, prep.K)
    for name in ("Regime-aware RNN (joint stage 2)", "Regime-aware RNN (head-only stage 2)"):
        regimes[name] = pred[name]["pi"]

    log(f"[{prep.name}] scoring")
    metrics = {"data": prep.name, "splits": {s: int(len(prep.rows[s])) for s in SPLITS},
               "selected": {n: {"n_h": fm.n_h, "tau": fm.tau, "eta": fm.eta, "lam": fm.lam,
                                "val_L1": fm.val_L1, "val_L2": fm.val_L2, "epochs": fm.epochs} for n, fm in nets.items()},
               "arma_order": list(arma.order), "msar_order": msar.order if msar else None,
               "returns": {}, "regimes": {}, "dm_returns_vs_zero": {}, "dm_regime_vs_start": {}}
    resid_var = {name: float(np.mean((prep.y_next[tr] - f[tr]) ** 2)) for name, f in returns.items()}
    mix_var = {name: residual_variances(pred[name]["mu"], prep.y_next, prep.k_next, tr)
               for name in pred if "Regime" in name}
    for split in SPLITS:
        i = prep.rows[split]
        y = prep.y_next[i]
        metrics["returns"][split], metrics["regimes"][split] = {}, {}
        metrics["dm_returns_vs_zero"][split], metrics["dm_regime_vs_start"][split] = {}, {}
        for name, f in returns.items():
            if name in mix_var:
                ls = ev.mixture_log_score(y, pred[name]["pi"][i], pred[name]["mu"][i], mix_var[name])
            else:
                ls = ev.gaussian_log_score(y, f[i], resid_var[name])
            metrics["returns"][split][name] = ev.return_metrics(y, f[i], ls)
            if name != "Zero":
                metrics["dm_returns_vs_zero"][split][name] = ev.diebold_mariano((y - f[i]) ** 2, y ** 2)
        start = regimes[f"{prep.start_name} (untrained head)"][i]
        for name, p in regimes.items():
            metrics["regimes"][split][name] = ev.regime_metrics(p[i], prep.k_next[i], prep.k_today[i])
            if not name.startswith(prep.start_name):
                metrics["dm_regime_vs_start"][split][name] = ev.diebold_mariano(
                    ev.regime_log_loss(p[i], prep.k_next[i]), ev.regime_log_loss(start, prep.k_next[i]))
    metrics["wall_time_s"] = time.perf_counter() - t0
    metrics.update({k: v for k, v in prep.extra.items() if k in ("kns", "noise_std", "P", "labels_from")})

    # files
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, default=_jsonable))
    table = pd.DataFrame({"row": np.arange(len(prep.y_next)), "index": prep.index.astype(str),
                          "split": np.select([np.isin(np.arange(len(prep.y_next)), prep.rows[s]) for s in SPLITS], SPLITS, default=""),
                          "y_next": prep.y_next, "k_today": prep.k_today, "k_next": prep.k_next})
    for j in range(prep.K):
        table[f"xi_filt_{j}"] = prep.xi_filt[:, j]
    for name, f in returns.items():
        table[f"forecast | {name}"] = f
    for name, p in regimes.items():
        for j in range(prep.K):
            table[f"P(k=+{j}) | {name}"] = p[:, j]
    table.to_csv(out / "predictions.csv", index=False, float_format="%.10g")
    _write_report(prep, metrics, nets, out)
    from regrnn.figures import study_figures
    study_figures(prep, metrics, returns, regimes, nets, out)
    log(f"[{prep.name}] done in {metrics['wall_time_s'] / 60:.1f} min -> {out}")
    return metrics


def _jsonable(v):
    if isinstance(v, (np.floating, np.integer)):
        return v.item()
    if isinstance(v, np.ndarray):
        return v.tolist()
    return str(v)


def _write_report(prep: Prepared, m: dict, nets: dict, out: Path) -> None:
    test = "test"
    lines = [f"# Study report: {prep.name}", "",
             f"Rows: training {m['splits']['train']:,}, validation {m['splits']['val']:,}, test {m['splits']['test']:,}.", ""]
    if "kns" in m:
        k = m["kns"]
        lines += ["## Regimes (KNS, fitted on training dates)", "",
                  "| Regime | daily σ (%) | annualised σ (%) | stay probability |", "|---|---|---|---|"]
        for j, nm in enumerate(prep.regime_names):
            lines.append(f"| {nm} | {k['sigma'][j]:.3f} | {k['sigma_annualised_percent'][j]:.1f} | {k['P'][j][j]:.4f} |")
        lines.append("")
    lines += ["## Selected networks (validation return MSE)", "", "| Network | n_h | τ | η | λ | val L1 | val L2 |",
              "|---|---|---|---|---|---|---|"]
    for n, s in m["selected"].items():
        lines.append(f"| {n} | {s['n_h']} | {s['tau']} | {s['eta']} | {s['lam'] if s['lam'] is not None else '–'} | "
                     f"{s['val_L1']:.4f} | {s['val_L2']:.5f} |")
    lines += ["", "## Goal 1 · regime forecasts (test)", "",
              "| Model | log loss | switch-day log loss | Brier | accuracy | DM vs start (p) |", "|---|---|---|---|---|---|"]
    for n, r in m["regimes"][test].items():
        dm = m["dm_regime_vs_start"][test].get(n)
        lines.append(f"| {n} | {r['log_loss']:.4f} | {r['log_loss_switch']:.3f} | {r['brier']:.4f} | {r['accuracy']:.3f} | "
                     + (f"{dm['stat']:+.2f} ({dm['p_value']:.3f})" if dm else "–") + " |")
    lines += ["", "## Goal 2 · return forecasts (test)", "",
              "| Model | RMSE | MAE | log score | RMSE / zero | DM vs zero (p) |", "|---|---|---|---|---|---|"]
    z = m["returns"][test]["Zero"]["rmse"]
    for n, r in m["returns"][test].items():
        dm = m["dm_returns_vs_zero"][test].get(n)
        lines.append(f"| {n} | {r['rmse']:.5f} | {r['mae']:.5f} | {r['log_score']:.4f} | {r['rmse'] / z:.4f} | "
                     + (f"{dm['stat']:+.2f} ({dm['p_value']:.3f})" if dm else "–") + " |")
    lines += ["", "Negative DM statistics favour the model. A non-rejection is not evidence of no difference: "
              f"the test split has {m['regimes'][test][next(iter(m['regimes'][test]))]['n_switch']} regime switches."]
    (out / "report.md").write_text("\n".join(lines) + "\n")


def paper_table(results: dict[str, dict], out: Path) -> pd.DataFrame:
    """Table I layout: test RMSE and MAE of every model on S1-S3."""
    rows = {}
    for name, m in results.items():
        for model, r in m["returns"]["test"].items():
            generic = ("ARMA (order by validation)" if model.startswith("ARMA") else
                       "MS-AR, 2 regimes (order by validation)" if model.startswith("MS-AR") else model)
            rows.setdefault(generic, {})[(name, "RMSE")] = r["rmse"]
            rows[generic][(name, "MAE")] = r["mae"]
    df = pd.DataFrame(rows).T
    df.columns = pd.MultiIndex.from_tuples(df.columns)
    df.to_csv(out / "table_I.csv")
    with open(out / "table_I.md", "w") as fh:
        sets = list(results)
        fh.write("| Model | " + " | ".join(f"{s} RMSE | {s} MAE" for s in sets) + " |\n")
        fh.write("|---|" + "---|" * (2 * len(sets)) + "\n")
        for model, r in df.iterrows():
            fh.write(f"| {model} | " + " | ".join(f"{r[(s, 'RMSE')]:.4f} | {r[(s, 'MAE')]:.4f}" for s in sets) + " |\n")
    return df

"""Evaluation (proposal §7): regime and return metrics and the Diebold-Mariano test."""

from __future__ import annotations

import numpy as np
from scipy import stats

_FLOOR = 1e-12


def regime_log_loss(prob: np.ndarray, k_next: np.ndarray) -> np.ndarray:
    """Per-row -log P(realised regime) in nats."""
    p = np.clip(prob[np.arange(len(k_next)), k_next], _FLOOR, None)
    return -np.log(p)


def brier(prob: np.ndarray, k_next: np.ndarray) -> np.ndarray:
    """Per-row multi-class Brier score sum_j (p_j - 1[k = j])^2 (0 for a perfect forecast)."""
    return np.sum((prob - np.eye(prob.shape[1])[k_next]) ** 2, axis=1)


def regime_metrics(prob: np.ndarray, k_next: np.ndarray, k_today: np.ndarray) -> dict:
    """Log loss, Brier and accuracy on all rows, on switch rows (k_{t+1} != k_t) and per true
    regime, plus the confusion matrix (rows: realised, columns: predicted)."""
    K = prob.shape[1]
    ll, br = regime_log_loss(prob, k_next), brier(prob, k_next)
    hit = prob.argmax(1) == k_next
    sw = k_next != k_today
    conf = np.zeros((K, K), dtype=int)
    np.add.at(conf, (k_next, prob.argmax(1)), 1)
    out = {
        "log_loss": float(ll.mean()), "brier": float(br.mean()), "accuracy": float(hit.mean()),
        "n": int(len(k_next)), "n_switch": int(sw.sum()),
        "log_loss_switch": float(ll[sw].mean()) if sw.any() else float("nan"),
        "accuracy_switch": float(hit[sw].mean()) if sw.any() else float("nan"),
        "confusion": conf.tolist(),
    }
    for j in range(K):
        m = k_next == j
        out[f"log_loss_regime{j}"] = float(ll[m].mean()) if m.any() else float("nan")
        out[f"recall_regime{j}"] = float(hit[m].mean()) if m.any() else float("nan")
    return out


def gaussian_log_score(y: np.ndarray, mean: np.ndarray, var: float | np.ndarray) -> np.ndarray:
    """Per-row log density of y under N(mean, var)."""
    var = np.asarray(var, dtype=float)                       # broadcasts against y and mean
    return -0.5 * (np.log(2 * np.pi * var) + (y - mean) ** 2 / var)


def mixture_log_score(y: np.ndarray, pi: np.ndarray, mu: np.ndarray, var: np.ndarray) -> np.ndarray:
    """Per-row log density of y under sum_j pi_j N(mu_j, var_j) (proposal eq. 9)."""
    comp = np.log(np.clip(pi, _FLOOR, None)) + gaussian_log_score(y[:, None], mu, var[None, :])
    top = comp.max(1, keepdims=True)
    return (top + np.log(np.exp(comp - top).sum(1, keepdims=True)))[:, 0]


def return_metrics(y: np.ndarray, forecast: np.ndarray, log_score: np.ndarray | None = None) -> dict:
    e = y - forecast
    out = {"rmse": float(np.sqrt(np.mean(e ** 2))), "mae": float(np.mean(np.abs(e))), "n": int(len(y))}
    if log_score is not None:
        out["log_score"] = float(np.mean(log_score))
    return out


def diebold_mariano(loss_a: np.ndarray, loss_b: np.ndarray, h: int = 1) -> dict:
    """DM test of equal expected loss for forecast a against forecast b (d = loss_a - loss_b).

    Long-run variance by Newey-West (Bartlett) with lag h - 1, Harvey-Leybourne-Newbold
    small-sample correction, Student-t with T - 1 degrees of freedom. Negative statistics favour a.
    """
    d = np.asarray(loss_a, float) - np.asarray(loss_b, float)
    T = len(d)
    dc = d - d.mean()
    lrv = np.dot(dc, dc) / T
    for k in range(1, h):
        lrv += 2 * (1 - k / h) * np.dot(dc[k:], dc[:-k]) / T
    if lrv <= 0:
        return {"stat": float("nan"), "p_value": float("nan"), "mean_diff": float(d.mean()), "T": T}
    dm = d.mean() / np.sqrt(lrv / T)
    hln = dm * np.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    p = 2 * stats.t.sf(abs(hln), df=T - 1)
    return {"stat": float(hln), "p_value": float(p), "mean_diff": float(d.mean()), "T": T}


def wrong_days(pred: np.ndarray, k_next: np.ndarray, K: int) -> dict:
    """Days on which the forecast label (most likely regime) differs from the KNS label, in all
    and per realised regime."""
    wrong = pred != k_next
    out = {"days": int(len(k_next)), "wrong": int(wrong.sum()), "wrong_share": float(wrong.mean())}
    for j in range(K):
        m = k_next == j
        out[f"wrong_in_regime{j}"] = int(wrong[m].sum())
        out[f"days_in_regime{j}"] = int(m.sum())
    return out


def switch_lags(pred: np.ndarray, k_next: np.ndarray, first_is_switch: bool = False) -> list[dict]:
    """Detection lag of every regime episode that starts inside the sample.

    An episode is a maximal run of days with the same KNS label r; it starts at the first day t0
    of the run. The lag is the number of days from t0 until the forecast label first equals r
    (0: the forecast made the day before already named r). If the forecast never names r before
    the episode ends, the episode is missed and lag is None (``length`` days elapsed unseen).
    """
    k_next, pred = np.asarray(k_next), np.asarray(pred)
    starts = np.flatnonzero(np.diff(k_next)) + 1
    if first_is_switch:
        starts = np.r_[0, starts]
    ends = np.r_[starts[1:], len(k_next)]
    out = []
    for t0, t1 in zip(starts, ends):
        r = int(k_next[t0])
        hit = np.flatnonzero(pred[t0:t1] == r)
        out.append({"start_row": int(t0), "regime": r, "from_regime": int(k_next[t0 - 1]) if t0 else None,
                    "length": int(t1 - t0), "lag": int(hit[0]) if len(hit) else None})
    return out


def lag_summary(episodes: list[dict]) -> dict:
    """Mean, median and max lag over detected episodes, and the number missed."""
    lags = np.array([e["lag"] for e in episodes if e["lag"] is not None], dtype=float)
    return {"episodes": len(episodes), "detected": int(len(lags)), "missed": len(episodes) - int(len(lags)),
            "mean_lag": float(lags.mean()) if len(lags) else float("nan"),
            "median_lag": float(np.median(lags)) if len(lags) else float("nan"),
            "max_lag": int(lags.max()) if len(lags) else None,
            "caught_by_day1": int(np.sum(lags <= 1))}

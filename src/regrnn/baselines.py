"""Baselines (proposal §6), aligned with the network's rows: row t uses data dated <= t and
forecasts day t + 1.

Return forecasts (arrays of length N = len(series) - 1, one per row):
    zero_forecast, mean_forecast, arma_forecast, msar_forecast
Regime forecasts (arrays [N, K] of probabilities for k_{t+1}):
    kns_forecast (= xi_{t+1|t}), persistence_forecast, chain_forecast, logistic_forecast

ARMA and MS-AR use statsmodels (the package runs on the owner's machine, not in the sandbox).
Parameters are estimated on training rows only and then held fixed for validation and test.
"""

from __future__ import annotations

import itertools
import warnings
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import log_softmax
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.regime_switching.markov_autoregression import MarkovAutoregression

from regrnn.kns import counted_chain


# ------------------------------------------------------------------ returns
def zero_forecast(n_rows: int) -> np.ndarray:
    return np.zeros(n_rows)


def mean_forecast(y_next: np.ndarray, train_rows: np.ndarray) -> np.ndarray:
    return np.full(len(y_next), float(np.mean(y_next[train_rows])))


@dataclass
class ArmaFit:
    order: tuple[int, int]
    forecast: np.ndarray            # [N]: forecast of series[t + 1] made at t
    val_mse: float
    table: dict[tuple[int, int], float]


def _one_step(series: np.ndarray, n_train_obs: int, order: tuple[int, int]) -> np.ndarray:
    """Fit ARMA(p, q) with a constant on series[:n_train_obs], then one-step forecasts over the
    whole series with the parameters fixed: element t is E[series[t+1] | series[:t+1]]."""
    p, q = order
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = ARIMA(series[:n_train_obs], order=(p, 0, q), trend="c").fit()
        full = fit.apply(series, refit=False)
    pred = np.asarray(full.fittedvalues)            # pred[t] = E[series[t] | series[:t]]
    return pred[1:]                                  # align: row t forecasts series[t + 1]


def arma_forecast(series: np.ndarray, train_rows: np.ndarray, val_rows: np.ndarray,
                  max_p: int = 3, max_q: int = 3) -> ArmaFit:
    """ARMA(p, q), p, q <= 3, order chosen by validation MSE of one-step forecasts."""
    n_train_obs = int(train_rows.max()) + 2          # rows 0..T-1 use series up to T (targets)
    y_next = series[1:]
    table, best = {}, None
    for order in itertools.product(range(max_p + 1), range(max_q + 1)):
        try:
            f = _one_step(series, n_train_obs, order)
        except Exception:
            continue
        mse = float(np.mean((y_next[val_rows] - f[val_rows]) ** 2))
        table[order] = mse
        if best is None or mse < best[1]:
            best = (order, mse, f)
    return ArmaFit(best[0], best[2], best[1], table)


@dataclass
class MsarFit:
    k_regimes: int
    order: int
    forecast: np.ndarray
    val_mse: float
    params: np.ndarray


def msar_forecast(series: np.ndarray, train_rows: np.ndarray, val_rows: np.ndarray,
                  k_regimes: int = 2, orders: tuple[int, ...] = (1, 2), search_reps: int = 10,
                  seed: int = 0) -> MsarFit:
    """Hamilton MS-AR(p): switching constant, AR coefficients and variance; p chosen by validation
    MSE. Forecast at t: sum_j P(s_{t+1} = j | data <= t) (c_j + sum_i a_{j,i} y_{t+1-i})."""
    n_train_obs = int(train_rows.max()) + 2
    y_next = series[1:]
    best = None
    for p in orders:
        np.random.seed(seed)                         # statsmodels' search_reps uses the global RNG
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mod = MarkovAutoregression(series[:n_train_obs], k_regimes=k_regimes, order=p,
                                       switching_ar=True, switching_variance=True)
            fit = mod.fit(search_reps=search_reps, disp=False)
            full = MarkovAutoregression(series, k_regimes=k_regimes, order=p,
                                        switching_ar=True, switching_variance=True)
            # predict(): one-step E[y_t | data < t] with predicted regime probabilities; first p
            # observations are conditioning values and have no forecast.
            pred = np.asarray(full.predict(fit.params, probabilities="predicted"))
        f = np.full(len(series), np.nan)
        f[p:] = pred
        f = f[1:]                                    # row t forecasts series[t + 1]
        f[np.isnan(f)] = float(np.mean(series[:n_train_obs]))
        mse = float(np.mean((y_next[val_rows] - f[val_rows]) ** 2))
        if best is None or mse < best.val_mse:
            best = MsarFit(k_regimes, p, f, mse, np.asarray(fit.params))
    return best


# ------------------------------------------------------------------ regimes
def kns_forecast(xi_pred: np.ndarray) -> np.ndarray:
    """The KNS model's own one-day-ahead forecast xi_{t+1|t} (the network's starting point)."""
    return np.asarray(xi_pred, dtype=float)


def persistence_forecast(xi_filt: np.ndarray, eps: float = 1e-3) -> np.ndarray:
    """Probability 1 - eps on today's most likely regime, eps shared by the others."""
    K = xi_filt.shape[1]
    today = np.argmax(xi_filt, axis=1)
    out = np.full(xi_filt.shape, eps / (K - 1))
    out[np.arange(len(today)), today] = 1 - eps
    return out


def chain_forecast(xi_filt: np.ndarray, k_train_path: np.ndarray, K: int) -> np.ndarray:
    """Markov chain counted on training labels (+0.5), row of today's most likely regime."""
    P = counted_chain(np.asarray(k_train_path), K)
    return P[np.argmax(xi_filt, axis=1)]


def logistic_forecast(x: np.ndarray, k_next: np.ndarray, train_rows: np.ndarray, K: int,
                      ridge: float = 1e-3) -> np.ndarray:
    """Multinomial logistic regression of k_{t+1} on x_t (with intercept), fitted on training rows."""
    X = np.column_stack([np.ones(len(x)), x])
    Xt, yt = X[train_rows], k_next[train_rows]
    d = X.shape[1]

    def nll(w):
        W = w.reshape(d, K)
        lp = log_softmax(Xt @ W, axis=1)
        val = -lp[np.arange(len(yt)), yt].mean() + ridge * np.sum(W[1:] ** 2)
        grad = Xt.T @ (np.exp(lp) - np.eye(K)[yt]) / len(yt)
        grad[1:] += 2 * ridge * W[1:]
        return val, grad.ravel()

    w = minimize(nll, np.zeros(d * K), jac=True, method="L-BFGS-B").x.reshape(d, K)
    return np.exp(log_softmax(X @ w, axis=1))

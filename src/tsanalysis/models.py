"""Models fitted to the (stationary) series: ARMA order by BIC, GARCH(1,1) and Markov-switching variance."""

from __future__ import annotations

import itertools
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd


# ----------------------------------------------------------------------------- ARMA
@dataclass
class ArmaResult:
    order: tuple[int, int]
    bic: float
    table: pd.DataFrame            # every candidate with its BIC
    resid: pd.Series
    params: pd.Series


def select_arma(y: pd.Series, max_p: int = 2, max_q: int = 2) -> ArmaResult | None:
    """Fit ARMA(p, q) with a constant for p, q <= 2 and keep the lowest BIC."""
    from statsmodels.tsa.arima.model import ARIMA

    a = y.to_numpy(float)
    rows, best = [], None
    for p, q in itertools.product(range(max_p + 1), range(max_q + 1)):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fit = ARIMA(a, order=(p, 0, q), trend="c").fit()
        except Exception:  # noqa: BLE001 - a failed candidate is just skipped
            continue
        rows.append({"ARMA order": f"({p},{q})", "log-likelihood": fit.llf, "AIC": fit.aic, "BIC": fit.bic})
        if best is None or fit.bic < best[1].bic:
            best = ((p, q), fit)
    if best is None:
        return None
    (p, q), fit = best
    table = pd.DataFrame(rows).sort_values("BIC").reset_index(drop=True)
    table["ΔBIC"] = table["BIC"] - table["BIC"].min()
    names = fit.model.param_names
    return ArmaResult((p, q), float(fit.bic), table, pd.Series(fit.resid, index=y.index),
                      pd.Series(fit.params, index=names))


# ----------------------------------------------------------------------------- GARCH
@dataclass
class GarchResult:
    params: pd.Series
    persistence: float
    half_life: float               # observations
    nu: float
    cond_sd: pd.Series             # conditional sd, same units as y
    std_resid: pd.Series
    bic: float


def fit_garch(y: pd.Series) -> GarchResult | None:
    """GARCH(1,1) with a constant mean and Student-t errors (arch package)."""
    from arch import arch_model

    scale = float(np.std(y))
    if scale == 0:
        return None
    k = 1.0 if 0.1 <= scale <= 100 else 1.0 / scale            # keep the optimiser in a good range
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = arch_model(y.to_numpy(float) * k, mean="Constant", vol="GARCH", p=1, q=1, dist="t",
                             rescale=False).fit(disp="off")
    except Exception:  # noqa: BLE001
        return None
    pr = res.params
    pers = float(pr["alpha[1]"] + pr["beta[1]"])
    hl = float(np.log(0.5) / np.log(pers)) if 0 < pers < 1 else float("inf")
    sd = pd.Series(res.conditional_volatility / k, index=y.index)
    z = pd.Series(res.std_resid, index=y.index)
    return GarchResult(pr, pers, hl, float(pr.get("nu", np.nan)), sd, z, float(res.bic))


# ----------------------------------------------------------------------------- regimes
@dataclass
class RegimeResult:
    k: int
    names: list[str]
    sigma: np.ndarray              # regime sd, same units as y, ascending
    mean: float
    P: np.ndarray                  # P[i, j] = p(regime j tomorrow | regime i today)
    durations: np.ndarray          # expected spell length, in observations
    stationary: np.ndarray
    smoothed: pd.DataFrame         # smoothed probabilities, columns = names
    filtered: pd.DataFrame
    labels: pd.Series              # most likely regime per observation
    loglik: float


REGIME_NAMES = {2: ["Calm", "Turbulent"], 3: ["Calm", "Turbulent", "Crisis"]}


def fit_regimes(y: pd.Series, k: int = 2, seed: int = 0) -> RegimeResult | None:
    """Markov-switching variance model (Hamilton, 1989; Kim, Nelson & Startz, 1998):

        y_t = m + sigma_{s_t} e_t,  s_t a k-state Markov chain.

    Fitted on the standardised series for numerical stability, then mapped back. Regimes are
    ordered by variance, lowest first.
    """
    from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression

    a = y.to_numpy(float)
    mu, sd = a.mean(), a.std()
    z = (a - mu) / sd
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            np.random.seed(seed)
            mod = MarkovRegression(z, k_regimes=k, trend="c", switching_trend=False, switching_variance=True)
            res = mod.fit(search_reps=10, disp=False)
    except Exception:  # noqa: BLE001
        return None
    params = pd.Series(np.asarray(res.params), index=res.model.param_names)
    var = np.array([params[f"sigma2[{i}]"] for i in range(k)])
    order = np.argsort(var)
    # statsmodels: regime_transition[j, i] = p(s_t = j | s_{t-1} = i)
    T = np.asarray(res.regime_transition)[:, :, 0]
    P = T.T[np.ix_(order, order)]
    sm = np.asarray(res.smoothed_marginal_probabilities)[:, order]
    fl = np.asarray(res.filtered_marginal_probabilities)[:, order]
    names = REGIME_NAMES.get(k, [f"Regime {i + 1}" for i in range(k)])
    with np.errstate(divide="ignore"):
        dur = 1.0 / (1.0 - np.diag(P))
    w, v = np.linalg.eig(P.T)
    pi = np.real(v[:, np.argmin(np.abs(w - 1))])
    pi = pi / pi.sum()
    smoothed = pd.DataFrame(sm, index=y.index, columns=names)
    return RegimeResult(k, names, np.sqrt(var[order]) * sd, float(mu + params["const"] * sd), P, dur, pi,
                        smoothed, pd.DataFrame(fl, index=y.index, columns=names),
                        pd.Series(np.array(names)[sm.argmax(1)], index=y.index), float(res.llf))

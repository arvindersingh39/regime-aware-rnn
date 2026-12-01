"""Descriptive statistics and hypothesis tests, each returned with a plain-language decision."""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats as st

from .load import SeriesInfo

ALPHA = 0.05


def default_lags(info: SeriesInfo) -> int:
    """Number of autocorrelation lags to show: about two seasonal cycles, capped at a quarter of the sample."""
    base = {"intraday": 2 * (info.freq.season or 20), "hourly": 48, "business-daily": 40, "daily": 40,
            "weekly": 52, "monthly": 36, "quarterly": 16, "yearly": 20}.get(info.freq.key, 30)
    return int(max(5, min(base, len(info.y) // 4)))


def ljung_box_lag(info: SeriesInfo) -> int:
    """Lag for the headline Ljung-Box test: 10, or two seasons for short seasonal cycles (as in the coursework)."""
    s = info.freq.season
    lag = 2 * s if s and 2 * s <= 24 else 10
    return int(max(1, min(lag, len(info.y) // 5)))


# ----------------------------------------------------------------------------- summary
def summary(v: pd.Series) -> dict:
    a = v.to_numpy(float)
    jb = st.jarque_bera(a)
    return {"n": len(a), "mean": float(a.mean()), "sd": float(a.std(ddof=1)), "min": float(a.min()),
            "median": float(np.median(a)), "max": float(a.max()), "skewness": float(st.skew(a)),
            "excess_kurtosis": float(st.kurtosis(a)), "jb_stat": float(jb.statistic), "jb_p": float(jb.pvalue)}


# ----------------------------------------------------------------------------- tests
@dataclass
class TestResult:
    test: str
    null: str
    statistic: float
    p_value: float
    reject: bool
    conclusion: str
    p_bound: str = ""          # "<" or ">" when the p-value is a table bound

    def __post_init__(self):
        self.statistic, self.p_value, self.reject = float(self.statistic), float(self.p_value), bool(self.reject)

    def p_text(self) -> str:
        return fmt_p(self.p_value, self.p_bound)

    def row(self) -> dict:
        return {"Test": self.test, "H0": self.null, "Statistic": self.statistic, "p-value": self.p_text(),
                "Decision (5%)": "Reject H0" if self.reject else "Do not reject H0", "Conclusion": self.conclusion}


def fmt_p(p: float, bound: str = "") -> str:
    if bound:
        return f"{bound} {p:.2f}"
    if not np.isfinite(p):
        return "n/a"
    if p < 1e-3:
        return "< 0.001"
    return f"{p:.3f}" if p < 0.995 else "> 0.99"


def unit_root_tests(v: pd.Series) -> list[TestResult]:
    """ADF, Phillips-Perron and KPSS with a constant. ADF/PP: H0 unit root. KPSS: H0 stationary."""
    from arch.unitroot import ADF, KPSS, PhillipsPerron

    a = v.to_numpy(float)
    out = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        adf = ADF(a, trend="c", method="aic")
        out.append(TestResult(f"Augmented Dickey–Fuller ({adf.lags} lag{'s' if adf.lags != 1 else ''})", "Unit root (non-stationary)",
                              float(adf.stat), float(adf.pvalue), adf.pvalue < ALPHA,
                              "stationary" if adf.pvalue < ALPHA else "unit root not rejected"))
        pp = PhillipsPerron(a, trend="c")
        out.append(TestResult(f"Phillips–Perron Z(t) (lag {pp.lags})", "Unit root (non-stationary)",
                              float(pp.stat), float(pp.pvalue), pp.pvalue < ALPHA,
                              "stationary" if pp.pvalue < ALPHA else "unit root not rejected"))
        kp = KPSS(a, trend="c")
        p = float(kp.pvalue)
        bound = "<" if p <= 0.0101 else (">" if p >= 0.0999 else "")
        p = min(max(p, 0.01), 0.10) if bound else p
        out.append(TestResult(f"KPSS, level (lag {kp.lags})", "Stationary", float(kp.stat), p, kp.pvalue < ALPHA,
                              "non-stationary" if kp.pvalue < ALPHA else "stationary", bound))
    return out


def stationarity_verdict(tests: list[TestResult]) -> str:
    adf, pp, kp = tests
    unit_root_rejected = adf.reject and pp.reject
    if unit_root_rejected and not kp.reject:
        return "stationary: ADF and PP reject a unit root and KPSS does not reject stationarity"
    if not adf.reject and not pp.reject and kp.reject:
        return "non-stationary: no test rejects a unit root and KPSS rejects stationarity"
    if unit_root_rejected and kp.reject:
        return ("mixed evidence: ADF and PP reject a unit root but KPSS rejects stationarity, "
                "which often points to a slowly changing mean or long memory")
    return "mixed evidence: the unit-root tests disagree"


def arch_lm(v: pd.Series, lags: int = 12) -> TestResult:
    """Engle's ARCH-LM test: regress squared deviations on their own lags; LM = n R^2 ~ chi2(lags)."""
    from statsmodels.stats.diagnostic import het_arch

    a = v.to_numpy(float)
    lags = int(max(1, min(lags, len(a) // 10)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lm, p, _, _ = het_arch(a - a.mean(), nlags=lags)
    return TestResult(f"ARCH-LM ({lags} lags)", "Constant conditional variance", float(lm), float(p), p < ALPHA,
                      "variance clusters (ARCH effects)" if p < ALPHA else "no evidence of ARCH effects")


def ljung_box(v: pd.Series, lag: int, squared: bool = False, label: str | None = None) -> TestResult:
    from statsmodels.stats.diagnostic import acorr_ljungbox

    a = v.to_numpy(float)
    a = (a - a.mean()) ** 2 if squared else a
    r = acorr_ljungbox(a, lags=[lag], return_df=True)
    q, p = float(r["lb_stat"].iloc[0]), float(r["lb_pvalue"].iloc[0])
    what = label or ("squared values" if squared else "values")
    return TestResult(f"Ljung–Box Q({lag}) on {what}", "No autocorrelation up to lag " + str(lag), q, p, p < ALPHA,
                      ("autocorrelated" if p < ALPHA else "no evidence of autocorrelation"))


def ljung_box_curve(v: pd.Series, max_lag: int, squared: bool = False) -> np.ndarray:
    from statsmodels.stats.diagnostic import acorr_ljungbox

    a = v.to_numpy(float)
    a = (a - a.mean()) ** 2 if squared else a
    return acorr_ljungbox(a, lags=list(range(1, max_lag + 1)), return_df=True)["lb_pvalue"].to_numpy()


# ----------------------------------------------------------------------------- seasonality
def season_positions(info: SeriesInfo, idx: pd.Index) -> tuple[np.ndarray, list[str]] | None:
    """Position of each observation within its natural cycle, with display labels."""
    if not isinstance(idx, pd.DatetimeIndex):
        return None
    k = info.freq.key
    if k in ("business-daily", "daily"):
        pos = idx.dayofweek.to_numpy()
        names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
        used = sorted(set(pos))
        return np.searchsorted(used, pos), [names[i] for i in used]
    if k == "monthly":
        return idx.month.to_numpy() - 1, ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct",
                                          "Nov", "Dec"]
    if k == "quarterly":
        return idx.quarter.to_numpy() - 1, ["Q1", "Q2", "Q3", "Q4"]
    if k == "hourly":
        return idx.hour.to_numpy(), [f"{h:02d}" for h in range(24)]
    if k == "weekly":
        w = np.minimum(idx.isocalendar().week.to_numpy(int), 52) - 1
        return w, [str(i + 1) if (i % 4 == 0) else "" for i in range(52)]
    if k == "intraday":
        mins = (idx.hour * 60 + idx.minute).to_numpy()
        used = np.unique(mins)
        return np.searchsorted(used, mins), [f"{m // 60:02d}:{m % 60:02d}" for m in used]
    return None


@dataclass
class Seasonality:
    period: int
    name: str
    strength: float                 # STL seasonal strength F_s in [0, 1]
    trend_strength: float
    test: TestResult | None         # Kruskal-Wallis across positions in the cycle
    seasonal: bool
    stl: object                     # statsmodels DecomposeResult
    on: str                         # which series STL was run on


def seasonality(info: SeriesInfo) -> Seasonality | None:
    """STL strength (Wang, Smith & Hyndman) plus a Kruskal-Wallis test across seasonal positions.

    A cycle counts as seasonal when F_s >= 0.64 and the group test rejects at 5% (the coursework rule).
    """
    from statsmodels.tsa.seasonal import STL

    s = info.freq.season
    if not s or s < 2:
        return None
    # level series: look at log level (positive) or level; change series: at the series itself
    if info.differenced:
        base = np.log(info.x) if (info.x > 0).all() else info.x
        on = "log level" if (info.x > 0).all() else "level"
    else:
        base, on = info.y, info.y_label
    if len(base) < 2 * s + 1:
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = STL(base.to_numpy(float), period=s, robust=True).fit()
    R, S, T = res.resid, res.seasonal, res.trend
    fs = float(max(0.0, 1 - np.var(R) / np.var(S + R)))
    ft = float(max(0.0, 1 - np.var(R) / np.var(T + R)))
    test = None
    pos = season_positions(info, info.y.index)
    if pos is not None:
        p_idx, _ = pos
        groups = [info.y.to_numpy()[p_idx == g] for g in np.unique(p_idx)]
        groups = [g for g in groups if len(g) >= 3]
        if len(groups) >= 2:
            h, p = st.kruskal(*groups)
            test = TestResult(f"Kruskal–Wallis across {info.freq.season_name}", "Same distribution in every position",
                              float(h), float(p), p < ALPHA,
                              "differs across the cycle" if p < ALPHA else "no difference across the cycle")
    seasonal = bool(fs >= 0.64 and (test is None or test.reject))
    return Seasonality(s, info.freq.season_name or f"period {s}", fs, ft, test, seasonal, res, on)

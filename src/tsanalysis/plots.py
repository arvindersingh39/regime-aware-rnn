"""Figures. Every label, tick format, window and line weight is derived from the series itself.

- Date axes use a concise locator, so a 40-year daily series shows years, a 2-week hourly series
  shows days and hours, and a series without dates shows observation numbers.
- Lags are labelled in the series' own unit ("Lag (months)", "Lag (trading days)").
- The rolling window and annualisation follow the frequency (21 trading days, 13 weeks, 12 months ...).
- Line weight and markers follow the length, so short series show their points and long ones stay legible.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats as st  # noqa: E402

from .load import SeriesInfo  # noqa: E402

INK = "#1F2A36"
BLUE = "#34527A"
MID = "#8EA6C2"
LIGHT = "#D6DEE8"
RED = "#B2182B"
BAND = "#2166AC"
REGIME_COLS = {2: [LIGHT, BLUE], 3: [LIGHT, MID, BLUE]}

STYLE = {
    "figure.dpi": 100, "savefig.dpi": 160, "savefig.bbox": "tight",
    "font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "normal", "axes.labelsize": 10,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#444444",
    "axes.linewidth": 0.8, "xtick.direction": "out", "ytick.direction": "out",
    "xtick.color": "#333333", "ytick.color": "#333333", "axes.grid": False,
    "legend.frameon": False, "axes.titlelocation": "left",
}


# ----------------------------------------------------------------------------- helpers
def _lw(n: int) -> float:
    return 1.3 if n < 150 else 0.9 if n < 1500 else 0.6 if n < 6000 else 0.4


def _marker(n: int) -> dict:
    return {"marker": "o", "markersize": 3} if n <= 80 else {}


def _x(info: SeriesInfo, s: pd.Series):
    return s.index if info.has_dates else np.arange(len(s))


def _date_axis(ax, info: SeriesInfo, last: bool = True) -> None:
    label = "Observation"
    if info.has_dates:
        idx = info.x.index
        span = (idx[-1] - idx[0]).total_seconds() / 86_400
        loc = mdates.AutoDateLocator(minticks=4, maxticks=10)
        ax.xaxis.set_major_locator(loc)
        years = sorted({idx[0].year, idx[-1].year})
        year_txt = str(years[0]) if len(years) == 1 else f"{years[0]}–{years[-1]}"
        if span <= 3:                                   # a few days: clock times, date underneath
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M\n%d %b"))
            label = f"Time ({year_txt})"
        elif span <= 120:                               # up to four months: day and month on every tick
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
            label = f"Date ({year_txt})"
        else:                                           # longer: concise years / months, chosen by span
            ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc, show_offset=False))
            label = "Date" if span > 3 * 365 else f"Date ({year_txt})"
    if last:
        ax.set_xlabel(label)


def value_label(info: SeriesInfo) -> str:
    return f"{info.name} ({info.units})" if info.units else info.name


def _is_pct_change(info: SeriesInfo) -> bool:
    return info.y_transform == "log-difference ×100" or info.units.strip() == "%"


def roll_label(info: SeriesInfo) -> tuple[str, float]:
    """Label and scale factor for rolling volatility. Annualised only for percentage changes."""
    f = info.freq
    w = f"{f.roll}-{f.unit.replace(' ', '-')}"
    if _is_pct_change(info) and f.periods_per_year:
        return f"Rolling {w} volatility\n(annualised, %)", float(np.sqrt(f.periods_per_year))
    unit = f" ({info.units})" if info.units and not info.differenced else ""
    return f"Rolling {w} sd of\n{info.y_label.lower()}{unit}", 1.0


def subtitle(info: SeriesInfo) -> str:
    return f"{info.freq.label}, {info.span} (n = {info.n:,})"


def _save(fig, path: Path) -> Path:
    fig.savefig(path)
    plt.close(fig)
    return path


# ----------------------------------------------------------------------------- figures
def fig_overview(info: SeriesInfo, path: Path) -> Path:
    """The series, its change (if a level) and rolling volatility, stacked on one time axis."""
    with plt.rc_context(STYLE):
        panels = (["level"] if info.differenced else []) + ["y", "vol"]
        fig, axes = plt.subplots(len(panels), 1, figsize=(10, 2.35 * len(panels) + 0.4), sharex=True)
        n = info.n
        for ax, p in zip(np.atleast_1d(axes), panels):
            if p == "level":
                ax.plot(_x(info, info.x), info.x, color=INK, lw=_lw(n), **_marker(n))
                ax.set_ylabel(value_label(info))
                if (info.x > 0).all() and info.x.max() / info.x.min() > 50:
                    ax.set_yscale("log")
                    ax.set_ylabel(value_label(info) + "\n(log scale)")
            elif p == "y":
                ax.plot(_x(info, info.y), info.y, color=INK, lw=_lw(n), **_marker(n))
                ax.axhline(0 if info.differenced else info.y.mean(), color="#888888", lw=0.6)
                ax.set_ylabel(info.y_name if info.differenced else value_label(info))
            else:
                lab, k = roll_label(info)
                rv = info.y.rolling(info.freq.roll).std() * k
                ax.plot(_x(info, rv), rv, color=BLUE, lw=max(_lw(n), 0.8))
                ax.set_ylabel(lab)
                ax.set_ylim(bottom=0)
        _date_axis(axes[-1], info)
        fig.suptitle(f"{info.dataset}: {'level, change and volatility' if info.differenced else 'series and volatility'}",
                     x=0.01, ha="left", fontsize=12, fontweight="bold")
        axes[0].set_title(subtitle(info), fontsize=10, color="#555555")
        fig.align_ylabels(axes)
        return _save(fig, path)


def fig_distribution(info: SeriesInfo, smry: dict, path: Path) -> Path:
    """Histogram against the fitted normal, and a normal Q-Q plot."""
    v = info.y.to_numpy(float)
    with plt.rc_context(STYLE):
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"width_ratios": [1.6, 1]})
        q1, q3 = np.percentile(v, [25, 75])
        h = 2 * (q3 - q1) / len(v) ** (1 / 3) if q3 > q1 else v.std() / 4
        lo, hi = np.percentile(v, [0.1, 99.9]) if len(v) > 1000 else (v.min(), v.max())
        pad = 0.15 * (hi - lo)
        bins = np.arange(lo - pad, hi + pad + h, h) if h > 0 else 30
        if np.size(bins) > 120:
            bins = 120
        a1.hist(v, bins=bins, density=True, color="#D9D9D9", edgecolor="#555555", lw=0.4)
        xs = np.linspace(lo - pad, hi + pad, 400)
        a1.plot(xs, st.norm.pdf(xs, v.mean(), v.std()), color=BAND, lw=1.6, ls="--", label="Normal, same mean and sd")
        a1.set_xlim(lo - pad, hi + pad)
        a1.set_xlabel(info.y_name if info.differenced else value_label(info))
        a1.set_ylabel("Density")
        a1.legend(loc="upper right", fontsize=9)
        a1.set_title(f"Distribution: skewness {smry['skewness']:.2f}, excess kurtosis {smry['excess_kurtosis']:.2f}")
        (osm, osr), (slope, icpt, _) = st.probplot(v, dist="norm")
        a2.plot(osm, osr, "o", ms=2.2 if len(v) > 500 else 3.5, mfc="none", mec=INK, mew=0.6)
        a2.plot(osm, slope * osm + icpt, color=RED, lw=1.2)
        a2.set_xlabel("Normal quantiles")
        a2.set_ylabel("Sample quantiles")
        a2.set_title("Normal Q–Q plot")
        fig.tight_layout()
        return _save(fig, path)


def _acf_panel(ax, vals: np.ndarray, n: int, title: str, lag_label: str, season: int | None) -> None:
    lags = np.arange(1, len(vals) + 1)
    ax.vlines(lags, 0, vals, color=INK, lw=1.2 if len(vals) <= 60 else 0.8)
    ax.axhline(0, color="#444444", lw=0.6)
    b = 1.96 / np.sqrt(n)
    ax.axhline(b, color=BAND, lw=1, ls="--")
    ax.axhline(-b, color=BAND, lw=1, ls="--")
    if season and season <= len(vals):
        for s in range(season, len(vals) + 1, season):
            ax.axvline(s, color="#BBBBBB", lw=0.6, ls=":", zorder=0)
    ax.set_title(title)
    ax.set_xlabel(lag_label)
    ax.set_xlim(0.3, len(vals) + 0.7)
    lim = max(0.1, 1.15 * np.abs(vals).max(), 1.3 * b)
    ax.set_ylim(-min(lim, 1.05), min(lim, 1.05))


def fig_acf(info: SeriesInfo, lags: int, path: Path) -> Path:
    """ACF and PACF of the series analysed, and the ACF of its squares (volatility clustering)."""
    from statsmodels.tsa.stattools import acf, pacf

    y = info.y.to_numpy(float)
    yc = y - y.mean()
    n = len(y)
    lag_label = f"Lag ({info.freq.plural()})"
    s = info.freq.season if (info.freq.season and info.freq.season <= lags
                             and info.freq.key not in ("business-daily", "daily")) else None
    name = info.y_name if info.differenced else info.name
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.3), sharey=False)
        _acf_panel(axes[0], acf(y, nlags=lags, fft=True)[1:], n, f"ACF: {name.lower()}", lag_label, s)
        _acf_panel(axes[1], pacf(y, nlags=lags, method="ywm")[1:], n, f"PACF: {name.lower()}", lag_label, s)
        _acf_panel(axes[2], acf(yc ** 2, nlags=lags, fft=True)[1:], n, f"ACF: squared {name.lower()}", lag_label, s)
        axes[0].set_ylabel("Autocorrelation")
        fig.tight_layout()
        return _save(fig, path)


def fig_seasonality(info: SeriesInfo, seas, path: Path) -> Path:
    """STL decomposition and the distribution of the series at each position in the cycle."""
    from .stats import season_positions

    res = seas.stl
    idx = info.x.index if seas.on in ("log level", "level") else info.y.index
    with plt.rc_context(STYLE):
        fig = plt.figure(figsize=(12, 6.4))
        gs = fig.add_gridspec(4, 2, width_ratios=[1.7, 1], hspace=0.35, wspace=0.22)
        comps = [("Observed", res.observed), ("Trend", res.trend), ("Seasonal", res.seasonal), ("Remainder", res.resid)]
        xs = idx if info.has_dates else np.arange(len(idx))
        n = len(idx)
        axes = []
        for i, (lab, c) in enumerate(comps):
            ax = fig.add_subplot(gs[i, 0], sharex=axes[0] if axes else None)
            ax.plot(xs, c, color=INK if i < 3 else "#666666", lw=_lw(n))
            ax.set_ylabel(lab)
            if i < 3:
                ax.tick_params(labelbottom=False)
            axes.append(ax)
        _date_axis(axes[-1], info)
        axes[0].set_title(f"STL decomposition of the {seas.on.lower()} (period {seas.period} {info.freq.plural()})")
        ax = fig.add_subplot(gs[:, 1])
        pos = season_positions(info, info.y.index)
        if pos is not None:
            p_idx, names = pos
            groups = [info.y.to_numpy()[p_idx == g] for g in range(len(names))]
            keep = [i for i, g in enumerate(groups) if len(g)]
            ax.boxplot([groups[i] for i in keep], positions=np.arange(len(keep)), widths=0.6, showfliers=False,
                       medianprops={"color": RED}, boxprops={"color": INK}, whiskerprops={"color": INK},
                       capprops={"color": INK})
            ax.set_xticks(np.arange(len(keep)), [names[i] for i in keep],
                          rotation=90 if len(keep) > 12 else 0, fontsize=8 if len(keep) > 12 else 9)
            ax.axhline(np.median(info.y), color="#888888", lw=0.6, ls="--")
            ax.set_xlabel(info.freq.season_name.capitalize())
            ax.set_ylabel(info.y_name if info.differenced else value_label(info))
            ax.set_title(f"By {info.freq.season_name} (outliers hidden)")
        return _save(fig, path)


def fig_garch(info: SeriesInfo, g, path: Path) -> Path:
    """GARCH(1,1) conditional volatility over the absolute change."""
    lab, k = roll_label(info)
    ann = k != 1.0
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(10, 3.2))
        n = len(info.y)
        ax.plot(_x(info, info.y), np.abs(info.y) * k, color="#BBBBBB", lw=_lw(n) * 0.8,
                label=f"|{info.y_label.lower()}|" + (", annualised" if ann else ""))
        ax.plot(_x(info, g.cond_sd), g.cond_sd * k, color=BLUE, lw=max(_lw(n), 0.9),
                label="GARCH(1,1) conditional sd" + (", annualised" if ann else ""))
        ax.set_ylabel("Volatility (annualised, %)" if ann else f"Conditional sd of {info.y_label.lower()}")
        ax.set_ylim(0, np.percentile(np.abs(info.y) * k, 99.8) * 1.1)
        ax.legend(loc="upper left", fontsize=9, ncol=2)
        ax.set_title(f"Conditional volatility: persistence α + β = {g.persistence:.3f}, half-life "
                     f"{g.half_life:.0f} {info.freq.plural(round(g.half_life))}, t errors ν = {g.nu:.1f}")
        _date_axis(ax, info)
        return _save(fig, path)


def fig_ljungbox(info: SeriesInfo, curves: dict[str, np.ndarray], path: Path) -> Path:
    """Ljung-Box p-value at each lag H, as in astsa::sarima() diagnostics."""
    with plt.rc_context(STYLE):
        keys = list(curves)
        fig, axes = plt.subplots(len(keys) // 2, 2, figsize=(10, 2.3 * (len(keys) // 2) + 0.4), squeeze=False)
        for ax, key in zip(axes.ravel(), keys):
            p = curves[key]
            H = np.arange(1, len(p) + 1)
            ax.plot(H, p, "o", mfc="none", mec=INK, ms=4.5, mew=0.9)
            ax.axhline(0.05, color=BAND, ls="--", lw=1)
            ax.set_ylim(-0.03, 1.03)
            ax.set_yticks([0, 0.5, 1])
            ax.set_xlim(0.3, len(p) + 0.7)
            ax.set_title(key)
            ax.set_ylabel("p value")
        for ax in axes[-1]:
            ax.set_xlabel(f"Lag H ({info.freq.plural()})")
        fig.suptitle("p values for the Ljung–Box statistic (dashed line: 0.05)", x=0.01, ha="left",
                     fontsize=11, fontweight="bold")
        fig.tight_layout()
        return _save(fig, path)


def fig_regimes(info: SeriesInfo, rg, path: Path) -> Path:
    """Series with ±2 sd of each regime, and the smoothed regime probabilities stacked below."""
    cols = REGIME_COLS.get(rg.k, plt.cm.Blues(np.linspace(0.2, 0.9, rg.k)))
    with plt.rc_context(STYLE):
        fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 5.2), sharex=True, gridspec_kw={"height_ratios": [1.7, 1]})
        x = _x(info, info.y)
        n = len(info.y)
        a1.plot(x, info.y, color=INK, lw=_lw(n))
        for j in range(rg.k):
            for sgn in (-1, 1):
                a1.axhline(rg.mean + sgn * 2 * rg.sigma[j], color=cols[j] if j else "#9AAAC0", ls="--", lw=1)
        a1.set_ylabel(info.y_name if info.differenced else value_label(info))
        a1.set_title(f"{rg.k}-regime Markov-switching variance: dashed lines are ±2 sd of each regime "
                     f"({', '.join(f'{s:.3g}' for s in rg.sigma)})")
        sm = rg.smoothed.to_numpy()
        cum = np.hstack([np.zeros((n, 1)), np.cumsum(sm, 1)])
        for j in range(rg.k):
            a2.fill_between(x, cum[:, j], cum[:, j + 1], color=cols[j], lw=0, step="mid", label=rg.names[j])
        a2.set_ylim(0, 1)
        a2.set_yticks([0, 0.5, 1])
        a2.set_ylabel("Regime probability\n(smoothed)")
        a2.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=9, handlelength=1.2)
        _date_axis(a2, info)
        fig.align_ylabels([a1, a2])
        fig.tight_layout()
        return _save(fig, path)

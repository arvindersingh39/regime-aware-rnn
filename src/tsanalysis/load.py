"""Read a time series from a file and work out what it is.

`load_series` finds the date and value columns, sorts and cleans the data, detects the sampling
frequency (minutes to years) and decides whether the series is a *level* (a price, an index, a
stock of something) or already a *change* (a return, a growth rate). Every later step, including
every axis label, is driven by the `SeriesInfo` it returns.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd


# ----------------------------------------------------------------------------- frequency
@dataclass(frozen=True)
class Frequency:
    """How often the series is observed, and the analysis settings that follow from it."""

    key: str                    # "minute", "hourly", "business-daily", "daily", "weekly", "monthly", ...
    label: str                  # human-readable, used in titles: "Daily (business days)"
    unit: str                   # one observation, singular: "trading day", "month", ...
    periods_per_year: float | None
    season: int | None          # seasonal period in observations (None if no natural cycle)
    season_name: str | None     # "day of week", "month of year", ...
    roll: int                   # rolling-window length in observations
    date_format: str            # strftime format for dates in titles and tables

    def plural(self, n: int = 2) -> str:
        return self.unit if n == 1 else self.unit + "s"


def _intraday(gap_min: float, per_day: float) -> Frequency:
    m = max(1, int(round(gap_min)))
    unit = "minute" if m == 1 else f"{m}-minute bar"
    per_day = max(per_day, 1.0)
    return Frequency("intraday", f"Intraday ({m}-minute)", unit, 252 * per_day,
                     int(round(per_day)) if per_day >= 4 else None, "time of day",
                     int(round(per_day)), "%d %b %Y %H:%M")


FREQS = {
    "hourly": Frequency("hourly", "Hourly", "hour", 365 * 24, 24, "hour of day", 24, "%d %b %Y %H:%M"),
    "business-daily": Frequency("business-daily", "Daily (business days)", "trading day", 252, 5, "day of week",
                                21, "%d %b %Y"),
    "daily": Frequency("daily", "Daily (calendar days)", "day", 365, 7, "day of week", 30, "%d %b %Y"),
    "weekly": Frequency("weekly", "Weekly", "week", 52, 52, "week of year", 13, "%d %b %Y"),
    "monthly": Frequency("monthly", "Monthly", "month", 12, 12, "month of year", 12, "%b %Y"),
    "quarterly": Frequency("quarterly", "Quarterly", "quarter", 4, 4, "quarter of year", 8, "%b %Y"),
    "yearly": Frequency("yearly", "Yearly", "year", 1, None, None, 5, "%Y"),
    "index": Frequency("index", "Regular (no dates)", "observation", None, None, None, 20, "%d"),
}


def gap_days(index: pd.DatetimeIndex) -> np.ndarray:
    """Gaps between consecutive dates in days, whatever the datetime unit (ns, us, s)."""
    return np.diff(index.values.astype("datetime64[s]").astype(np.int64)) / 86_400.0


def detect_frequency(index: pd.Index) -> tuple[Frequency, float]:
    """Return the detected frequency and the median gap in days (NaN for a plain integer index)."""
    if not isinstance(index, pd.DatetimeIndex):
        return FREQS["index"], float("nan")
    gaps = gap_days(index)
    gaps = gaps[gaps > 0]
    if len(gaps) == 0:
        return FREQS["index"], float("nan")
    g = float(np.median(gaps))
    if g < 0.75 / 24:                                          # under 45 minutes
        per_day = float(pd.Series(1, index=index).groupby(index.normalize()).size().median())
        return _intraday(g * 24 * 60, per_day), g
    if g < 1.5 / 24:
        return FREQS["hourly"], g
    if g < 1.6:
        weekend = np.mean(index.dayofweek >= 5)
        return (FREQS["business-daily"] if weekend < 0.02 else FREQS["daily"]), g
    if g < 10:
        return FREQS["weekly"], g
    if g < 45:
        return FREQS["monthly"], g
    if g < 135:
        return FREQS["quarterly"], g
    if g < 400:
        return FREQS["yearly"], g
    return Frequency("irregular", f"Irregular (median gap {g:.0f} days)", "observation", 365.25 / g, None, None,
                     5, "%Y"), g


# ----------------------------------------------------------------------------- series kind
KINDS = ("level", "change")


@dataclass
class SeriesInfo:
    """Everything later steps need to know about the series."""

    name: str
    units: str
    x: pd.Series                       # the series as given
    freq: Frequency
    median_gap_days: float
    kind: str                          # "level" or "change"
    kind_reason: str
    y: pd.Series                       # the series analysed for dynamics: log-returns (%), differences, or x
    y_name: str                        # e.g. "Log return (%)"
    y_transform: str                   # "log-difference ×100", "first difference", "none"
    notes: list[str] = field(default_factory=list)
    dataset: str = ""                  # display title of the data set (file name), for the report heading

    @property
    def n(self) -> int:
        return len(self.x)

    @property
    def has_dates(self) -> bool:
        return isinstance(self.x.index, pd.DatetimeIndex)

    def fmt_date(self, d) -> str:
        if not self.has_dates:
            return str(d)
        t = pd.Timestamp(d)
        if self.freq.key == "quarterly":
            return f"{t.year} Q{t.quarter}"
        return t.strftime(self.freq.date_format)

    @property
    def differenced(self) -> bool:
        return self.y_transform != "none"

    @property
    def y_label(self) -> str:
        """Name of the analysed series for titles: the change if differenced, else the series itself."""
        return self.y_name if self.differenced else self.name

    @property
    def span(self) -> str:
        return f"{self.fmt_date(self.x.index[0])} – {self.fmt_date(self.x.index[-1])}"


def detect_kind(x: pd.Series) -> tuple[str, str]:
    """Level or change? A change wanders around zero with both signs; a level drifts or stays positive."""
    v = x.to_numpy(float)
    pos = np.all(v > 0)
    both_signs = (v < 0).mean() > 0.05 and (v > 0).mean() > 0.05
    centred = abs(np.mean(v)) < 0.25 * np.std(v)
    t = np.arange(len(v))
    trend = abs(np.corrcoef(t, v)[0, 1]) if np.std(v) > 0 else 0.0
    # lag-1 autocorrelation: a level is highly persistent, a change is not
    r1 = pd.Series(v).autocorr(1) if len(v) > 3 else 0.0
    if both_signs and centred and r1 < 0.9:
        return "change", (f"values take both signs, centred near zero (mean {np.mean(v):.3g}, sd {np.std(v):.3g}) "
                          f"and lag-1 autocorrelation is {r1:.2f}")
    if pos:
        return "level", (f"all values are positive and the series is persistent "
                         f"(lag-1 autocorrelation {r1:.2f}, trend correlation {trend:.2f})")
    return "level", (f"the series is persistent (lag-1 autocorrelation {r1:.2f}) "
                     f"and not centred on zero")


PRICE_WORDS = ("price", "close", "open", "adj", "index", "gdp", "sales", "revenue", "volume", "value", "level",
               "nav", "rate_level", "spx", "spy")


def _is_stationary_level(x: pd.Series) -> bool:
    """KPSS does not reject stationarity and ADF rejects a unit root (as R's ndiffs, plus an ADF check)."""
    from arch.unitroot import ADF, KPSS

    a = x.to_numpy(float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return KPSS(a, trend="c").pvalue >= 0.05 and ADF(a, trend="c", method="aic").pvalue < 0.05


def _transform(x: pd.Series, kind: str, name: str) -> tuple[pd.Series, str, str, str]:
    """Choose the series whose dynamics are analysed. Returns (y, transform, y name, reason)."""
    if kind == "change":
        return x.copy(), "none", name, ""
    v = x.to_numpy(float)
    if _is_stationary_level(x):
        return x.copy(), "none", name, ("The level is already stationary (KPSS does not reject, ADF rejects), "
                                        "so it is analysed without differencing.")
    pricey = any(w in name.lower() for w in PRICE_WORDS)
    if np.all(v > 0) and (v.max() / v.min() >= 2 or pricey):
        why = "the series is positive and grows multiplicatively" if v.max() / v.min() >= 2 else \
              "the name suggests a price or other multiplicative quantity"
        return 100 * np.log(x).diff().dropna(), "log-difference ×100", "Log change (%)", \
            f"The level has a unit root, so it is analysed in log changes (%), because {why}."
    return x.diff().dropna(), "first difference", "Change", \
        "The level has a unit root, so it is analysed in first differences."


# ----------------------------------------------------------------------------- names
UNIT_SUFFIX = {"ppm": "ppm", "mw": "MW", "kw": "kW", "kwh": "kWh", "mwh": "MWh", "usd": "USD", "eur": "EUR",
               "gbp": "GBP", "jpy": "JPY", "c": "°C", "degc": "°C", "f": "°F", "pct": "%", "percent": "%",
               "bn": "billions", "mn": "millions", "mm": "mm", "kg": "kg", "km": "km"}
ACRONYMS = {"gdp", "co2", "sst", "cpi", "usd", "eur", "gbp", "fx", "vix", "spx", "spy", "etf", "nav", "ppi", "ch4", "us", "uk", "eu", "s&p", "sp500", "crsp"}


def pretty_name(raw: str) -> tuple[str, str]:
    """'load_mw' -> ('Load', 'MW'); 'real_gdp' -> ('Real GDP', ''); 'co2_ppm' -> ('CO2', 'ppm')."""
    toks = [t for t in str(raw).replace("-", "_").replace(" ", "_").split("_") if t]
    units = ""
    if len(toks) > 1 and toks[-1].lower() in UNIT_SUFFIX:
        units = UNIT_SUFFIX[toks.pop().lower()]
    words = [t.upper() if t.lower() in ACRONYMS else t.lower() for t in toks] or [str(raw)]
    name = " ".join(words)
    return name[0].upper() + name[1:], units


# ----------------------------------------------------------------------------- reading
def _read_table(path: Path) -> pd.DataFrame:
    suf = path.suffix.lower()
    if suf in (".xlsx", ".xls"):
        return pd.read_excel(path)
    if suf == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path, sep=None, engine="python")


def _find_date_column(df: pd.DataFrame) -> str | None:
    best, best_ok = None, 0.0
    for c in df.columns:
        s = df[c]
        if pd.api.types.is_datetime64_any_dtype(s):
            return c
        if pd.api.types.is_numeric_dtype(s):
            # integers like 19800102 or a column called year/date can still be dates
            name = str(c).lower()
            if name in ("year", "yr") and s.dropna().between(1000, 3000).all():
                return c
            if any(k in name for k in ("date", "dlycaldt", "time")) and s.dropna().between(1e7, 3e7).all():
                return c
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            parsed = pd.to_datetime(s, errors="coerce", format="mixed")
        ok = parsed.notna().mean()
        if ok > best_ok:
            best, best_ok = c, ok
    return best if best_ok >= 0.9 else None


def _parse_dates(s: pd.Series, col: str) -> pd.DatetimeIndex:
    if pd.api.types.is_numeric_dtype(s):
        name = str(col).lower()
        if name in ("year", "yr"):
            return pd.DatetimeIndex(pd.to_datetime(s.astype(int).astype(str), format="%Y"))
        return pd.DatetimeIndex(pd.to_datetime(s.astype("Int64").astype(str), format="%Y%m%d"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pd.DatetimeIndex(pd.to_datetime(s, errors="coerce", format="mixed"))


def load_series(source, date_col: str | None = None, value_col: str | None = None, kind: str = "auto",
                name: str | None = None, units: str = "") -> SeriesInfo:
    """Load a series from a file path, a DataFrame or a Series.

    Parameters
    ----------
    source : path, DataFrame or Series
    date_col, value_col : column names; detected when omitted.
    kind : "auto", "level" or "change".
    name : display name for titles (defaults to the value column).
    units : units of the values, shown on axes (e.g. "USD", "ppm", "%").
    """
    notes: list[str] = []
    dataset = ""
    if isinstance(source, pd.Series):
        df = source.rename(source.name or "value").reset_index()
        if isinstance(source.index, pd.DatetimeIndex):
            date_col = df.columns[0]
        value_col = value_col or df.columns[-1]
    elif isinstance(source, pd.DataFrame):
        df = source.reset_index() if isinstance(source.index, pd.DatetimeIndex) else source.copy()
    else:
        path = Path(source)
        df = _read_table(path)
        dataset = pretty_name(path.stem)[0]

    if date_col is None:
        date_col = _find_date_column(df)
    if value_col is None:
        num = [c for c in df.columns if c != date_col and pd.api.types.is_numeric_dtype(df[c])]
        if not num:
            # numbers stored as text, e.g. with thousands separators
            for c in df.columns:
                if c == date_col:
                    continue
                conv = pd.to_numeric(df[c].astype(str).str.replace(",", ""), errors="coerce")
                if conv.notna().mean() > 0.9:
                    df[c] = conv
                    num.append(c)
        if not num:
            raise ValueError("no numeric column found; pass value_col")
        value_col = max(num, key=lambda c: df[c].notna().sum())
        if len(num) > 1:
            notes.append(f"Several numeric columns found ({', '.join(map(str, num))}); analysed "
                         f"'{value_col}'. Pass value_col to choose another.")
    vals = pd.to_numeric(df[value_col], errors="coerce")

    if date_col is not None:
        idx = _parse_dates(df[date_col], date_col)
        x = pd.Series(vals.to_numpy(float), index=idx, name=str(value_col))
        bad = x.index.isna()
        if bad.any():
            notes.append(f"Dropped {int(bad.sum())} rows whose date could not be read.")
            x = x[~bad]
        if not x.index.is_monotonic_increasing:
            x = x.sort_index()
            notes.append("Rows were not in date order; sorted by date.")
        dup = x.index.duplicated(keep="last")
        if dup.any():
            notes.append(f"Dropped {int(dup.sum())} duplicate dates (kept the last value).")
            x = x[~dup]
    else:
        x = pd.Series(vals.to_numpy(float), name=str(value_col))
        notes.append("No date column found; observations are treated as equally spaced.")

    miss = x.isna().sum()
    if miss:
        notes.append(f"Dropped {int(miss)} missing values.")
        x = x.dropna()
    if len(x) < 20:
        raise ValueError(f"only {len(x)} usable observations; at least 20 are needed")
    if np.std(x.to_numpy()) == 0:
        raise ValueError("the series is constant")

    freq, gap = detect_frequency(x.index)
    if isinstance(x.index, pd.DatetimeIndex) and np.isfinite(gap):
        gaps = gap_days(x.index)
        big = int((gaps > 2.5 * gap).sum()) if freq.key != "business-daily" else int((gaps > 4.5).sum())
        if big:
            notes.append(f"{big} gaps longer than expected for {freq.label.lower()} data; "
                         "the series is analysed as observed, without filling.")

    if kind == "auto":
        kind, reason = detect_kind(x)
    elif kind in KINDS:
        reason = "set by the user"
    else:
        raise ValueError(f"kind must be 'auto', 'level' or 'change', not {kind!r}")
    auto_name, auto_units = pretty_name(value_col)
    name = name or auto_name
    units = units or auto_units
    y, how, y_name, why = _transform(x, kind, str(value_col) + " " + name)
    if why:
        reason += ". " + why.rstrip(".")

    return SeriesInfo(name=name, units=units, x=x, freq=freq, median_gap_days=gap, kind=kind,
                      kind_reason=reason, y=y, y_name=y_name, y_transform=how, notes=notes,
                      dataset=dataset or name)

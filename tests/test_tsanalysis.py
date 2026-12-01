"""Tests for the general time-series analysis package, on synthetic data with known answers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tsanalysis import analyse, detect_frequency, detect_kind, load_series
from tsanalysis.load import pretty_name
from tsanalysis.plots import roll_label


@pytest.mark.parametrize("freq, n, key", [
    ("min", 2000, "intraday"), ("5min", 2000, "intraday"), ("h", 500, "hourly"), ("B", 500, "business-daily"),
    ("D", 500, "daily"), ("W-SUN", 300, "weekly"), ("MS", 200, "monthly"), ("ME", 200, "monthly"),
    ("QS", 80, "quarterly"), ("YS", 60, "yearly"),
])
def test_frequency_detection(freq, n, key):
    idx = pd.date_range("2001-01-01", periods=n, freq=freq)
    f, _ = detect_frequency(idx)
    assert f.key == key


def test_frequency_detection_ignores_datetime_unit():
    idx = pd.date_range("1959-01-01", periods=40, freq="QS").as_unit("us")
    assert detect_frequency(idx)[0].key == "quarterly"


def test_business_days_with_holidays_are_business_daily():
    idx = pd.bdate_range("2010-01-01", periods=600)
    idx = idx.delete(np.arange(10, 600, 50))            # a few holidays
    assert detect_frequency(idx)[0].key == "business-daily"


def test_kind_detection():
    rng = np.random.default_rng(0)
    r = rng.normal(0, 1, 1000)
    assert detect_kind(pd.Series(r))[0] == "change"
    assert detect_kind(pd.Series(100 * np.exp(np.cumsum(r / 100))))[0] == "level"


@pytest.mark.parametrize("raw, name, units", [
    ("load_mw", "Load", "MW"), ("real_gdp", "Real GDP", ""), ("co2_ppm", "CO2", "ppm"), ("sst_c", "SST", "°C"),
    ("Close", "Close", ""), ("return_pct", "Return", "%"),
])
def test_pretty_name(raw, name, units):
    assert pretty_name(raw) == (name, units)


def test_load_integer_dates_and_level_transform(tmp_path):
    rng = np.random.default_rng(1)
    d = pd.bdate_range("2015-01-01", periods=400)
    price = 50 * np.exp(np.cumsum(rng.normal(0, 0.01, len(d))))
    df = pd.DataFrame({"dlycaldt": d.strftime("%Y%m%d").astype(int), "price": price})
    p = tmp_path / "p.csv"
    df.to_csv(p, index=False)
    info = load_series(p)
    assert info.freq.key == "business-daily"
    assert info.kind == "level" and info.y_transform == "log-difference ×100"
    assert len(info.y) == len(info.x) - 1


def test_load_cleans_unsorted_duplicates_and_missing():
    idx = pd.date_range("2020-01-01", periods=60, freq="MS")
    v = np.random.default_rng(2).normal(size=60)
    df = pd.DataFrame({"date": list(idx[::-1]) + [idx[5]], "value": list(v[::-1]) + [9.0]})
    df.loc[3, "value"] = np.nan
    info = load_series(df)
    assert info.x.index.is_monotonic_increasing
    assert not info.x.index.duplicated().any()
    assert len(info.x) == 59
    assert any("duplicate" in n for n in info.notes) and any("missing" in n for n in info.notes)


def test_rolling_label_adapts_to_frequency():
    rng = np.random.default_rng(3)
    m = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.02, 120))),
                  index=pd.date_range("2000-01-01", periods=120, freq="MS"), name="index_level")
    info = load_series(m)
    lab, k = roll_label(info)
    assert "12-month" in lab and "annualised" in lab and k == pytest.approx(np.sqrt(12))


def test_errors():
    with pytest.raises(ValueError, match="constant"):
        load_series(pd.Series(np.ones(50), index=pd.date_range("2000", periods=50, freq="D")))
    with pytest.raises(ValueError, match="at least 20"):
        load_series(pd.Series(np.arange(10.0), index=pd.date_range("2000", periods=10, freq="D")))


def test_analyse_monthly_seasonal_end_to_end(tmp_path):
    rng = np.random.default_rng(4)
    idx = pd.date_range("2005-01-01", periods=144, freq="MS")
    v = 20 + 5 * np.sin(2 * np.pi * idx.month / 12) + rng.normal(0, 0.5, len(idx))
    src = tmp_path / "temperature_monthly.csv"
    pd.DataFrame({"month": idx, "temp_c": v}).to_csv(src, index=False)
    rep = analyse(src, tmp_path / "out", regimes=0)
    md = (tmp_path / "out" / "report.md").read_text()
    assert rep.info.freq.key == "monthly" and rep.info.units == "°C"
    assert "Lag (months)" not in md                     # labels live in figures, not text
    assert rep.results["seasonality"]["seasonal"] is True
    for fig in sorted((tmp_path / "out").glob("fig*.png")):
        assert f"({fig.name})" in md
    assert (tmp_path / "out" / "results.json").exists()


def test_analyse_without_dates(tmp_path):
    v = np.random.default_rng(5).normal(size=80)
    rep = analyse(pd.DataFrame({"x": v}), tmp_path / "out", regimes=0, arma=False)
    assert rep.info.freq.key == "index" and rep.info.kind == "change"
    assert (tmp_path / "out" / "report.md").exists()


def test_regimes_recover_two_variance_levels(tmp_path):
    rng = np.random.default_rng(6)
    s = np.repeat([0, 1, 0, 1, 0], 300)
    y = rng.normal(0, np.where(s == 1, 3.0, 1.0))
    ser = pd.Series(y, index=pd.bdate_range("2010-01-01", periods=len(y)), name="return_pct")
    rep = analyse(ser, tmp_path / "out", regimes=2, arma=False)
    sig = np.asarray(rep.results["regimes"]["sigma"])
    assert sig[1] / sig[0] == pytest.approx(3.0, rel=0.2)


def test_analyse_short_intraday(tmp_path):
    idx = pd.date_range("2024-05-06 09:30", periods=390, freq="min")
    v = 100 + np.cumsum(np.random.default_rng(7).normal(0, 0.02, len(idx)))
    rep = analyse(pd.Series(v, index=idx, name="price"), tmp_path / "out", regimes=0, arma=False)
    assert rep.info.freq.key == "intraday" and rep.info.freq.unit == "minute"
    assert (tmp_path / "out" / "fig01_overview.png").exists()

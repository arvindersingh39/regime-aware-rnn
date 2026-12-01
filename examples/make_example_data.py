"""Write the example series used to show that `tsanalysis` adapts to any frequency and length.

Public-domain datasets bundled with statsmodels, plus two simulated series. Run from the repo root:

    python examples/make_example_data.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

OUT = Path(__file__).resolve().parent / "data"
OUT.mkdir(exist_ok=True)

# Weekly: atmospheric CO2 at Mauna Loa, 1958-2001 (ppm)
co2 = sm.datasets.co2.load_pandas().data["co2"].interpolate()
co2.rename_axis("date").rename("co2_ppm").to_frame().to_csv(OUT / "co2_weekly.csv")

# Monthly: El Nino sea-surface temperature, 1950-2010 (deg C), reshaped from a year x month table
el = sm.datasets.elnino.load_pandas().data
months = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]
long = el.melt(id_vars="YEAR", value_vars=months, var_name="month", value_name="sst_c")
long["date"] = pd.to_datetime(long["YEAR"].astype(int).astype(str) + "-" + long["month"], format="%Y-%b")
long.sort_values("date")[["date", "sst_c"]].to_csv(OUT / "elnino_monthly.csv", index=False)

# Quarterly: US real GDP, 1959-2009 (billions of chained 2005 dollars)
md = sm.datasets.macrodata.load_pandas().data
q = pd.PeriodIndex.from_fields(year=md["year"].astype(int), quarter=md["quarter"].astype(int), freq="Q")
pd.DataFrame({"quarter_start": q.to_timestamp(), "real_gdp": md["realgdp"]}).to_csv(OUT / "us_gdp_quarterly.csv",
                                                                                   index=False)

# Yearly: sunspot numbers, 1700-2008
ss = sm.datasets.sunspots.load_pandas().data
ss.rename(columns={"YEAR": "year", "SUNACTIVITY": "sunspots"}).assign(year=lambda d: d.year.astype(int)).to_csv(
    OUT / "sunspots_yearly.csv", index=False)

# Business-daily: simulated returns with three variance regimes (calm / turbulent / crisis), 2000-2023
rng = np.random.default_rng(7)
dates = pd.bdate_range("2000-01-03", "2023-12-29")
P = np.array([[0.985, 0.014, 0.001], [0.02, 0.97, 0.01], [0.002, 0.04, 0.958]])
sig = np.array([0.6, 1.1, 2.8])
s = np.zeros(len(dates), int)
for t in range(1, len(dates)):
    s[t] = rng.choice(3, p=P[s[t - 1]])
r = 0.03 + sig[s] * rng.standard_t(6, len(dates)) / np.sqrt(6 / 4)
price = 100 * np.exp(np.cumsum(r / 100))
pd.DataFrame({"date": dates.strftime("%Y-%m-%d"), "close": price.round(4)}).to_csv(
    OUT / "simulated_regime_prices_daily.csv", index=False)

# Hourly: simulated electricity-style load with daily and weekly cycles, 8 weeks
idx = pd.date_range("2024-03-04", periods=24 * 7 * 8, freq="h")
h, dow = idx.hour.to_numpy(), idx.dayofweek.to_numpy()
load = (50 + 12 * np.sin((h - 7) / 24 * 2 * np.pi) + np.where(dow >= 5, -8, 0)
        + np.cumsum(rng.normal(0, 0.4, len(idx))) + rng.normal(0, 1.5, len(idx)))
pd.DataFrame({"timestamp": idx, "load_mw": load.round(2)}).to_csv(OUT / "simulated_load_hourly.csv", index=False)

for f in sorted(OUT.glob("*.csv")):
    print(f"{f.name:40s} {sum(1 for _ in open(f)) - 1:>6} rows")

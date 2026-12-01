# Examples for `tsanalysis`

`data/` holds the input series and `reports/` the reports generated from them. Recreate both with:

```bash
python examples/make_example_data.py
for f in examples/data/*.csv; do tsanalysis "$f" --out "examples/reports/$(basename "$f" .csv)"; done
tsanalysis examples/data/simulated_regime_prices_daily.csv \
    --out examples/reports/simulated_regime_prices_daily --regimes 3
```

| Series | Source | Frequency | What it shows |
|---|---|---|---|
| `co2_weekly.csv` | Mauna Loa CO₂, statsmodels | Weekly, 1958–2001 | Trend + strong 52-week seasonality; unit root, so analysed in differences |
| `elnino_monthly.csv` | El Niño SST, statsmodels | Monthly, 1950–2010 | Stationary level with a 12-month cycle |
| `us_gdp_quarterly.csv` | US real GDP, statsmodels | Quarterly, 1959–2009 | Growing level analysed in log changes; dates shown as 1959 Q1 |
| `sunspots_yearly.csv` | Sunspot numbers, statsmodels | Yearly, 1700–2008 | No seasonal cycle at yearly frequency; `year` column read as dates |
| `simulated_load_hourly.csv` | Simulated | Hourly, 8 weeks | Short span: day–month ticks, 24-hour cycle |
| `simulated_regime_prices_daily.csv` | Simulated, 3 variance regimes | Business-daily, 2000–2023 | Fat tails, GARCH and a 3-regime fit that recovers the simulated regimes |

`reports/sp500_crsp/` was generated from the licensed CRSP file (not included) with
`tsanalysis data/sp500_daily_returns.csv --name "S&P 500 daily return" --regimes 3`.

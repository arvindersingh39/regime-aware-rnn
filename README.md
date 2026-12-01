# Regime-aware RNN for Time-series Forecasting

[![CI](https://github.com/arvindersingh39/regime-aware-rnn/actions/workflows/ci.yml/badge.svg)](https://github.com/arvindersingh39/regime-aware-rnn/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![R](https://img.shields.io/badge/R-fGarch-276DC3)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

A research project on forecasting the **volatility of S&P 500 daily returns** with a recurrent network that
knows which market regime it is in. Three variance regimes (calm, turbulent, crisis) are estimated with a
Markov-switching model; the RNN keeps one set of recurrent weights per regime and mixes them by the
real-time regime probabilities, following the *Markovian RNN* of Ilhan et al. (2023). It is compared with
ARCH, GARCH, ARMA–GARCH and a plain RNN on 46 years of daily returns (1980–2025) and on the paper's three
synthetic regime-switching sets.

The repository also ships **`tsanalysis`**, a general tool that runs the same analysis on *any* uploaded time
series, minutes to years, and adapts every plot label, window and lag to the data
([jump to it](#general-time-series-analysis-tsanalysis)).

![S&P 500 daily log returns, 1980–2025](docs/images/fig_returns.png)

---

## Key findings

| | Finding | Evidence |
|---|---|---|
| 1 | **Returns are stationary in mean, but their variance switches between regimes.** | ADF and PP reject a unit root (p < 0.01); KPSS does not reject stationarity (p > 0.10); ARCH-LM = 1,368 (p ≈ 0). |
| 2 | **Within a regime, variance is roughly constant.** | Three regimes with daily sd 0.61%, 1.13% and 2.87% (≈ 10%, 18% and 46% a year), each lasting 28–59 days on average. |
| 3 | **The regime-aware RNN beats ARCH/GARCH on volatility forecasting.** | Test QLIKE 0.606 vs 0.743–0.754 for the GARCH family, Diebold–Mariano p ≤ 0.002. |
| 4 | **It works best when regimes are real switches.** | On synthetic set S1 (deterministic regime switches) RMSE 0.114 vs 0.143 for the plain RNN, and 0.18 vs 0.34 just after a switch. |
| 5 | **The gain over a plain RNN on the S&P is not significant.** | Test QLIKE 0.606 vs 0.631, p = 0.19; on validation and on crisis days the plain RNN is slightly ahead. |

Out of sample, both RNNs also leave no volatility clustering in their residuals, while all three GARCH-family
models do (Ljung–Box on squared residuals, test p = 0.63 and 0.74 vs 0.026–0.035). Full results, every table
and the honest caveats are in **[docs/findings.md](docs/findings.md)**.

---

## 1. Properties of financial time series

Daily log returns of the S&P 500 (CRSP, 1980–2025, n = 11,595) show the classic stylised facts: almost no
autocorrelation in returns, strong and slowly decaying autocorrelation in squared returns, fat tails (excess
kurtosis ≈ 19) and volatility that comes in bursts.

<p align="center">
  <img src="docs/images/fig_volatility.png" width="49%" alt="Rolling volatility">
  <img src="docs/images/fig_acf.png" width="49%" alt="ACF of returns and squared returns">
</p>

![Stationarity tests](docs/images/fig_stationarity_table.png)

## 2. Forecasting models

All models are fitted on **1982–2014** (8,323 days), tuned on **2015–2023** and scored once on **2024–2025**
(501 days). Benchmark orders were chosen by BIC on the training years with Student-t errors:
**ARCH(11)**, **GARCH(2,1)** (persistence 0.992) and **ARMA(1,1)–GARCH(2,1)** (BIC preferred ARMA(2,1) by
0.7 units, a negligible gap, so the simpler model was kept). Volatility forecasts are scored with
**QLIKE** = r²/σ̂² + ln σ̂², which ranks models correctly even though r² is a noisy proxy for the true
variance (Patton, 2011).

![Benchmark models on the test set](docs/images/fig_benchmarks_test.png)

## 3. The regime-aware RNN

**Regimes.** A three-state Markov-switching variance model (Hamilton, 1989; Kim, Nelson & Startz, 1998),
rₜ = m + σ_{kₜ} εₜ, is fitted by maximum likelihood. The Hamilton filter updates the regime belief after
every return:

```math
\alpha_t \;\propto\; \varphi_t \odot \left(\Psi^\top \alpha_{t-1}\right), \qquad
\varphi_{t,k} = \frac{1}{\sigma_k}\,\phi\!\left(\frac{y_t - m}{\sigma_k}\right)
```

<p align="center">
  <img src="docs/images/fig_regime_detection_2008.png" width="100%" alt="Regimes detected around 2008">
</p>

![The belief updates after every return: February–March 2020](docs/images/fig_regime_belief_update.png)

**Network.** One tanh cell per regime, mixed by the filtered probabilities (eq. 10 of the paper), then a regime
forecast and a variance forecast with Student-t errors:

```math
h_t = \sum_{k=1}^{3} \alpha_{t,k}\, \tanh\!\big(W_{hh}^{(k)} h_{t-1} + W_{xh}^{(k)} x_t + b^{(k)}\big)
```

```math
\pi_{t+1} = \mathrm{softmax}\big(\ln \xi_{t+1|t} + W_r h_t + b_r\big)
```

```math
\hat\sigma_{t+1}^2 = \Big(\sum_k \pi_{t+1,k}\,\sigma_k^2\Big)\exp(a^\top h_t + c), \qquad
r_{t+1} = m + \hat\sigma_{t+1}\,\varepsilon_{t+1}, \quad \varepsilon \sim t_\nu
```

Trained on the Student-t likelihood plus 0.1 × the regime cross-entropy, by truncated back-propagation through
time (32-day chunks, Adam, 3 seeds). The plain RNN has the same output layer but one cell and no regime input.
Details: [docs/findings.md § Model](docs/findings.md#3-the-regime-aware-rnn).

## 4. Results

**Synthetic data.** The paper's three generators: S1 a random walk alternating with an AR(1) every 500 steps
(deterministic switches), S2 two AR(3) processes with Markov switching, S3 a noisy sine wave switching between periods 50 and 200 (Markov).

![Synthetic sets](docs/images/fig_synthetic_sets.png)

![Synthetic results](docs/images/fig_models_synthetic.png)

![S1: actual vs predicted around a regime switch](docs/images/fig_s1_actual_vs_predicted_wide.png)

**S&P 500.** All test days and the 167 crisis-regime days of 2015–2025:

![S&P 500 results](docs/images/fig_models_sp500_crisis.png)

## 5. Residual diagnostics

![Ljung–Box p-values by lag](docs/images/fig_ljungbox_pvalues.png)

## 6. Conclusion

- Returns are stationary in mean, but their variance switches between regimes.
- Within a regime, variance is roughly constant.
- The regime-aware RNN beats ARCH/GARCH on volatility forecasting.
- It works best when regimes are real switches.
- The gain over the vanilla RNN on the S&P is not significant.

The presentation is in [docs/slides.pdf](docs/slides.pdf); a guide to every statistical test used, and what
its p-value means here, is in [docs/statistical-tests.md](docs/statistical-tests.md).

---

## General time-series analysis: `tsanalysis`

One command runs the analysis of sections 1–5 on any series in a CSV, Excel or Parquet file:

```bash
tsanalysis data.csv --out report/          # or: python -m tsanalysis data.csv
```

```python
from tsanalysis import analyse
report = analyse("data.csv", "report/", regimes=3)
```

It writes `report.md` with numbered figures, tables and rule-based verdicts, plus `results.json`. It works out
what it is looking at, and everything downstream adapts:

| Detected | How it is used |
|---|---|
| **Date and value columns** | Any parseable date column (also `YYYYMMDD` integers and `year`); the numeric column with most values. Names become labels and units: `load_mw` → *Load (MW)*, `sst_c` → *SST (°C)*. |
| **Frequency** | Minutes, hourly, business-daily, calendar-daily, weekly, monthly, quarterly, yearly or none. Sets the seasonal cycle, rolling window (21 trading days, 13 weeks, 12 months, …), ACF lags and annualisation. |
| **Length and span** | Date ticks (clock times for days, *08 Mar* for weeks, years for decades), line weight, point markers for short series, lags capped at n/4. |
| **Level or change** | A level with a unit root is analysed in log changes (prices, GDP) or differences; a stationary level or a return is analysed as is. |
| **What the data supports** | STL seasonality only with two full cycles; GARCH and regimes only when the ARCH-LM test rejects, n ≥ 250 and the series is not seasonal. |

Example reports, generated from public-domain and simulated data in [examples/](examples/):

| Series | Frequency | Report |
|---|---|---|
| Atmospheric CO₂, Mauna Loa, 1958–2001 | Weekly | [co2_weekly](examples/reports/co2_weekly/report.md) |
| El Niño sea-surface temperature, 1950–2010 | Monthly | [elnino_monthly](examples/reports/elnino_monthly/report.md) |
| US real GDP, 1959–2009 | Quarterly | [us_gdp_quarterly](examples/reports/us_gdp_quarterly/report.md) |
| Sunspot numbers, 1700–2008 | Yearly | [sunspots_yearly](examples/reports/sunspots_yearly/report.md) |
| Simulated electricity load, 8 weeks | Hourly | [simulated_load_hourly](examples/reports/simulated_load_hourly/report.md) |
| Simulated prices with 3 volatility regimes | Business-daily | [simulated_regime_prices_daily](examples/reports/simulated_regime_prices_daily/report.md) |
| S&P 500 daily returns (CRSP), 1980–2025 | Business-daily | [sp500_crsp](examples/reports/sp500_crsp/report.md) |

<p align="center">
  <img src="examples/reports/simulated_load_hourly/fig01_overview.png" width="49%" alt="Hourly example">
  <img src="examples/reports/us_gdp_quarterly/fig01_overview.png" width="49%" alt="Quarterly example">
</p>

---

## Repository structure

```
regime-aware-rnn/
├── src/
│   ├── regrnn/                 # research package: KNS filter and estimation, synthetic sets, regime-aware RNN,
│   │                           #   training (TBPTT), baselines, evaluation (QLIKE, Diebold–Mariano), study runner
│   └── tsanalysis/             # general analysis tool: load, stats, models, plots, report, CLI
├── scripts/                    # run_study.py and model / synthetic-data checks
├── analysis/
│   ├── garch/                  # R: BIC order selection, GARCH forecasts, comparison tables (01–07)
│   ├── improve/                # final models (vol_rnn.py), comparisons, every slide figure (R)
│   └── milestones/             # development record: tables and figures from earlier milestones
├── results/                    # metrics, tables and logs (S&P: aggregates only; synthetic: everything)
├── docs/
│   ├── findings.md             # full write-up of the study
│   ├── statistical-tests.md    # ADF, PP, KPSS, ARCH-LM, BIC, Ljung–Box, QLIKE, Diebold–Mariano explained
│   ├── proposal.md             # original research proposal
│   ├── slides.pdf              # the presentation
│   └── images/                 # all figures
├── examples/                   # example data and generated tsanalysis reports
├── data/README.md              # how to obtain the S&P 500 data
└── tests/                      # pytest suite for both packages
```

## Getting started

```bash
git clone https://github.com/arvindersingh39/regime-aware-rnn.git
cd regime-aware-rnn
python -m venv .venv && source .venv/bin/activate
pip install -e ".[rnn,dev]"        # drop ",rnn" to install tsanalysis without PyTorch
pytest
```

### Reproduce the study

The S&P 500 data come from CRSP and cannot be redistributed; see [data/README.md](data/README.md). The
synthetic sets are generated by the code.

```bash
# synthetic sets S1–S3 (about 10 minutes each)
PYTHONPATH=src python scripts/run_study.py --synthetic paper --out results/paper
# S&P 500: Markov-switching fit and RNN study, then the final models and comparisons
PYTHONPATH=src python scripts/run_study.py --data data/sp500_daily_returns.csv \
    --kns-json results/kns_sp500_params.json --out results/sp500
Rscript analysis/garch/01_select_orders.R && Rscript analysis/garch/02_forecast.R
PYTHONPATH=src python analysis/improve/vol_rnn.py
PYTHONPATH=src python analysis/improve/compare_all.py
```

R scripts need `fGarch`, `FinTS`, `tseries` and `jsonlite`. Every script is run from the repository root.

## References

- Ilhan, F., Karaahmetoglu, O., Balaban, I. & Kozat, S. S. (2023). Markovian RNN: An adaptive time series prediction network with HMM-based switching for nonstationary environments. *IEEE Transactions on Neural Networks and Learning Systems.* [arXiv:2006.10119](https://arxiv.org/abs/2006.10119)
- Hamilton, J. D. (1989). A new approach to the economic analysis of nonstationary time series and the business cycle. *Econometrica*, 57(2), 357–384.
- Kim, C.-J., Nelson, C. R. & Startz, R. (1998). Testing for mean reversion in heteroskedastic data based on Gibbs-sampling-augmented randomization. *Journal of Empirical Finance*, 5(2), 131–154.
- Engle, R. F. (1982). Autoregressive conditional heteroscedasticity with estimates of the variance of United Kingdom inflation. *Econometrica*, 50(4), 987–1007.
- Bollerslev, T. (1986). Generalized autoregressive conditional heteroskedasticity. *Journal of Econometrics*, 31(3), 307–327.
- Patton, A. J. (2011). Volatility forecast comparison using imperfect volatility proxies. *Journal of Econometrics*, 160(1), 246–256.
- Diebold, F. X. & Mariano, R. S. (1995). Comparing predictive accuracy. *Journal of Business & Economic Statistics*, 13(3), 253–263.
- Shumway, R. H. & Stoffer, D. S. (2017). *Time Series Analysis and Its Applications* (4th ed.). Springer.

Data: CRSP daily S&P 500 returns via WRDS. Course project for MATH 339, Department of Mathematics, Lehigh University.

## Citation

If you use this work, please cite it with the metadata in [CITATION.cff](CITATION.cff).

## License

[MIT](LICENSE) © 2026 Arvinder Singh

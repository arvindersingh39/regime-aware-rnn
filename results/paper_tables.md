# Tables I and II (layout of Ilhan et al., 2020)

Test-split RMSE and MAE, lower is better; the best value in each column is **bold**. Our rows are named after the paper's (ARIMA → ARMA with d = 0, MS-ARIMA → MS-AR, Markovian RNN → regime-aware RNN with joint stage 2). KNS has a constant mean equal to the training mean, so its point forecast is the training mean; the paper does not say how its KNS forecasts, and its numbers suggest it is not a constant, so that row is not comparable. TVTP was not run.

## Table I · synthetic sets (ours, test split, one seed, draft grid)

| Model | S1 RMSE | S1 MAE | S2 RMSE | S2 MAE | S3 RMSE | S3 MAE |
|---|---|---|---|---|---|---|
| ARIMA → ARMA (orders 3, 3 / 3, 3 / 2, 3) | 0.1545 | 0.1117 | 0.1121 | 0.0890 | 0.0592 | 0.0479 |
| MS-ARIMA → MS-AR (orders 2 / 1 / 2) | 0.1233 | **0.0818** | 0.1134 | 0.0900 | 0.0630 | 0.0504 |
| KNS (= training mean) | 0.9086 | 0.6510 | 0.4180 | 0.3249 | 0.1889 | 0.1691 |
| TVTP (not run) | – | – | – | – | – | – |
| Vanilla RNN → Vanilla RNN | 0.1434 | 0.0999 | **0.1118** | 0.0893 | 0.0591 | 0.0477 |
| Markovian RNN → Regime-aware RNN (joint stage 2) | **0.1142** | 0.0886 | 0.1133 | **0.0865** | **0.0586** | **0.0466** |
| *reference rows* | | | | | | |
| Zero forecast | 0.9459 | 0.6701 | 0.4189 | 0.3260 | 0.1871 | 0.1675 |
| Regime-aware RNN, head-only stage 2 | 0.1815 | 0.1384 | 0.1231 | 0.0974 | 0.0724 | 0.0570 |

### Table I as reported in the paper (their random draws of the same generators)

| Model | AR (det.) RMSE | MAE | AR (mar.) RMSE | MAE | Sinusoidal (mar.) RMSE | MAE |
|---|---|---|---|---|---|---|
| ARIMA | 0.333 | 0.228 | 0.183 | 0.148 | 0.136 | 0.108 |
| MS-ARIMA | 0.206 | 0.145 | 0.148 | 0.120 | 0.128 | 0.103 |
| KNS | 0.447 | 0.271 | 0.196 | 0.155 | 0.142 | 0.114 |
| TVTP | 0.206 | 0.145 | 0.160 | 0.129 | 0.136 | 0.108 |
| Vanilla RNN | 0.193 | 0.134 | 0.146 | 0.113 | 0.126 | 0.099 |
| Markovian RNN | 0.178 | 0.120 | 0.126 | 0.097 | 0.121 | 0.091 |

## Table II · S&P 500 daily returns (%), test 2024–2025

Raw: forecasts as trained. Calibrated: the paper's real-data protocol, y ≈ a + b·forecast fitted on validation (2015–2023) and applied to test. DM p: Diebold–Mariano test of squared error against the zero forecast.

| Model | RMSE | MAE | DM p vs zero | RMSE, calibrated | MAE, calibrated | DM p, calibrated |
|---|---|---|---|---|---|---|
| ARIMA → ARMA (0, 1) | **1.0014** | 0.6603 | 0.44 | 1.0048 | 0.6658 | 1.00 |
| MS-ARIMA → MS-AR (1) | 1.0036 | 0.6629 | 0.84 | 1.0074 | 0.6671 | 0.79 |
| KNS (= training mean) | 1.0028 | **0.6601** | 0.21 | **1.0027** | **0.6599** | 0.22 |
| TVTP (not run) | – | – | – | – | – | – |
| Vanilla RNN → Vanilla RNN | 1.0024 | 0.6625 | 0.83 | 1.0075 | 0.6683 | 0.85 |
| Markovian RNN → Regime-aware RNN (joint stage 2) | 1.0408 | 0.6712 | 0.24 | 1.0369 | 0.6696 | 0.25 |
| *reference rows* | | | | | | |
| Zero forecast | 1.0047 | 0.6641 | – | 1.0027 | 0.6599 | – |
| Regime-aware RNN, head-only stage 2 | 1.0042 | 0.6594 | 0.94 | 1.0042 | 0.6580 | 0.94 |

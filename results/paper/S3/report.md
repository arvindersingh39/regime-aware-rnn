# Study report: S3

Rows: training 2,999, validation 1,000, test 1,000.

## Selected networks (validation return MSE)

| Network | n_h | τ | η | λ | val L1 | val L2 |
|---|---|---|---|---|---|---|
| Regime-aware RNN (joint stage 2) | 8 | 16 | 0.001 | 0.1 | 0.0474 | 0.00351 |
| Regime-aware RNN (head-only stage 2) | 16 | 16 | 0.001 | – | 0.0473 | 0.00456 |
| Vanilla RNN | 8 | 16 | 0.001 | – | nan | 0.00345 |

## Goal 1 · regime forecasts (test)

| Model | log loss | switch-day log loss | Brier | accuracy | DM vs start (p) |
|---|---|---|---|---|---|
| counted chain (untrained head) | 0.0515 | 4.444 | 0.0178 | 0.991 | – |
| Persistence | 0.0632 | 6.908 | 0.0180 | 0.991 | +1.57 (0.116) |
| Logistic regression | 0.0554 | 3.950 | 0.0181 | 0.991 | +2.50 (0.013) |
| Regime-aware RNN (joint stage 2) | 0.0520 | 4.504 | 0.0179 | 0.991 | +1.16 (0.247) |
| Regime-aware RNN (head-only stage 2) | 0.0518 | 4.513 | 0.0179 | 0.991 | +0.59 (0.554) |

## Goal 2 · return forecasts (test)

| Model | RMSE | MAE | log score | RMSE / zero | DM vs zero (p) |
|---|---|---|---|---|---|
| Zero | 0.18712 | 0.16748 | 0.2569 | 1.0000 | – |
| Training mean | 0.18889 | 0.16907 | 0.2471 | 1.0095 | +5.75 (0.000) |
| ARMA(2, 3) | 0.05920 | 0.04788 | 1.4077 | 0.3164 | -36.03 (0.000) |
| MS-AR(2), 2 regimes | 0.06297 | 0.05044 | 1.3454 | 0.3365 | -35.01 (0.000) |
| Regime-aware RNN (joint stage 2) | 0.05858 | 0.04665 | 1.3828 | 0.3131 | -35.20 (0.000) |
| Regime-aware RNN (head-only stage 2) | 0.07235 | 0.05695 | 1.1995 | 0.3867 | -33.60 (0.000) |
| Vanilla RNN | 0.05908 | 0.04766 | 1.4097 | 0.3158 | -36.63 (0.000) |

Negative DM statistics favour the model. A non-rejection is not evidence of no difference: the test split has 9 regime switches.

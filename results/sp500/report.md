# Study report: sp500

Rows: training 8,323, validation 2,264, test 501.

## Regimes (KNS, fitted on training dates)

| Regime | daily σ (%) | annualised σ (%) | stay probability |
|---|---|---|---|
| calm | 0.614 | 9.8 | 0.9832 |
| turbulent | 1.129 | 17.9 | 0.9742 |
| crisis | 2.867 | 45.5 | 0.9644 |

## Selected networks (validation return MSE)

| Network | n_h | τ | η | λ | val L1 | val L2 |
|---|---|---|---|---|---|---|
| Regime-aware RNN (joint stage 2) | 8 | 8 | 0.001 | 0.1 | 0.3794 | 1.31444 |
| Regime-aware RNN (head-only stage 2) | 8 | 16 | 0.001 | – | 0.3757 | 1.32742 |
| Vanilla RNN | 16 | 8 | 0.001 | – | nan | 1.29965 |

## Goal 1 · regime forecasts (test)

| Model | log loss | switch-day log loss | Brier | accuracy | DM vs start (p) |
|---|---|---|---|---|---|
| KNS forecast (untrained head) | 0.4104 | 2.860 | 0.2487 | 0.828 | – |
| Persistence | 1.3056 | 7.601 | 0.3428 | 0.828 | +8.46 (0.000) |
| Logistic regression | 0.4130 | 2.687 | 0.2457 | 0.832 | +0.46 (0.646) |
| Counted chain | 0.7300 | 4.236 | 0.3320 | 0.828 | +6.53 (0.000) |
| Regime-aware RNN (joint stage 2) | 0.3934 | 2.833 | 0.2382 | 0.830 | -2.51 (0.012) |
| Regime-aware RNN (head-only stage 2) | 0.3924 | 3.171 | 0.2363 | 0.830 | -2.09 (0.037) |

## Goal 2 · return forecasts (test)

| Model | RMSE | MAE | log score | RMSE / zero | DM vs zero (p) |
|---|---|---|---|---|---|
| Zero | 1.00469 | 0.66408 | -1.4384 | 1.0000 | – |
| Training mean | 1.00279 | 0.66012 | -1.4368 | 0.9981 | -1.26 (0.210) |
| ARMA(0, 1) | 1.00141 | 0.66031 | -1.4356 | 0.9967 | -0.78 (0.438) |
| MS-AR(1), 2 regimes | 1.00360 | 0.66288 | -1.4374 | 0.9989 | -0.20 (0.840) |
| Regime-aware RNN (joint stage 2) | 1.04084 | 0.67122 | -1.2490 | 1.0360 | +1.19 (0.236) |
| Regime-aware RNN (head-only stage 2) | 1.00424 | 0.65939 | -1.2315 | 0.9996 | -0.07 (0.941) |
| Vanilla RNN | 1.00237 | 0.66249 | -1.4336 | 0.9977 | -0.21 (0.834) |

Negative DM statistics favour the model. A non-rejection is not evidence of no difference: the test split has 12 regime switches.

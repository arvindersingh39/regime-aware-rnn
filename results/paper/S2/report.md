# Study report: S2

Rows: training 2,999, validation 1,000, test 1,000.

## Selected networks (validation return MSE)

| Network | n_h | τ | η | λ | val L1 | val L2 |
|---|---|---|---|---|---|---|
| Regime-aware RNN (joint stage 2) | 8 | 16 | 0.001 | 0.1 | 0.0137 | 0.01023 |
| Regime-aware RNN (head-only stage 2) | 16 | 16 | 0.001 | – | 0.0134 | 0.01471 |
| Vanilla RNN | 16 | 16 | 0.001 | – | nan | 0.01144 |

## Goal 1 · regime forecasts (test)

| Model | log loss | switch-day log loss | Brier | accuracy | DM vs start (p) |
|---|---|---|---|---|---|
| counted chain (untrained head) | 0.0437 | 5.812 | 0.0139 | 0.993 | – |
| Persistence | 0.0493 | 6.908 | 0.0140 | 0.993 | +1.89 (0.060) |
| Logistic regression | 0.0445 | 4.531 | 0.0141 | 0.993 | +0.21 (0.832) |
| Regime-aware RNN (joint stage 2) | 0.0465 | 6.290 | 0.0140 | 0.993 | +1.50 (0.135) |
| Regime-aware RNN (head-only stage 2) | 0.0449 | 6.066 | 0.0139 | 0.993 | +1.39 (0.166) |

## Goal 2 · return forecasts (test)

| Model | RMSE | MAE | log score | RMSE / zero | DM vs zero (p) |
|---|---|---|---|---|---|
| Zero | 0.41887 | 0.32599 | -0.5507 | 1.0000 | – |
| Training mean | 0.41796 | 0.32485 | -0.5487 | 0.9978 | -5.12 (0.000) |
| ARMA(3, 3) | 0.11214 | 0.08898 | 0.7688 | 0.2677 | -19.68 (0.000) |
| MS-AR(1), 2 regimes | 0.11338 | 0.09002 | 0.7567 | 0.2707 | -19.69 (0.000) |
| Regime-aware RNN (joint stage 2) | 0.11327 | 0.08648 | 0.7445 | 0.2704 | -19.74 (0.000) |
| Regime-aware RNN (head-only stage 2) | 0.12307 | 0.09744 | 0.6704 | 0.2938 | -19.56 (0.000) |
| Vanilla RNN | 0.11178 | 0.08927 | 0.7720 | 0.2669 | -19.68 (0.000) |

Negative DM statistics favour the model. A non-rejection is not evidence of no difference: the test split has 7 regime switches.

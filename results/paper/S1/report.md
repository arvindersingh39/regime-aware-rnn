# Study report: S1

Rows: training 2,999, validation 1,000, test 1,000.

## Selected networks (validation return MSE)

| Network | n_h | τ | η | λ | val L1 | val L2 |
|---|---|---|---|---|---|---|
| Regime-aware RNN (joint stage 2) | 16 | 16 | 0.001 | 0.1 | 0.0150 | 0.01218 |
| Regime-aware RNN (head-only stage 2) | 16 | 8 | 0.001 | – | 0.0128 | 0.02937 |
| Vanilla RNN | 8 | 8 | 0.001 | – | nan | 0.03157 |

## Goal 1 · regime forecasts (test)

| Model | log loss | switch-day log loss | Brier | accuracy | DM vs start (p) |
|---|---|---|---|---|---|
| counted chain (untrained head) | 0.0145 | 6.229 | 0.0040 | 0.998 | – |
| Persistence | 0.0148 | 6.908 | 0.0040 | 0.998 | +0.36 (0.717) |
| Logistic regression | 0.0195 | 4.601 | 0.0041 | 0.998 | +2.15 (0.032) |
| Regime-aware RNN (joint stage 2) | 0.0152 | 7.081 | 0.0040 | 0.998 | +0.41 (0.684) |
| Regime-aware RNN (head-only stage 2) | 0.0157 | 7.499 | 0.0040 | 0.998 | +0.59 (0.554) |

## Goal 2 · return forecasts (test)

| Model | RMSE | MAE | log score | RMSE / zero | DM vs zero (p) |
|---|---|---|---|---|---|
| Zero | 0.94591 | 0.67010 | -1.3777 | 1.0000 | – |
| Training mean | 0.90862 | 0.65102 | -1.3297 | 0.9606 | -17.80 (0.000) |
| ARMA(3, 3) | 0.15453 | 0.11167 | 0.4224 | 0.1634 | -19.56 (0.000) |
| MS-AR(2), 2 regimes | 0.12330 | 0.08181 | 0.6234 | 0.1304 | -19.76 (0.000) |
| Regime-aware RNN (joint stage 2) | 0.11416 | 0.08857 | 0.7319 | 0.1207 | -19.96 (0.000) |
| Regime-aware RNN (head-only stage 2) | 0.18154 | 0.13842 | 0.3926 | 0.1919 | -19.78 (0.000) |
| Vanilla RNN | 0.14337 | 0.09991 | 0.4720 | 0.1516 | -19.62 (0.000) |

Negative DM statistics favour the model. A non-rejection is not evidence of no difference: the test split has 2 regime switches.

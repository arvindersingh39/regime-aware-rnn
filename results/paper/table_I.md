| Model | S1 RMSE | S1 MAE | S2 RMSE | S2 MAE | S3 RMSE | S3 MAE |
|---|---|---|---|---|---|---|
| Zero | 0.9459 | 0.6701 | 0.4189 | 0.3260 | 0.1871 | 0.1675 |
| Training mean | 0.9086 | 0.6510 | 0.4180 | 0.3249 | 0.1889 | 0.1691 |
| ARMA (order by validation) | 0.1545 | 0.1117 | 0.1121 | 0.0890 | 0.0592 | 0.0479 |
| MS-AR, 2 regimes (order by validation) | 0.1233 | 0.0818 | 0.1134 | 0.0900 | 0.0630 | 0.0504 |
| Regime-aware RNN (joint stage 2) | 0.1142 | 0.0886 | 0.1133 | 0.0865 | 0.0586 | 0.0466 |
| Regime-aware RNN (head-only stage 2) | 0.1815 | 0.1384 | 0.1231 | 0.0974 | 0.0724 | 0.0570 |
| Vanilla RNN | 0.1434 | 0.0999 | 0.1118 | 0.0893 | 0.0591 | 0.0477 |

# Findings

Full write-up of the study. Numbers come from the files in [`results/`](../results) and the scripts in
[`analysis/`](../analysis); each table names its source.

**Data.** CRSP daily S&P 500 price returns (no dividends), 2 Jan 1980 – 31 Dec 2025, converted to log returns in
percent. The descriptive tests use the whole file; the models use 1982 onwards. **Splits:** training 1982–2014
(8,323 days), validation
2015–2023 (2,264 days), test 2024–2025 (501 days). Every parameter is estimated on training; hidden size,
loss weight and epoch are chosen on validation; the test set is scored once.

---

## 1. Properties of the returns

| Test (full sample, n = 11,595) | H0 | Statistic | p-value | Conclusion |
|---|---|---|---|---|
| Augmented Dickey–Fuller (22 lags) | Unit root | −23.4 | < 0.01 | Stationary |
| Phillips–Perron Z(α) (lag 13) | Unit root | −11,603 | < 0.01 | Stationary |
| KPSS, level (lag 13) | Stationary | 0.076 | > 0.10 | Stationary |
| ARCH-LM (12 lags) | Constant conditional variance | 1,368.5 | ≈ 10⁻²⁸⁵ | Variance clusters |

The same conclusions hold on the training years alone (ADF and PP p < 0.01, KPSS p > 0.10; ARCH-LM 746.1).
Returns are stationary in the mean and in their *unconditional* variance; it is the *conditional* variance that
moves. Excess kurtosis of daily returns is about 19, and Ljung–Box Q(10) is 41.3 on returns but 1,321 on squared
returns in training. Script: [`analysis/improve/stationarity_table.R`](../analysis/improve/stationarity_table.R).

![Residual distribution against the normal](images/fig_resid_dist.png)

## 2. Benchmark models

Orders chosen by BIC on the training years, Student-t errors, R `fGarch`
([`analysis/garch/01_select_orders.R`](../analysis/garch/01_select_orders.R),
[`results/sp500/garch/order_selection.csv`](../results/sp500/garch/order_selection.csv)).

| Family | Candidates | Chosen | Note |
|---|---|---|---|
| ARCH(q) | q = 1 … 15 | ARCH(11) | ARCH(12) is 7.5 BIC units worse; AIC keeps falling to the edge of the grid |
| GARCH(p, q) | p, q = 1 … 3 | GARCH(2,1) | 2.6 units ahead of GARCH(1,1); AIC agrees |
| ARMA(a, b)–GARCH(2,1) | a, b = 0 … 2 | ARMA(1,1)–GARCH(2,1) | ARMA(2,1), (1,2) and (1,1) within 0.7 units; the simplest was kept |
| Error distribution | normal vs t | Student-t | t better by about 513 BIC units; ν ≈ 6 |

Fitted GARCH(2,1): ω = 0.011, α₁ = 0.029, α₂ = 0.048, β₁ = 0.915. Persistence 0.992, so a volatility shock has a
half-life of about 86 trading days. The ARMA(1,1) terms (0.80, −0.83) nearly cancel: the mean is close to white
noise.

## 3. The regime-aware RNN

### Regime model (KNS)

A three-state Markov-switching variance model, rₜ = m + σ_{kₜ} εₜ with εₜ ~ N(0, 1), estimated by maximum
likelihood from 10 starts ([`src/regrnn/kns.py`](../src/regrnn/kns.py),
[`results/kns_sp500_params.json`](../results/kns_sp500_params.json)).

| Regime | Daily sd (%) | Annualised (%) | Expected duration (days) | Long-run share | Training share |
|---|---|---|---|---|---|
| Calm | 0.614 | 9.8 | 59.4 | 50.8% | 51.4% |
| Turbulent | 1.129 | 17.9 | 38.7 | 42.3% | 41.9% |
| Crisis | 2.867 | 45.5 | 28.1 | 6.9% | 6.7% |

Transition matrix Ψ (row = today, column = tomorrow): calm [0.9832, 0.0167, 0.0001], turbulent
[0.0202, 0.9742, 0.0056], crisis [0.00004, 0.0355, 0.9644]. Mean m = 0.034% a day; training log-likelihood
−11,150.1. Crisis is almost never entered directly from calm: markets pass through turbulence first.

The Hamilton filter gives the belief αₜ = p(kₜ | y₁…yₜ) in real time; the Kim smoother gives the labels used as
the training target. Within each regime the variance is roughly constant:

![Within-regime variance](images/fig_within_regime_variance.png)

### Network and training

| Setting | Regime-aware RNN | Vanilla RNN |
|---|---|---|
| Cells | 3 tanh cells, one per regime, mixed by αₜ | 1 tanh cell |
| Inputs | rₜ, rₜ² (standardised) and αₜ (3) | rₜ, rₜ² |
| Hidden size | 16 | 16 |
| Variance | (Σ πₖ σₖ²) · exp(aᵀhₜ + c) | s²_train · exp(aᵀhₜ + c) |
| Errors | Student-t, ν learned (≈ 4.5) | same |
| Loss | t negative log-likelihood + 0.1 × regime cross-entropy | t negative log-likelihood |
| Parameters | ≈ 1,125 | ≈ 322 |
| Training | Adam 1e-3, truncated BPTT in 32-day chunks over 16 streams, gradient clip 5, ≤ 80 epochs, early stopping (patience 10), 3 seeds averaged | same |

Grid: hidden size ∈ {8, 16}, λ ∈ {0.1, 1.0}, chosen by mean validation log score
([`results/sp500/improve/grid.csv`](../results/sp500/improve/grid.csv)). Both models picked 16; λ = 1.0 was worse
than 0.1. Script: [`analysis/improve/vol_rnn.py`](../analysis/improve/vol_rnn.py).

The learned variance scale matters. With only the regime mixture Σ πₖσₖ², the variance can never exceed the
crisis level or drift inside a regime: on test that version scores QLIKE 0.684 (the KNS model alone: 0.696);
adding the scale brings it to 0.606.

**Synthetic sets.** Those regimes differ in their dynamics, not their variance, so a variance-switching filter
cannot detect them. There the model receives the true regime path and a transition matrix counted from the
training data: a controlled test of whether the network can *use* regime information. On the S&P the regimes are
estimated in real time.

## 4. Results

### Synthetic sets S1–S3 (test split)

[`results/paper/synthetic_comparison.csv`](../results/paper/synthetic_comparison.csv); fitted on the first 60%
of each series, settings chosen on the next 20%. p: Diebold–Mariano against the regime-aware RNN.

| Model | S1 RMSE | S1 QLIKE | S2 RMSE | S2 QLIKE | S3 RMSE | S3 QLIKE |
|---|---|---|---|---|---|---|
| ARCH(11) | 0.948 | −0.752 | 0.423 | −1.496 | 0.216 | −2.464 |
| GARCH(2,1) | 0.948 | −0.751 | 0.422 | −1.500 | 0.216 | −2.465 |
| ARMA(1,1)–GARCH(2,1) | 0.253 | −2.079 | 0.113 | **−3.389** | 0.064 | −4.494 |
| Vanilla RNN | 0.143 (p = 0.10) | −2.782 (p < 0.001) | **0.112** (p = 0.64) | −3.382 | 0.059 (p = 0.58) | −4.657 (p = 0.57) |
| **Regime-aware RNN** | **0.114** | **−3.335** | 0.113 | −3.340 | **0.059** | **−4.675** |

- **S1 (deterministic switches):** the clearest win. RMSE 20% lower than the plain RNN, and right after a regime
  switch 0.18 vs 0.34. The QLIKE gain is significant (p < 0.001); the RMSE gain is borderline (p = 0.10).
- **S2 (Markov switches, similar AR dynamics):** no gain; all good models tie.
- **S3 (sinusoid):** a small, non-significant gain.

The validation minimum on S1 is at epoch 47 (RMSE 0.110). Comparison with the paper's Table I layout:
[`results/paper_tables.md`](../results/paper_tables.md).

### S&P 500

[`results/sp500/improve/crisis_table.csv`](../results/sp500/improve/crisis_table.csv),
[`results/sp500/improve/comparison_all.csv`](../results/sp500/improve/comparison_all.csv). QLIKE on returns in %;
p: Diebold–Mariano against the regime-aware RNN.

| Model | Test QLIKE (n = 501) | p | Crisis-day QLIKE (n = 167) | p | Validation QLIKE (n = 2,264) |
|---|---|---|---|---|---|
| ARCH(11) | 0.743 | 0.002 | 3.630 | 0.084 | 0.793 |
| GARCH(2,1) | 0.754 | < 0.001 | 3.691 | 0.069 | 0.799 |
| ARMA(1,1)–GARCH(2,1) | 0.754 | < 0.001 | 3.680 | 0.084 | 0.797 |
| Vanilla RNN | 0.631 | 0.19 | **3.362** | 0.63 | **0.743** |
| **Regime-aware RNN** | **0.606** | | 3.426 | | 0.765 |

Crisis days are the days whose KNS regime on the forecast-origin day is crisis, over validation and test
(2015: 11, 2018: 14, 2019: 3, 2020: 50, 2022: 76, 2025: 13). RMSE is about 1.00 for every model on test (the mean of
daily returns is essentially unpredictable), so the comparison is on the variance.

**Reading.** Both RNNs clearly beat the GARCH family on test. Between the two RNNs the evidence is mixed: the
regime-aware model is ahead on test, behind on validation and on crisis days, and no difference is significant.
Its practical extra is a calibrated regime probability with every forecast.

## 5. Residual diagnostics

Ljung–Box Q(10) p-values on standardised residuals z ([`results/sp500/improve/error_ljungbox.csv`](../results/sp500/improve/error_ljungbox.csv),
[`analysis/improve/ljungbox_pvalues.R`](../analysis/improve/ljungbox_pvalues.R)):

| Model | z, training | z², training | z, test | z², test |
|---|---|---|---|---|
| ARCH(11) | 0.054 | 0.043 | 0.981 | 0.028 |
| GARCH(2,1) | 0.030 | 0.055 | 0.974 | 0.026 |
| ARMA(1,1)–GARCH(2,1) | 0.006 | 0.052 | 0.998 | 0.035 |
| Vanilla RNN | 0.038 | 0.965 | 0.996 | 0.627 |
| Regime-aware RNN | 0.036 | 0.697 | 0.992 | 0.744 |

- **Squared residuals:** the GARCH family sits on the 0.05 line in training and fails on test; both RNNs pass
  in both. Out of sample, GARCH leaves volatility clustering behind and the RNNs do not.
- **Residuals:** every model shows a lag-1 correlation of about 0.04 in training, significant only because
  n = 8,323; it explains about 0.2% of the variance.

## 6. Limitations

- One market and one test window of two years; crisis-day results rest on 167 days, mostly 2020 and 2022.
- The Diebold–Mariano test uses the plain variance of the loss difference for one-step forecasts (no Newey–West
  lags). Volatility losses can be autocorrelated, so borderline p-values may be optimistic; the GARCH
  comparisons (p ≤ 0.002) are strong enough to survive this.
- The regime model is fitted once on training data and kept fixed; transition probabilities do not depend on
  covariates.
- The synthetic comparison gives the model the true regimes; it measures the use of regime information, not
  its detection.
- Three seeds per configuration; seed-to-seed spread is reported in `comparison_all.csv` (`seed_min`,
  `seed_max`).

## 7. Development record

The model was built in milestones (M1 loader and KNS; M2 synthetic sets; M3 cells; M4 trainer; M5 checks;
M9 two-stage training), then improved: the proposal's frozen two-stage training lost to the vanilla RNN on the
synthetic sets (1.37, 1.20, 1.21 × its RMSE), so stage 2 was changed to train the cells and output jointly, and the
variance output was added. Tables and figures from those stages are in
[`analysis/milestones/`](../analysis/milestones) and [`results/sp500/`](../results/sp500); the original design is
[`docs/proposal.md`](proposal.md).

# Statistical tests used in this project

What each test asks, how to read its p-value, and what it showed here.

## What a p-value means

The p-value is the probability of a test statistic at least this extreme **if the null hypothesis were true**.
It is not the probability that H0 is true, not the chance a result is "due to chance", and not a measure of
effect size. Failing to reject H0 does not prove it.

Every test below has a different null, so "small p is good" holds for some and not others:

| Test | H0 | Small p (< 0.05) means | Wanted here |
|---|---|---|---|
| ADF, PP | Unit root (non-stationary) | Stationary | Small p |
| KPSS | Stationary | Non-stationary | Large p |
| ARCH-LM | Constant conditional variance | Volatility clusters | Small on returns, large on residuals |
| Ljung–Box on residuals | No autocorrelation up to lag H | Structure left behind | Large p |
| Diebold–Mariano | Equal expected loss | One model is more accurate | Small p, to claim a win |

Three cautions: with n = 8,323 even a correlation of 0.04 is "significant"; `tseries` reports ADF, PP and KPSS
p-values from a table, bounded at 0.01 and 0.10; and across 20 Ljung–Box lags about one in twenty points falls
below 0.05 by chance.

## Unit-root and stationarity tests

**ADF** regresses Δrₜ on rₜ₋₁ (with a constant, trend and lagged differences) and tests γ = 0:

```math
\Delta r_t = \mu + \delta t + \gamma\, r_{t-1} + \sum_{i=1}^{p} c_i\, \Delta r_{t-i} + e_t
```

γ = 0 is a random walk; γ < 0 pulls the series back to its mean. The statistic follows the Dickey–Fuller
distribution (1% critical value ≈ −3.96); ours is −23.4.

**Phillips–Perron** tests the same null but corrects for autocorrelation and heteroskedasticity with a
Newey–West long-run variance instead of extra lags, which suits returns with time-varying variance.

**KPSS** reverses the null to stationarity. Unit-root tests have low power, so agreement from a test with the
opposite null is stronger evidence. Ours: 0.076 against a 5% critical value of 0.463.

*Time-varying variance and stationarity:* these tests concern the mean and the **unconditional** variance. The
**conditional** variance moves, but the long-run variance of the regime model, Σ πₖσₖ², is constant (sd ≈ 1.14%
a day), as is GARCH's when α + β < 1.

## ARCH-LM

Regress squared returns on 12 of their own lags; LM = n·R² ~ χ²₁₂ under constant variance (5% critical value
21.0). Returns: 1,368.5 (full sample), 746.1 (training). Standardised residuals of ARCH(11), GARCH(2,1) and
ARMA–GARCH: 19.7, 18.4 and 18.7 (p = 0.07–0.10), so the clustering is absorbed in sample.

## AIC and BIC

```math
\mathrm{AIC} = -2\ln \hat L + 2k, \qquad \mathrm{BIC} = -2\ln \hat L + k \ln n
```

With n = 8,323, ln n = 9.0, so under BIC an extra parameter must raise the log-likelihood by about 4.5. BIC is
consistent and picks smaller models; AIC tends to over-fit at this sample size. `fGarch` reports BIC divided by
n; multiply differences by n to read them in the usual units (under 2: negligible; over 10: very strong).

## Ljung–Box

```math
Q(H) = n(n+2) \sum_{k=1}^{H} \frac{\hat\rho_k^2}{n-k} \;\sim\; \chi^2_{H}
```

On standardised residuals z it checks the mean model; on z² it checks the variance model. The diagnostics plot
shows the p-value for H = 1 … 20, as `astsa::sarima()` does. Degrees of freedom are not reduced for fitted ARMA
terms, so that all models are on the same footing.

## QLIKE

```math
\mathrm{QLIKE}_t = \frac{r_{t+1}^2}{\hat\sigma_{t+1}^2} + \ln \hat\sigma_{t+1}^2
```

The squared return is an unbiased but noisy proxy for the true variance. QLIKE is one of the few losses that
still ranks forecasts correctly with such a proxy (Patton, 2011). It is scale-free (calm and crisis days count
equally), penalises under-prediction of variance more than over-prediction, and equals twice the Gaussian
negative log-likelihood minus a constant.

## Diebold–Mariano

For daily loss differences dₜ = Lₜ(A) − Lₜ(B), test E[dₜ] = 0 with DM = d̄ / √(Var(dₜ)/T), the
Harvey–Leybourne–Newbold correction and a t distribution with T − 1 degrees of freedom, two-sided. Example:
p = 0.19 for the regime-aware vs the vanilla RNN means a QLIKE gap of 0.025 would appear about one time in five
if the two were equally accurate, so no difference can be claimed.

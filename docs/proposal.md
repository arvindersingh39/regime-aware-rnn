# Regime-aware RNN: forecasting tomorrow's market regime, then tomorrow's return

No reference values from the paper are targets. `papers/2006.10119v1.pdf` (Ilhan et al., *Markovian
RNN*) supplies the architecture only; this project changes how regimes are defined and what the
network forecasts, so the paper's Tables I–II are not comparable and are not benchmarks.

**The idea.** The three regimes (**calm, turbulent, crisis**) are defined **before** any network is
trained, the way the econometrics literature defines them: a three-state Markov-switching variance
model (Kim, Nelson and Startz, 1998; Hamilton, 1989) fitted to daily S&P 500 returns. The RNN is then
**regime-aware**: the regime enters as an input and selects regime-specific recurrent weights. Its
**first goal** is to forecast the next day's regime; its **second goal** is to forecast the next
day's return, using the regime forecast.

**Difference from the paper.** The paper's regimes are latent and inferred inside the network from
its own prediction errors (EWMA error covariances R^(k), HMM filter, trainable Ψ). Here the regimes
come from an external, pre-fitted KNS model; the paper's belief vector α_{t−1} is replaced by the KNS
filtered probabilities; the transition matrix is the KNS estimate, not trained; and the network has a
regime-forecast head that the paper lacks. Kept from the paper: regime-specific recurrent weights
(eq. 7), the belief-weighted hidden state (eqs. 9–10), tanh cell, Xavier initialisation, TBPTT with
truncation τ, Algorithm 1's early stopping, the 60/20/20 split on synthetic data and the grid over
n_h, τ, η.

**Data and scope.** Two kinds of data, nothing else:
- **The paper's synthetic data, reproduced exactly** (paper Section IV-A; details in Section 3): the
  same three 5,000-step sequences with two regimes, (S1) an AR process with deterministic switching,
  (S2) an AR(3) process with Markovian switching and (S3) a noisy sinusoid with Markovian switching,
  with the paper's coefficients, transition matrices, noise variances, target y_t = x_{t+1} and
  60/20/20 split. Every correctness and forecasting check runs on these sets; no other generator is
  built.
- **The owner's file** `data/sp500_daily_returns.csv` (CRSP S&P 500 daily price returns, columns
  `dlycaldt`, `sprtrn`), used only by the study script on **1982-01-01 to 2025-12-31**, with the three
  KNS regimes; its numbers are reported, never pass/fail.

**Libraries.** numpy, scipy, pandas, matplotlib and CPU PyTorch (RNN and autograd only). No
statsmodels or scikit-learn: the Hamilton filter, Kim smoother, ARMA, logistic regression and
Diebold–Mariano are written with numpy/scipy.

**Out of scope.** Latent regimes, a trainable transition matrix, LSTM/GRU, GPU, internet data.

## 0. Conventions (binding)

- **Units.** r_t = 100·log(1 + R_t): daily log return in per cent.
- **Information sets.** Inputs at day t use only data dated ≤ t. The **regime label** of a day (the
  target of goal 1) is the ex-post KNS label, which may use later data; it is never an input.
- **Splits.** S&P 500, fixed dates (owner decision): **training 1982-01-01 to 2014-12-31** (contains
  the 1987 crash and the 2008 crisis), **validation 2015-01-01 to 2023-12-31** (contains 2020),
  **test 2024-01-01 to 2025-12-31**. Synthetic sets: the paper's chronological 60/20/20. KNS
  parameters, feature standardisation and residual variances use training days only; the fitted KNS model is then run forward over validation and test with parameters fixed.
- **Determinism.** Same inputs and seed → bit-identical outputs; `numpy.random.default_rng(seed)`,
  a seeded `torch.Generator`, `torch.use_deterministic_algorithms(True)`; float64 in all checks.

## 1. Loader

`regrnn.data.load_returns(path_or_frame, start=None, end=None)` reads the owner schema (`dlycaldt`,
`sprtrn`) or (`date`, `return`), sorts, drops missing returns, keeps `start ≤ date ≤ end`, raises
`ValueError` on duplicate dates or simple returns ≤ −1, and returns r_t indexed by date.

## 2. Regime definition: three-state KNS variance switching

(1) Model: u_t = r_t − m, with m the training mean; u_t | s_t = j ~ N(0, σ_j²), j ∈ {1, 2, 3};
s_t is a first-order Markov chain with transition matrix P, P_ij = P(s_{t+1} = j | s_t = i).
Regimes are ordered σ_1 < σ_2 < σ_3 and named calm, turbulent, crisis.

(2) Hamilton filter (log-space): predicted ξ_{t|t−1} = Pᵀ ξ_{t−1|t−1}, filtered
ξ_{t|t} ∝ ξ_{t|t−1} ⊙ φ_t with φ_{t,j} = N(u_t; 0, σ_j²); log-likelihood Σ_t log(1ᵀ(ξ_{t|t−1} ⊙ φ_t)).
ξ_{1|0} = the stationary distribution of P.

(3) Kim smoother: ξ_{t|T} = ξ_{t|t} ⊙ (P (ξ_{t+1|T} ⊘ ξ_{t+1|t})).

(4) Estimation on training days by maximum likelihood (scipy, log σ_j and softmax-parametrised rows
of P), from 10 seeded random starts; keep the highest likelihood.

(5) Labels: k_t = argmax_j ξ_{t|T,j} (smoothed, ex post: the target of goal 1). Optional
`min_spell` (default 0, off): spells shorter than `min_spell` days are merged into the neighbour with
the higher mean smoothed probability (labels only, never inputs).

(6) Inputs available at day t: the filtered probabilities ξ_{t|t} and the one-day-ahead predicted
probabilities ξ_{t+1|t} = Pᵀ ξ_{t|t}.

## 3. Synthetic data: the paper's three setups, reproduced exactly (Section IV-A)

`regrnn.synth` generates the paper's sequences with their true regime paths s_t ∈ {1, 2}, from a
seeded generator. Each has **5,000 steps**, a scalar series x_t, target **y_t = x_{t+1}**, input x_t
(so in Sections 4–7 r_t is replaced by x_t for these sets), and the paper's 60/20/20 split. N(0, v)
denotes variance v, so N(0, 0.01) has standard deviation 0.1.

- **S1 · AR process with deterministic switching** (paper eq. 16): x_{t+1} = x_t + ε if
  mod(t, 1000) < 500 (regime 1, random walk), x_{t+1} = −0.9 x_t + ε if mod(t, 1000) ≥ 500
  (regime 2), ε ~ N(0, 0.01), x_0 = 0, t = 0, 1, ….
- **S2 · AR(3) with Markovian switching:** x_{t+1} = a_1 x_t + a_2 x_{t−1} + a_3 x_{t−2} + ε with
  (a_1, a_2, a_3) = (0.95, 0.5, −0.5) in regime 1 and (0.95, −0.5, 0.5) in regime 2, ε ~ N(0, 0.01),
  Ψ = [[0.998, 0.002], [0.004, 0.996]], s_0 = 1, x_{−2} = x_{−1} = x_0 = 0.
- **S3 · Sinusoid with Markovian switching:** x_t = A sin(θ_t) + ε_t with periods 50 (regime 1) and
  200 (regime 2), θ_{t+1} = θ_t + 2π / period(s_{t+1}) (the phase is carried across switches, so the
  signal stays continuous), θ_0 = 0, Ψ = [[0.99, 0.01], [0.01, 0.99]], ε_t ~ N(0, 0.0025). The paper
  gives magnitude 0.5 and then "scale the magnitude to half"; this is read as A = 0.25. Both readings
  are documented in the generator's docstring; A is a parameter.

The paper omits seeds, the initial regime and the phase rule; the choices above are binding. The
paper's Table I values belong to a different model (latent regimes) and are shown in the report for
reference only, never as targets.

**Regime labels on S1–S3.** In these sets the regimes differ in **dynamics, not variance** (equal
noise), so the KNS variance model of Section 2 cannot recover them. The checks therefore use the
**true labels** as the predefined regimes (`--labels true`): the belief input is one-hot(s_t), the
transition matrix is counted on training labels (row-normalised with 0.5 added to each count) and
plays the role of P in (6) and (9). The KNS run on S1–S3 is reported, not checked.

## 4. The regime-aware RNN

Inputs x_t: (r_t, r_t², ξ_{t|t}, optional exogenous columns), standardised with training
statistics (probabilities left as is).

(7) Regime-specific cells (paper eq. 7): h_t^(j) = tanh(W_hh^(j) h_{t−1} + W_xh^(j) x_t + b^(j)).

(8) Regime-weighted hidden state (paper eq. 10 with the KNS belief): h_t = Σ_j ξ_{t|t,j} h_t^(j); h_0 = 0.

(9) **Goal 1, regime head:** π_t = softmax(log ξ_{t+1|t} + W_r h_t + b_r), W_r, b_r initialised to
zero, so at initialisation π_t equals the KNS one-step forecast exactly and training learns only
departures from it. π_t is the forecast of k_{t+1}.

(10) **Goal 2, return head:** μ_t^(j) = w_y^(j)ᵀ h_t + c_j for each regime, and
ŷ_t = Σ_j π_{t,j} μ_t^(j), the forecast of r_{t+1}. Predictive density
p(r_{t+1}) = Σ_j π_{t,j} N(μ_t^(j), ς_j²), ς_j² = mean squared error of μ^(j) on training days with
k_{t+1} = j.

(11) Losses: regime L_1 = −(1/T) Σ_t log π_{t, k_{t+1}}; return L_2 = (1/T) Σ_t (r_{t+1} − ŷ_t)².

Special cases that must hold exactly: K = 1 with no regime head is a vanilla Elman RNN; with
W_r = b_r = 0, π_t = ξ_{t+1|t}; if ξ_{t|t} is one-hot, h_t = h_t^(argmax).

## 5. Training (paper Algorithm 1, in two stages)

(12) TBPTT(τ): the training sequence is processed in order; the hidden state is carried across
windows of τ steps and detached at each boundary; one Adam step (rate η) per window.

(13) **Stage 1 (regimes):** train cells and regime head on L_1. **Stage 2 (returns):** freeze them and
train the return head on L_2. Each stage: validation loss after every epoch (hidden state carried on
from training, no gradient), keep the best weights, stop after 20 epochs without improvement or 200
epochs.

(14) Grid on validation loss: n_h ∈ {4, 8, 16, 32, 64}, τ ∈ {4, 8, 16, 32, 64}, η ∈ {1e-4, 3e-4,
1e-3, 3e-3}; `draft` mode: n_h, τ ∈ {8, 16}, η = 1e-3, ≤ 30 epochs. Results to `results/grid.csv`.

## 6. Baselines

- **Regimes (goal 1):** the KNS forecast ξ_{t+1|t}, or on S1–S3 the counted chain (the network's
  starting point); persistence
  (probability 1 − 1e-3 on argmax ξ_{t|t}); a Markov chain counted on training labels; multinomial
  logistic regression of k_{t+1} on x_t; the network with K = 1 and the same head (regime-aware cells
  removed).
- **Returns (goal 2):** zero forecast; training mean; vanilla RNN (K = 1, no head, trained on L_2);
  ARMA(p, q), p, q ≤ 3, exact likelihood, order by validation MSE; the KNS model's own forecast (m);
  **MS-AR(p)** (the paper's MS-ARIMA comparison): Hamilton's model with switching constant, AR
  coefficients and variance, p ≤ 3, fitted with the filter of (2) by maximum likelihood, forecast
  Σ_j ξ_{t+1|t,j} (c_j + Σ_i a_{j,i} x_{t+1−i}).

## 7. Evaluation (test days; validation reported too)

(15) Regimes: log loss L_1, Brier score, accuracy, confusion matrix, and log loss and accuracy on
**switch days** (k_{t+1} ≠ k_t) and per true regime (a classifier that never predicts crisis must show
up here).

(16) Returns: RMSE, MAE, predictive log score.

(17) Diebold–Mariano (h = 1, HLN correction, Student-t): network vs the KNS forecast on regime log
loss; network vs zero on squared return errors.

The network's edge is reported, never presumed. Regimes are persistent, so persistence and the KNS
forecast are strong; the switch-day scores are the main test. Daily returns are close to
unpredictable in the mean, so a tie with zero on returns is acceptable.

## 8. Outputs and study command

- `results/metrics.json`, `results/predictions.csv` (date, r, ξ_{t|t}, k, π per model, ŷ per model),
  `results/kns.json` (m, σ, P, log-likelihood, regime shares and spells), `results/grid.csv`,
  `report.md` (one page). Every value reads back equal.
- Figures: (a) r_t with the regime-coloured background and σ_j bands; (b) test-set π_t against the
  realised regime; (c) confusion matrices of the network and the KNS forecast; (d) regime log loss
  (all days and switch days) and return RMSE per model; (e) validation loss by epoch for both stages.
- `scripts/run_study.py --data PATH [--start 1982-01-01 --end 2025-12-31
  --train-end 2014-12-31 --val-end 2023-12-31] | --synthetic {S1,S2,S3}
  [--labels kns|true] [--n N] [--seed S] [--draft] [--out DIR]` runs Sections 1–7 end to end;
  `--synthetic paper` runs S1–S3 and writes the Table I-style comparison.

## Testing rule (owner decision)

Every criterion is a **sanity check** (agreement with an independent calculation or a known
property, in seconds) or a **contract check** (signatures, exceptions, output files), with fixed
seeds. Figures and real-data numbers are left to the owner.

## Acceptance

- Data and KNS: the loader converts `sprtrn` to per cent log returns, applies the date window and
  raises on duplicates; the filter's log-likelihood equals brute-force enumeration over all 3^T paths
  for T = 7, and smoothed probabilities equal the brute-force posterior marginals to 1e-10; filtered
  probabilities at t are unchanged when data after t are altered; the fit returns regimes ordered by
  σ and a log-likelihood at least as high as every one of its starts.
- Paper set S1: the regime path equals the mod(t, 1000) pattern exactly (regime 1 for t mod 1000 < 500);
  the noise recovered by inverting each regime's recursion, ε_t = x_{t+1} − (x_t or −0.9 x_t), equals
  the generator's draws to 1e-12 and has variance 0.01 within 6%; the same seed gives a bit-identical
  series.
- Paper set S2: on 1,000,000 steps the empirical transition frequencies are within 4 standard errors
  of Ψ; on the 5,000-step series, OLS of x_{t+1} on (x_t, x_{t−1}, x_{t−2}) within each true regime
  recovers (a_1, a_2, a_3) within 3 standard errors and the residual variance within 10% of 0.01.
- Paper set S3: on 1,000,000 steps the transition frequencies are within 4 standard errors of Ψ; the
  phase increments θ_{t+1} − θ_t equal 2π/50 or 2π/200 according to s_{t+1} to 1e-12; x_t − A sin θ_t
  has variance 0.0025 within 6%; the peak of the periodogram of the noise-free signal over each
  regime's spells of length ≥ 400 lies at the period of that regime (±5%).
- Model: K = 1 without a head equals a hand-written numpy Elman RNN to 1e-12; at initialisation
  π_t = ξ_{t+1|t} exactly; one-hot beliefs select one cell; autograd gradients of L_1 and L_2 match
  central finite differences (relative error < 1e-5) for T = 12, n_h = 3, K = 3; with truncation τ the
  gradient with respect to inputs more than τ steps before a window's end is exactly zero, and τ ≥ T
  reproduces full backpropagation.
- Training mechanics: identical seeds give bit-identical weights; returned weights have the lowest
  validation loss seen; early stopping triggers after 20 epochs without improvement; stage 2 leaves
  stage-1 weights unchanged.
- Forecasting on the paper's sets (5,000 steps, true labels, draft grid, fixed seed, test split): the
  regime-aware network's RMSE of ŷ_t against x_{t+1} is at most 0.95 × the vanilla RNN's on S1 and at
  most 1.00 × on S2 and S3; on S2 and S3 its regime log loss is at most 0.01 nats above the counted
  chain's (no information beyond the chain exists, so the head must not hurt). RMSE relative to the
  noise standard deviation (0.1, 0.1, 0.05) and the paper's Table I values are reported, not checked.
- Baselines and evaluation: ARMA(1,1) on 5,000 points recovers its coefficients within 3 standard
  errors; every forecast at t is unchanged when data after t are altered; metrics and DM match
  hand-computed fixtures, and DM rejects at 5% in at most 10% of 200 replications of two equally good
  forecasts; Brier is 0 for a perfect forecast.
- Study: `--synthetic S1 --draft` (5,000 steps) writes every output and figure in under 180 s in the
  sandbox, including a table of test RMSE and MAE for every model on S1–S3 laid out like the paper's
  Table I; `--data` on a 2,000-row fixture in the owner's schema completes and writes the same files.

## Suggested milestones (at most 5 criteria each)

- **M1** · Loader, KNS filter, smoother, estimation and labels; the counted chain (§1–2).
- **M2** · The paper's synthetic sets S1–S3 reproduced exactly (§3).
- **M3** · The regime-aware RNN: cells, belief-weighted state, regime head, return head, density,
  losses, special cases, gradient and TBPTT checks (§4).
- **M4** · Two-stage training with TBPTT, early stopping, grid and draft mode; forecasting checks on
  S1–S3 (§5).
- **M5** · Regime and return baselines, including MS-AR(p) (§6).
- **M6** · Evaluation, outputs, figures, the Table I-style comparison, `report.md`,
  `scripts/run_study.py` and the timed run (§7–8).

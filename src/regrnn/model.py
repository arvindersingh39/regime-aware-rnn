"""Regime-aware RNN model, input alignment/standardisation, losses, density, and TBPTT."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.special import logsumexp
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.use_deterministic_algorithms(True)

_PROB_CLAMP_MIN = 1e-300


def align_next_step(
    r: np.ndarray,
    xi_filt: np.ndarray,
    P: np.ndarray,
    k: np.ndarray,
    exog: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Align N+1 dated observations into N next-step prediction rows.

    Row t in 0..N-1 holds inputs dated <= t (r_t, xi_{t|t}, xi_{t+1|t} = P^T xi_{t|t},
    and optionally exog_t) and targets dated t+1 (r_{t+1}, k_{t+1}), dropping day N
    from all inputs. Regime ids k are 0-based integers in [0, K-1].

    Args:
        r: Return series [N+1] float64, dated 0..N.
        xi_filt: Filtered beliefs [N+1, K] float64, dated 0..N.
        P: Row-stochastic transition matrix [K, K] float64.
        k: Regime labels [N+1] int in [0, K-1], dated 0..N.
        exog: Optional exogenous features [N+1, m] float64 (m >= 1), dated 0..N.

    Returns:
        dict with keys 'r_t' [N] float64, 'xi_filt' [N, K] float64,
        'xi_pred' [N, K] float64, 'r_next' [N] float64, 'k_next' [N] int64,
        plus 'exog' [N, m] float64 when exog is not None.
    """
    r_arr = np.asarray(r, dtype=np.float64)
    xi_arr = np.asarray(xi_filt, dtype=np.float64)
    P_arr = np.asarray(P, dtype=np.float64)
    k_raw = np.asarray(k)
    if np.issubdtype(k_raw.dtype, np.floating) or k_raw.dtype == np.bool_:
        raise ValueError("k must contain integer regime labels")
    k_arr = k_raw.astype(np.int64, copy=False)

    if r_arr.ndim != 1 or r_arr.shape[0] < 2:
        raise ValueError(f"r must be 1D with length N+1 >= 2, got shape {r_arr.shape}")
    n_plus_1 = r_arr.shape[0]

    if k_arr.ndim != 1 or k_arr.shape[0] != n_plus_1:
        raise ValueError(f"k must be 1D with length {n_plus_1}, got shape {k_arr.shape}")

    if xi_arr.ndim != 2 or xi_arr.shape[0] != n_plus_1 or xi_arr.shape[1] < 1:
        raise ValueError(
            f"xi_filt must be 2D with shape ({n_plus_1}, K) and K >= 1, got {xi_arr.shape}"
        )
    K = xi_arr.shape[1]

    if P_arr.ndim != 2 or P_arr.shape != (K, K):
        raise ValueError(f"P must have shape ({K}, {K}), got {P_arr.shape}")

    if np.any(k_arr < 0) or np.any(k_arr >= K):
        raise ValueError(f"k must contain 0-based regime ids in [0, {K - 1}]")

    exog_arr: np.ndarray | None = None
    if exog is not None:
        exog_arr = np.asarray(exog, dtype=np.float64)
        if exog_arr.ndim != 2 or exog_arr.shape[0] != n_plus_1 or exog_arr.shape[1] < 1:
            raise ValueError(
                f"exog must be 2D with shape ({n_plus_1}, m) and m >= 1, got {exog_arr.shape}"
            )

    xi_filt_aligned = xi_arr[:-1].copy()
    xi_pred = np.asarray(xi_filt_aligned @ P_arr, dtype=np.float64)

    out: dict[str, np.ndarray] = {
        "r_t": r_arr[:-1].copy(),
        "xi_filt": xi_filt_aligned,
        "xi_pred": xi_pred,
        "r_next": r_arr[1:].copy(),
        "k_next": k_arr[1:].copy(),
    }
    if exog_arr is not None:
        out["exog"] = exog_arr[:-1].copy()
    return out


def build_inputs(
    r: np.ndarray,
    xi_filt: np.ndarray,
    train_mask: np.ndarray,
    exog: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Construct [r, r^2, xi_filt, exog] and standardise non-probability columns.

    All inputs (r [T], xi_filt [T, K], and optional exog [T, m]) must already be
    aligned to length T with row t containing only data dated <= t (as produced by
    align_next_step). Mean and population std (ddof=0) are computed on rows where
    train_mask is True only and applied to all rows. Probability columns (xi_filt)
    are left unchanged. Raises ValueError if train_mask has no True entries or any
    non-probability column std is 0.

    Returns:
        (x, stats) where x is float64 [T, 2+K+m] and
        stats is {'mean': ndarray [2+m], 'std': ndarray [2+m], 'cols': list[int]}.
    """
    r_arr = np.asarray(r, dtype=np.float64)
    xi_arr = np.asarray(xi_filt, dtype=np.float64)
    mask_arr = np.asarray(train_mask)

    if r_arr.ndim != 1 or r_arr.shape[0] < 1:
        raise ValueError(f"r must be 1D with length T >= 1, got shape {r_arr.shape}")
    T = r_arr.shape[0]

    if xi_arr.ndim != 2 or xi_arr.shape[0] != T or xi_arr.shape[1] < 1:
        raise ValueError(
            f"xi_filt must be 2D with shape ({T}, K) and K >= 1, got {xi_arr.shape}"
        )
    K = xi_arr.shape[1]

    if mask_arr.ndim != 1 or mask_arr.shape[0] != T or mask_arr.dtype != np.bool_:
        raise ValueError(f"train_mask must be a 1D boolean array of length {T}")
    if not np.any(mask_arr):
        raise ValueError("train_mask must contain at least one True entry")

    parts = [r_arr[:, None], (r_arr ** 2)[:, None], xi_arr]
    if exog is not None:
        exog_arr = np.asarray(exog, dtype=np.float64)
        if exog_arr.ndim != 2 or exog_arr.shape[0] != T or exog_arr.shape[1] < 1:
            raise ValueError(
                f"exog must be 2D with shape ({T}, m) and m >= 1, got {exog_arr.shape}"
            )
        parts.append(exog_arr)

    x = np.concatenate(parts, axis=1).astype(np.float64, copy=True)
    cols = [0, 1] + list(range(2 + K, x.shape[1]))

    train_vals = x[mask_arr][:, cols]
    mean = np.mean(train_vals, axis=0, dtype=np.float64)
    std = np.std(train_vals, axis=0, ddof=0, dtype=np.float64)

    if not np.all(np.isfinite(mean)) or not np.all(np.isfinite(std)) or np.any(std == 0.0):
        raise ValueError("Non-probability training columns must have finite, non-zero std")

    x[:, cols] = (x[:, cols] - mean) / std
    stats: dict[str, Any] = {"mean": mean, "std": std, "cols": cols}
    return x, stats


class RegimeRNN(nn.Module):
    """Regime-aware Elman RNN in CPU float64 with optional regime-forecast head.

    Parameters:
        W_hh [K, n_h, n_h], W_xh [K, n_h, d_in], b [K, n_h],
        w_y [K, n_h], c [K], and (when regime_head=True) W_r [K, n_h], b_r [K].
    Xavier-uniform init per regime slice via a seeded torch.Generator for
    W_hh, W_xh, w_y; zeros for b, c, W_r, b_r.
    """

    def __init__(
        self,
        d_in: int,
        n_h: int,
        K: int,
        regime_head: bool = True,
        seed: int = 0,
    ) -> None:
        """Initialise parameters in torch.float64 with deterministic seeding."""
        super().__init__()
        torch.use_deterministic_algorithms(True)

        if d_in < 1 or n_h < 1 or K < 1:
            raise ValueError(
                f"d_in, n_h, and K must all be >= 1, got d_in={d_in}, n_h={n_h}, K={K}"
            )

        self.d_in = int(d_in)
        self.n_h = int(n_h)
        self.K = int(K)
        self.regime_head = bool(regime_head)
        self.seed = int(seed)

        gen = torch.Generator(device="cpu").manual_seed(self.seed)

        def _xavier_slices(
            shape: tuple[int, ...],
            fan_in: int,
            fan_out: int,
        ) -> torch.Tensor:
            a = math.sqrt(6.0 / (fan_in + fan_out))
            slices = [
                torch.rand(shape, generator=gen, dtype=torch.float64, device="cpu") * (2.0 * a) - a
                for _ in range(self.K)
            ]
            return torch.stack(slices, dim=0)

        self.W_hh = nn.Parameter(_xavier_slices((self.n_h, self.n_h), self.n_h, self.n_h))
        self.W_xh = nn.Parameter(_xavier_slices((self.n_h, self.d_in), self.d_in, self.n_h))
        self.b = nn.Parameter(torch.zeros((self.K, self.n_h), dtype=torch.float64, device="cpu"))
        self.w_y = nn.Parameter(_xavier_slices((self.n_h,), self.n_h, 1))
        self.c = nn.Parameter(torch.zeros((self.K,), dtype=torch.float64, device="cpu"))

        if self.regime_head:
            self.W_r = nn.Parameter(
                torch.zeros((self.K, self.n_h), dtype=torch.float64, device="cpu")
            )
            self.b_r = nn.Parameter(
                torch.zeros((self.K,), dtype=torch.float64, device="cpu")
            )

    def cell_step(
        self,
        x_t: torch.Tensor,
        h_prev: torch.Tensor,
    ) -> torch.Tensor:
        """Compute per-regime candidate hidden states for one time step.

        Evaluates h_t^(j) = tanh(W_hh[j] @ h_prev + W_xh[j] @ x_t + b[j]) for
        j = 0..K-1 using the exact per-slice op path used by forward().

        Args:
            x_t: Input feature vector [d_in] float64.
            h_prev: Previous hidden state [n_h] float64.

        Returns:
            Candidate hidden states [K, n_h] float64.
        """
        if x_t.dtype != torch.float64 or h_prev.dtype != torch.float64:
            raise ValueError("x_t and h_prev must have dtype torch.float64")
        if x_t.shape != (self.d_in,):
            raise ValueError(f"x_t must have shape ({self.d_in},), got {tuple(x_t.shape)}")
        if h_prev.shape != (self.n_h,):
            raise ValueError(f"h_prev must have shape ({self.n_h},), got {tuple(h_prev.shape)}")

        return torch.stack(
            [
                torch.tanh(self.W_hh[j] @ h_prev + self.W_xh[j] @ x_t + self.b[j])
                for j in range(self.K)
            ],
            dim=0,
        )

    def forward(
        self,
        x: torch.Tensor,
        xi_filt: torch.Tensor,
        xi_pred: torch.Tensor,
        h0: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Run the regime-aware RNN over T steps in float64.

        Args:
            x: Input features [T, d_in] float64.
            xi_filt: Filtered regime beliefs xi_{t|t} [T, K] float64.
            xi_pred: One-step predicted beliefs xi_{t+1|t} [T, K] float64.
            h0: Initial hidden state [n_h] float64, or None for zeros.

        Returns:
            dict with 'h' [T, n_h], 'h_cand' [T, K, n_h], 'pi' [T, K],
            'logits' [T, K], 'mu' [T, K], 'yhat' [T], and 'h_last' [n_h]
            (all float64).
        """
        if (
            x.dtype != torch.float64
            or xi_filt.dtype != torch.float64
            or xi_pred.dtype != torch.float64
        ):
            raise ValueError("x, xi_filt, and xi_pred must have dtype torch.float64")
        if x.ndim != 2 or x.shape[0] < 1 or x.shape[1] != self.d_in:
            raise ValueError(
                f"x must have shape (T, {self.d_in}) with T >= 1, got {tuple(x.shape)}"
            )
        T = x.shape[0]
        if xi_filt.shape != (T, self.K):
            raise ValueError(
                f"xi_filt must have shape ({T}, {self.K}), got {tuple(xi_filt.shape)}"
            )
        if xi_pred.shape != (T, self.K):
            raise ValueError(
                f"xi_pred must have shape ({T}, {self.K}), got {tuple(xi_pred.shape)}"
            )

        if h0 is None:
            h_prev = torch.zeros((self.n_h,), dtype=torch.float64, device=x.device)
        else:
            if h0.dtype != torch.float64:
                raise ValueError("h0 must have dtype torch.float64")
            if h0.shape != (self.n_h,):
                raise ValueError(f"h0 must have shape ({self.n_h},), got {tuple(h0.shape)}")
            h_prev = h0

        h_list: list[torch.Tensor] = []
        h_cand_list: list[torch.Tensor] = []
        pi_list: list[torch.Tensor] = []
        logits_list: list[torch.Tensor] = []
        mu_list: list[torch.Tensor] = []
        yhat_list: list[torch.Tensor] = []

        for t in range(T):
            h_cand_t = self.cell_step(x[t], h_prev)
            h_t = xi_filt[t, 0] * h_cand_t[0]
            for j in range(1, self.K):
                h_t = h_t + xi_filt[t, j] * h_cand_t[j]

            if self.regime_head:
                logits_t = (
                    torch.log(torch.clamp(xi_pred[t], min=_PROB_CLAMP_MIN))
                    + self.W_r @ h_t
                    + self.b_r
                )
                pi_t = torch.softmax(logits_t, dim=-1)
            elif self.K == 1:
                logits_t = torch.zeros((1,), dtype=torch.float64, device=x.device)
                pi_t = torch.ones((1,), dtype=torch.float64, device=x.device)
            else:
                logits_t = torch.log(torch.clamp(xi_pred[t], min=_PROB_CLAMP_MIN))
                pi_t = torch.softmax(logits_t, dim=-1)

            mu_t = self.w_y @ h_t + self.c
            if (not self.regime_head) and (self.K == 1):
                yhat_t = mu_t[0]
            else:
                yhat_t = torch.sum(pi_t * mu_t)

            h_list.append(h_t)
            h_cand_list.append(h_cand_t)
            pi_list.append(pi_t)
            logits_list.append(logits_t)
            mu_list.append(mu_t)
            yhat_list.append(yhat_t)

            h_prev = h_t

        return {
            "h": torch.stack(h_list, dim=0),
            "h_cand": torch.stack(h_cand_list, dim=0),
            "pi": torch.stack(pi_list, dim=0),
            "logits": torch.stack(logits_list, dim=0),
            "mu": torch.stack(mu_list, dim=0),
            "yhat": torch.stack(yhat_list, dim=0),
            "h_last": h_prev,
        }


def loss_regime(out: dict[str, torch.Tensor], k_next: torch.Tensor) -> torch.Tensor:
    """Compute regime cross-entropy L_1 = -mean_t log_softmax(logits_t)[k_{t+1}] in nats.

    Returns:
        Scalar float64 tensor [].
    """
    logits = out["logits"]
    if logits.dtype != torch.float64 or logits.ndim != 2 or logits.shape[0] < 1:
        raise ValueError("out['logits'] must be a 2D float64 tensor with T >= 1")
    if k_next.is_floating_point() or k_next.dtype == torch.bool:
        raise ValueError("k_next must be an integer tensor")
    T, K = logits.shape
    if k_next.ndim != 1 or k_next.shape[0] != T:
        raise ValueError(f"k_next must have shape ({T},), got {tuple(k_next.shape)}")

    k_idx = k_next.long()
    if torch.any(k_idx < 0) or torch.any(k_idx >= K):
        raise ValueError(f"k_next entries must be in [0, {K - 1}]")

    log_probs = F.log_softmax(logits, dim=-1)
    t_idx = torch.arange(T, dtype=torch.long, device=logits.device)
    return -log_probs[t_idx, k_idx].mean()


def loss_return(out: dict[str, torch.Tensor], r_next: torch.Tensor) -> torch.Tensor:
    """Compute return MSE L_2 = mean_t (r_{t+1} - yhat_t)^2 in r units^2.

    Returns:
        Scalar float64 tensor [].
    """
    yhat = out["yhat"]
    if yhat.dtype != torch.float64 or yhat.ndim != 1 or yhat.shape[0] < 1:
        raise ValueError("out['yhat'] must be a 1D float64 tensor with T >= 1")
    if r_next.dtype != torch.float64:
        raise ValueError("r_next must have dtype torch.float64")
    if r_next.shape != yhat.shape:
        raise ValueError(f"r_next must have shape {tuple(yhat.shape)}, got {tuple(r_next.shape)}")

    return torch.mean((r_next - yhat) ** 2)


def fit_residual_variances(
    mu: np.ndarray,
    yhat: np.ndarray,
    r_next: np.ndarray,
    k_next: np.ndarray,
) -> tuple[np.ndarray, list[int]]:
    """Estimate regime residual variances var_j = mean_{k_{t+1}=j} (r_{t+1} - mu_{t,j})^2.

    Regimes absent from k_next fall back to the pooled MSE of yhat and are recorded
    in the returned fallback list.

    Returns:
        (var [K] float64, fallback_regimes list[int]).
    """
    mu_arr = np.asarray(mu, dtype=np.float64)
    yhat_arr = np.asarray(yhat, dtype=np.float64)
    r_arr = np.asarray(r_next, dtype=np.float64)
    k_raw = np.asarray(k_next)
    if np.issubdtype(k_raw.dtype, np.floating) or k_raw.dtype == np.bool_:
        raise ValueError("k_next must contain integer regime labels")
    k_arr = k_raw.astype(np.int64, copy=False)

    if mu_arr.ndim != 2 or mu_arr.shape[0] < 1 or mu_arr.shape[1] < 1:
        raise ValueError(f"mu must be 2D [T, K] with T, K >= 1, got {mu_arr.shape}")
    T, K = mu_arr.shape
    if yhat_arr.shape != (T,) or r_arr.shape != (T,) or k_arr.shape != (T,):
        raise ValueError(f"yhat, r_next, and k_next must each have shape ({T},)")
    if np.any(k_arr < 0) or np.any(k_arr >= K):
        raise ValueError(f"k_next entries must be in [0, {K - 1}]")

    pooled = float(np.mean((r_arr - yhat_arr) ** 2))
    var = np.empty(K, dtype=np.float64)
    fallback: list[int] = []

    for j in range(K):
        mask = k_arr == j
        if np.any(mask):
            var[j] = float(np.mean((r_arr[mask] - mu_arr[mask, j]) ** 2))
        else:
            var[j] = pooled
            fallback.append(int(j))

    return var, fallback


def log_density(
    pi: np.ndarray,
    mu: np.ndarray,
    var: np.ndarray,
    r_next: np.ndarray,
) -> np.ndarray:
    """Evaluate log predictive mixture density log sum_j pi_{t,j} N(r_{t+1}; mu_{t,j}, var_j).

    Uses scipy.special.logsumexp in float64. Raises ValueError if any var <= 0.

    Returns:
        Log densities [T] float64.
    """
    pi_arr = np.asarray(pi, dtype=np.float64)
    mu_arr = np.asarray(mu, dtype=np.float64)
    var_arr = np.asarray(var, dtype=np.float64)
    r_arr = np.asarray(r_next, dtype=np.float64)

    if pi_arr.ndim != 2 or pi_arr.shape[0] < 1 or pi_arr.shape[1] < 1:
        raise ValueError(f"pi must be 2D [T, K] with T, K >= 1, got {pi_arr.shape}")
    T, K = pi_arr.shape
    if mu_arr.shape != (T, K):
        raise ValueError(f"mu must have shape ({T}, {K}), got {mu_arr.shape}")
    if var_arr.shape != (K,):
        raise ValueError(f"var must have shape ({K},), got {var_arr.shape}")
    if r_arr.shape != (T,):
        raise ValueError(f"r_next must have shape ({T},), got {r_arr.shape}")

    if not np.all(np.isfinite(var_arr)) or np.any(var_arr <= 0.0):
        raise ValueError("All entries of var must be finite and strictly positive")
    if np.any(pi_arr < 0.0):
        raise ValueError("Mixture weights pi must be non-negative")

    with np.errstate(divide="ignore", over="ignore"):
        log_pi = np.where(pi_arr > 0.0, np.log(pi_arr), -np.inf)
        log_gauss = -0.5 * (
            np.log(2.0 * np.pi * var_arr[None, :])
            + ((r_arr[:, None] - mu_arr) ** 2) / var_arr[None, :]
        )
        log_comp = log_pi + log_gauss

    return np.asarray(logsumexp(log_comp, axis=1), dtype=np.float64)


def tbptt_grads(
    model: RegimeRNN,
    x: torch.Tensor,
    xi_filt: torch.Tensor,
    xi_pred: torch.Tensor,
    k_next: torch.Tensor,
    r_next: torch.Tensor,
    tau: int,
    loss: str,
) -> tuple[list[dict[str, torch.Tensor]], list[torch.Tensor]]:
    """Compute truncated BPTT gradients over consecutive windows of length tau.

    Detaches h_last between windows; each window loss is the mean over that window.
    No optimiser step is performed.

    Args:
        model: RegimeRNN instance.
        x: Inputs [T, d_in] float64.
        xi_filt: Filtered beliefs [T, K] float64.
        xi_pred: Predicted beliefs [T, K] float64.
        k_next: Target regimes [T] int64.
        r_next: Target returns [T] float64.
        tau: Truncation window length (>= 1).
        loss: Either 'L1' or 'L2'.

    Returns:
        (param_grads_per_window, dx_per_window), where each param grad dict maps
        parameter name to detached float64 tensor and each dx has shape [T, d_in].
    """
    if isinstance(tau, bool) or not isinstance(tau, int) or tau < 1:
        raise ValueError(f"tau must be an integer >= 1, got {tau!r}")
    if loss not in ("L1", "L2"):
        raise ValueError(f"loss must be 'L1' or 'L2', got {loss!r}")

    if (
        x.dtype != torch.float64
        or xi_filt.dtype != torch.float64
        or xi_pred.dtype != torch.float64
        or r_next.dtype != torch.float64
    ):
        raise ValueError("x, xi_filt, xi_pred, and r_next must have dtype torch.float64")
    if x.ndim != 2 or x.shape[0] < 1 or x.shape[1] != model.d_in:
        raise ValueError(
            f"x must have shape (T, {model.d_in}) with T >= 1, got {tuple(x.shape)}"
        )
    T = x.shape[0]
    if xi_filt.shape != (T, model.K) or xi_pred.shape != (T, model.K):
        raise ValueError(f"xi_filt and xi_pred must have shape ({T}, {model.K})")
    if r_next.shape != (T,) or k_next.shape != (T,):
        raise ValueError(f"r_next and k_next must have shape ({T},)")

    x_leaf = x.detach().clone().to(torch.float64).requires_grad_(True)
    named_params = list(model.named_parameters())
    param_names = [name for name, _ in named_params]
    params = [p for _, p in named_params]

    param_grads_list: list[dict[str, torch.Tensor]] = []
    dx_list: list[torch.Tensor] = []
    h_prev: torch.Tensor | None = None

    for start in range(0, T, tau):
        end = min(start + tau, T)
        out = model(
            x_leaf[start:end],
            xi_filt[start:end],
            xi_pred[start:end],
            h0=h_prev,
        )
        if loss == "L1":
            win_loss = loss_regime(out, k_next[start:end])
        else:
            win_loss = loss_return(out, r_next[start:end])

        grads = torch.autograd.grad(
            win_loss,
            [*params, x_leaf],
            allow_unused=True,
        )

        p_grads = {
            name: (torch.zeros_like(p) if g is None else g.detach().clone())
            for name, p, g in zip(param_names, params, grads[:-1])
        }
        g_x = grads[-1]
        dx = torch.zeros_like(x_leaf) if g_x is None else g_x.detach().clone()

        param_grads_list.append(p_grads)
        dx_list.append(dx)
        h_prev = out["h_last"].detach()

    return param_grads_list, dx_list

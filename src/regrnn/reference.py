"""Pure NumPy reference implementations for M3 verification (no PyTorch)."""

from __future__ import annotations

import numpy as np

_PROB_CLAMP_MIN = 1e-300


def numpy_elman(
    x: np.ndarray,
    W_hh: np.ndarray,
    W_xh: np.ndarray,
    b: np.ndarray,
    h0: np.ndarray | float | None = None,
) -> np.ndarray:
    """Pure NumPy float64 Elman RNN: h_t = tanh(W_hh @ h_{t-1} + W_xh @ x_t + b).

    Args:
        x: Inputs [T, d] float64.
        W_hh: Recurrent weights [n_h, n_h] float64.
        W_xh: Input weights [n_h, d] float64.
        b: Bias [n_h] float64.
        h0: Initial hidden state [n_h], scalar, or None (zeros).

    Returns:
        Hidden states h [T, n_h] float64.
    """
    x_arr = np.asarray(x, dtype=np.float64)
    W_hh_arr = np.asarray(W_hh, dtype=np.float64)
    W_xh_arr = np.asarray(W_xh, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64)

    if x_arr.ndim != 2 or x_arr.shape[0] < 1:
        raise ValueError(f"x must be 2D [T, d] with T >= 1, got {x_arr.shape}")
    T, d = x_arr.shape

    if W_hh_arr.ndim != 2 or W_hh_arr.shape[0] != W_hh_arr.shape[1] or W_hh_arr.shape[0] < 1:
        raise ValueError(f"W_hh must be square [n_h, n_h] with n_h >= 1, got {W_hh_arr.shape}")
    n_h = W_hh_arr.shape[0]

    if W_xh_arr.shape != (n_h, d):
        raise ValueError(f"W_xh must have shape ({n_h}, {d}), got {W_xh_arr.shape}")
    if b_arr.shape != (n_h,):
        raise ValueError(f"b must have shape ({n_h},), got {b_arr.shape}")

    if h0 is None:
        h_prev = np.zeros(n_h, dtype=np.float64)
    elif np.ndim(h0) == 0:
        h_prev = np.full(n_h, float(h0), dtype=np.float64)
    else:
        h_prev = np.asarray(h0, dtype=np.float64).copy()
        if h_prev.shape != (n_h,):
            raise ValueError(f"h0 must have shape ({n_h},), got {h_prev.shape}")

    h = np.empty((T, n_h), dtype=np.float64)
    for t in range(T):
        h_prev = np.tanh(W_hh_arr @ h_prev + W_xh_arr @ x_arr[t] + b_arr)
        h[t] = h_prev
    return h


def numpy_heads(
    h: np.ndarray,
    xi_pred: np.ndarray,
    W_r: np.ndarray,
    b_r: np.ndarray,
    w_y: np.ndarray,
    c: np.ndarray,
    var: np.ndarray,
    r_next: np.ndarray,
    k_next: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float, float, np.ndarray]:
    """Pure NumPy reference for regime/return heads, losses, and mixture log density.

    Computes log-softmax and log-sum-exp by hand via max-shift in float64.

    Args:
        h: Hidden states [T, n_h] float64.
        xi_pred: Predicted beliefs [T, K] float64.
        W_r: Regime head weights [K, n_h] float64.
        b_r: Regime head bias [K] float64.
        w_y: Return head weights [K, n_h] float64.
        c: Return head bias [K] float64.
        var: Regime residual variances [K] float64 (> 0).
        r_next: Target returns [T] float64.
        k_next: Target regime ids [T] int.

    Returns:
        (pi [T, K], yhat [T], L1 float, L2 float, logdens [T]).
    """
    h_arr = np.asarray(h, dtype=np.float64)
    xi_arr = np.asarray(xi_pred, dtype=np.float64)
    W_r_arr = np.asarray(W_r, dtype=np.float64)
    b_r_arr = np.asarray(b_r, dtype=np.float64)
    w_y_arr = np.asarray(w_y, dtype=np.float64)
    c_arr = np.asarray(c, dtype=np.float64)
    var_arr = np.asarray(var, dtype=np.float64)
    r_arr = np.asarray(r_next, dtype=np.float64)
    k_raw = np.asarray(k_next)
    if np.issubdtype(k_raw.dtype, np.floating) or k_raw.dtype == np.bool_:
        raise ValueError("k_next must contain integer regime labels")
    k_arr = k_raw.astype(np.int64, copy=False)

    if h_arr.ndim != 2 or h_arr.shape[0] < 1 or h_arr.shape[1] < 1:
        raise ValueError(f"h must be 2D [T, n_h] with T, n_h >= 1, got {h_arr.shape}")
    T, n_h = h_arr.shape
    if xi_arr.ndim != 2 or xi_arr.shape[0] != T or xi_arr.shape[1] < 1:
        raise ValueError(f"xi_pred must be 2D ({T}, K) with K >= 1, got {xi_arr.shape}")
    K = xi_arr.shape[1]

    if W_r_arr.shape != (K, n_h):
        raise ValueError(f"W_r must have shape ({K}, {n_h}), got {W_r_arr.shape}")
    if b_r_arr.shape != (K,):
        raise ValueError(f"b_r must have shape ({K},), got {b_r_arr.shape}")
    if w_y_arr.shape != (K, n_h):
        raise ValueError(f"w_y must have shape ({K}, {n_h}), got {w_y_arr.shape}")
    if c_arr.shape != (K,):
        raise ValueError(f"c must have shape ({K},), got {c_arr.shape}")
    if var_arr.shape != (K,):
        raise ValueError(f"var must have shape ({K},), got {var_arr.shape}")
    if r_arr.shape != (T,) or k_arr.shape != (T,):
        raise ValueError(f"r_next and k_next must have shape ({T},)")
    if np.any(k_arr < 0) or np.any(k_arr >= K):
        raise ValueError(f"k_next entries must be in [0, {K - 1}]")
    if not np.all(np.isfinite(var_arr)) or np.any(var_arr <= 0.0):
        raise ValueError("All entries of var must be finite and strictly positive")

    logits = np.log(np.maximum(xi_arr, _PROB_CLAMP_MIN)) + h_arr @ W_r_arr.T + b_r_arr[None, :]

    # Hand-computed log-softmax via max-shift
    max_logits = np.max(logits, axis=1, keepdims=True)
    shifted = logits - max_logits
    log_denom = np.log(np.sum(np.exp(shifted), axis=1, keepdims=True))
    log_pi = shifted - log_denom
    pi = np.exp(log_pi)

    mu = h_arr @ w_y_arr.T + c_arr[None, :]
    yhat = np.sum(pi * mu, axis=1)

    t_idx = np.arange(T, dtype=np.int64)
    L1 = float(-np.mean(log_pi[t_idx, k_arr]))
    L2 = float(np.mean((r_arr - yhat) ** 2))

    # Hand-computed mixture log density via max-shift log-sum-exp
    with np.errstate(divide="ignore", over="ignore"):
        log_weight = np.where(pi > 0.0, np.log(pi), -np.inf)
        log_gauss = -0.5 * (
            np.log(2.0 * np.pi * var_arr[None, :])
            + ((r_arr[:, None] - mu) ** 2) / var_arr[None, :]
        )
        log_comp = log_weight + log_gauss

    max_comp = np.max(log_comp, axis=1, keepdims=True)
    # Handle rows where all components are -inf safely
    finite_max = np.where(np.isfinite(max_comp), max_comp, 0.0)
    logdens = (
        finite_max[:, 0]
        + np.log(np.sum(np.exp(log_comp - finite_max), axis=1))
    )

    return pi, yhat, L1, L2, logdens.astype(np.float64, copy=False)

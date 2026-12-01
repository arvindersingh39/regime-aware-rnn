"""K-state KNS variance-switching Markov model: filter, smoother, ML fit, labels."""

from __future__ import annotations

from dataclasses import dataclass
import itertools
import math

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp


_STOCHASTIC_ATOL = 1e-8
_LOG_SIGMA_BOUNDS = (-15.0, 15.0)
_LOGIT_BOUNDS = (-30.0, 30.0)


@dataclass(frozen=True)
class KNSParams:
    """Parameters of a K-state KNS variance-switching model.

    Attributes:
        m: Constant mean return in per cent.
        sigma: Regime standard deviations in per cent, shape ``(K,)``, float64, > 0.
        P: Markov transition matrix with ``P[i, j] = P(s_{t+1}=j | s_t=i)``,
            shape ``(K, K)``, float64, non-negative rows summing to 1.
    """

    m: float
    sigma: np.ndarray
    P: np.ndarray


def _safe_log(x: np.ndarray) -> np.ndarray:
    """Compute elementwise natural log with ``-inf`` for non-positive entries."""
    out = np.full(x.shape, -np.inf, dtype=np.float64)
    pos = x > 0.0
    out[pos] = np.log(x[pos])
    return out


def _validate_transition_matrix(P: np.ndarray) -> np.ndarray:
    """Validate that P is a finite KxK row-stochastic float64 matrix."""
    P_arr = np.asarray(P, dtype=np.float64)
    if P_arr.ndim != 2 or P_arr.shape[0] != P_arr.shape[1] or P_arr.shape[0] < 1:
        raise ValueError("Transition matrix P must be a non-empty square 2D array.")
    if not np.all(np.isfinite(P_arr)):
        raise ValueError("Transition matrix P must contain only finite values.")
    if np.any(P_arr < 0.0):
        raise ValueError("Transition matrix P must be non-negative.")
    row_sums = P_arr.sum(axis=1)
    if not np.allclose(row_sums, 1.0, atol=_STOCHASTIC_ATOL, rtol=0.0):
        raise ValueError("Rows of transition matrix P must sum to 1.")
    return P_arr


def _validate_params(params: KNSParams) -> tuple[float, np.ndarray, np.ndarray]:
    """Validate KNSParams and return float64 (m, sigma, P)."""
    m = float(params.m)
    if not math.isfinite(m):
        raise ValueError("Mean m must be finite.")
    sigma = np.asarray(params.sigma, dtype=np.float64)
    if sigma.ndim != 1 or sigma.shape[0] < 1:
        raise ValueError("sigma must be a non-empty 1D array.")
    if not np.all(np.isfinite(sigma)) or np.any(sigma <= 0.0):
        raise ValueError("sigma must contain finite strictly positive values.")
    P = _validate_transition_matrix(params.P)
    if P.shape[0] != sigma.shape[0]:
        raise ValueError("Dimensions of sigma and P must match.")
    return m, sigma, P


def _validate_returns(r: np.ndarray, min_len: int = 1) -> np.ndarray:
    """Validate a 1D finite float64 return array with length >= min_len."""
    r_arr = np.asarray(r, dtype=np.float64)
    if r_arr.ndim != 1 or r_arr.shape[0] < min_len:
        raise ValueError(f"r must be a 1D array with at least {min_len} element(s).")
    if not np.all(np.isfinite(r_arr)):
        raise ValueError("r must contain only finite values.")
    return r_arr


def _validate_positive_int(value: int, name: str, minimum: int = 1) -> int:
    """Validate an integer parameter >= minimum (rejecting booleans)."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer.")
    ival = int(value)
    if ival < minimum:
        raise ValueError(f"{name} must be >= {minimum}.")
    return ival


def stationary_distribution(P: np.ndarray) -> np.ndarray:
    """Compute stationary distribution pi solving [P.T - I; 1.T] pi = [0; 1].

    Uses ``np.linalg.lstsq``, clips entries to >= 0, and renormalises to sum 1.

    Returns:
        np.ndarray of shape ``(K,)``, float64, non-negative summing to 1.
    """
    P_arr = _validate_transition_matrix(P)
    K = P_arr.shape[0]
    A = np.vstack([P_arr.T - np.eye(K, dtype=np.float64), np.ones((1, K), dtype=np.float64)])
    b = np.zeros(K + 1, dtype=np.float64)
    b[K] = 1.0
    pi = np.linalg.lstsq(A, b, rcond=None)[0]
    pi = np.clip(pi, 0.0, None)
    total = float(pi.sum())
    if not math.isfinite(total) or total <= 0.0:
        raise ValueError("Failed to compute a valid stationary distribution.")
    pi = pi / total
    return pi.astype(np.float64, copy=False)


def _hamilton_filter_core(
    r_arr: np.ndarray,
    m: float,
    sigma: np.ndarray,
    P: np.ndarray,
    return_arrays: bool,
) -> tuple[np.ndarray | None, np.ndarray | None, float]:
    """Strictly causal log-space Hamilton filter core."""
    T = r_arr.shape[0]
    K = sigma.shape[0]

    log_const_arr = -0.5 * np.log(2.0 * np.pi * (sigma * sigma))
    inv_2var_arr = 0.5 / (sigma * sigma)
    log_P_arr = _safe_log(P)
    pi = stationary_distribution(P)
    log_pred_arr = _safe_log(pi)

    filtered = np.empty((T, K), dtype=np.float64) if return_arrays else None
    predicted = np.empty((T, K), dtype=np.float64) if return_arrays else None
    loglik = 0.0

    if K <= 8:
        exp = math.exp
        log = math.log
        isfinite = math.isfinite
        neg_inf = float("-inf")

        log_const = log_const_arr.tolist()
        inv_2var = inv_2var_arr.tolist()
        log_pred = log_pred_arr.tolist()
        log_P_cols = [log_P_arr[:, j].tolist() for j in range(K)]
        P_cols = [P[:, j].tolist() for j in range(K)]

        for t in range(T):
            u_t = float(r_arr[t]) - m
            u2 = u_t * u_t

            log_joint = [log_pred[j] + log_const[j] - u2 * inv_2var[j] for j in range(K)]
            m_j = max(log_joint)
            if isfinite(m_j):
                s_j = 0.0
                for j in range(K):
                    s_j += exp(log_joint[j] - m_j)
                inc_t = m_j + log(s_j)
            else:
                inc_t = m_j
            loglik += inc_t

            if isfinite(inc_t):
                log_filt = [log_joint[j] - inc_t for j in range(K)]
            else:
                log_filt = [neg_inf] * K

            if return_arrays:
                filt = [exp(lf) for lf in log_filt]
                filt_sum = sum(filt)
                if filt_sum > 0.0:
                    inv_fs = 1.0 / filt_sum
                    filt = [f * inv_fs for f in filt]
                filtered[t] = filt  # type: ignore[index]

                pred = [0.0] * K
                pred_sum = 0.0
                for j in range(K):
                    pcol = P_cols[j]
                    val = 0.0
                    for i in range(K):
                        val += pcol[i] * filt[i]
                    pred[j] = val
                    pred_sum += val
                if pred_sum > 0.0:
                    inv_ps = 1.0 / pred_sum
                    pred = [v * inv_ps for v in pred]
                predicted[t] = pred  # type: ignore[index]

            new_log_pred = [neg_inf] * K
            for j in range(K):
                col = log_P_cols[j]
                vals = [log_filt[i] + col[i] for i in range(K)]
                m_c = max(vals)
                if isfinite(m_c):
                    s_c = 0.0
                    for i in range(K):
                        s_c += exp(vals[i] - m_c)
                    new_log_pred[j] = m_c + log(s_c)

            m_p = max(new_log_pred)
            if isfinite(m_p):
                s_p = 0.0
                for j in range(K):
                    s_p += exp(new_log_pred[j] - m_p)
                norm_p = m_p + log(s_p)
                log_pred = [lp - norm_p for lp in new_log_pred]
            else:
                log_pred = new_log_pred
    else:
        log_pred_vec = log_pred_arr.copy()
        for t in range(T):
            u_t = float(r_arr[t]) - m
            log_joint_vec = log_pred_vec + log_const_arr - (u_t * u_t) * inv_2var_arr
            inc_t = float(logsumexp(log_joint_vec))
            loglik += inc_t

            if math.isfinite(inc_t):
                log_filt_vec = log_joint_vec - inc_t
            else:
                log_filt_vec = np.full(K, -np.inf, dtype=np.float64)

            if return_arrays:
                filt_vec = np.exp(log_filt_vec)
                filt_sum = float(filt_vec.sum())
                if filt_sum > 0.0:
                    filt_vec /= filt_sum
                filtered[t] = filt_vec  # type: ignore[index]

                pred_vec = P.T @ filt_vec
                pred_sum = float(pred_vec.sum())
                if pred_sum > 0.0:
                    pred_vec /= pred_sum
                predicted[t] = pred_vec  # type: ignore[index]

            log_pred_vec = logsumexp(log_filt_vec[:, None] + log_P_arr, axis=0)
            norm_p = float(logsumexp(log_pred_vec))
            if math.isfinite(norm_p):
                log_pred_vec = log_pred_vec - norm_p

    return filtered, predicted, float(loglik)


def hamilton_filter(
    r: np.ndarray,
    params: KNSParams,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Run strictly causal log-space Hamilton filter on return series ``r``.

    Uses an explicit forward Python loop over ``t = 0, ..., T-1`` initialised
    at ``stationary_distribution(params.P)`` so row ``t`` depends only on
    ``r[:t+1]``.

    Returns:
        Tuple ``(filtered, predicted, loglik)`` where ``filtered`` has shape
        ``(T, K)`` (``xi_{t|t}``), ``predicted`` has shape ``(T, K)``
        (``xi_{t+1|t} = P.T @ xi_{t|t}``), both float64 with rows summing to 1,
        and ``loglik`` is the float total log-likelihood.
    """
    r_arr = _validate_returns(r, min_len=1)
    m, sigma, P = _validate_params(params)
    filtered, predicted, loglik = _hamilton_filter_core(
        r_arr, m, sigma, P, return_arrays=True
    )
    assert filtered is not None and predicted is not None
    return filtered, predicted, loglik


def kim_smoother(
    filtered: np.ndarray,
    predicted: np.ndarray,
    P: np.ndarray,
) -> np.ndarray:
    """Run log-space Kim smoother backwards from ``filtered`` and ``predicted``.

    Row ``t`` of ``predicted`` must hold ``xi_{t+1|t} = P.T @ xi_{t|t}``.

    Returns:
        np.ndarray of shape ``(T, K)``, float64 smoothed probabilities
        ``xi_{t|T}``, each row summing to 1.
    """
    P_arr = _validate_transition_matrix(P)
    K = P_arr.shape[0]

    filt = np.asarray(filtered, dtype=np.float64)
    pred = np.asarray(predicted, dtype=np.float64)
    if filt.ndim != 2 or pred.ndim != 2:
        raise ValueError("filtered and predicted must be 2D arrays.")
    if filt.shape != pred.shape:
        raise ValueError("filtered and predicted must have identical shapes.")
    T = filt.shape[0]
    if T < 1 or filt.shape[1] != K:
        raise ValueError("filtered and predicted must have shape (T, K) with T >= 1.")
    if not np.all(np.isfinite(filt)) or not np.all(np.isfinite(pred)):
        raise ValueError("filtered and predicted must contain finite values.")
    if np.any(filt < 0.0) or np.any(pred < 0.0):
        raise ValueError("filtered and predicted probabilities must be non-negative.")

    log_P = _safe_log(P_arr)
    smoothed = np.empty((T, K), dtype=np.float64)

    s_last = filt[T - 1].copy()
    last_sum = float(s_last.sum())
    if last_sum <= 0.0:
        raise ValueError("Final filtered probability row has non-positive sum.")
    s_last /= last_sum
    smoothed[T - 1] = s_last
    log_smooth_next = _safe_log(s_last)

    for t in range(T - 2, -1, -1):
        pred_t = pred[t]
        log_pred_t = _safe_log(pred_t)

        valid = (smoothed[t + 1] > 0.0) & (pred_t > 0.0)
        log_ratio = np.full(K, -np.inf, dtype=np.float64)
        log_ratio[valid] = log_smooth_next[valid] - log_pred_t[valid]

        log_back = logsumexp(log_P + log_ratio[None, :], axis=1)
        log_s = _safe_log(filt[t]) + log_back
        norm = float(logsumexp(log_s))
        if not math.isfinite(norm):
            raise ValueError(f"Kim smoother underflowed at step t={t}.")
        log_s = log_s - norm
        s = np.exp(log_s)
        s /= float(s.sum())
        smoothed[t] = s
        log_smooth_next = log_s

    return smoothed


def brute_force_posterior(
    r: np.ndarray,
    params: KNSParams,
) -> tuple[float, np.ndarray]:
    """Exact log-likelihood and smoothed marginals by enumerating all K^T paths.

    Raises ``ValueError`` if ``K ** T > 1_000_000``.

    Returns:
        Tuple ``(loglik, marginals)`` where ``loglik`` is float and
        ``marginals`` has shape ``(T, K)``, float64, rows summing to 1.
    """
    r_arr = _validate_returns(r, min_len=1)
    m, sigma, P = _validate_params(params)
    T = r_arr.shape[0]
    K = sigma.shape[0]

    n_paths = 1
    if K > 1:
        for _ in range(T):
            n_paths *= K
            if n_paths > 1_000_000:
                raise ValueError(
                    f"K**T = {K}**{T} exceeds the maximum allowed 1,000,000 paths."
                )

    pi = stationary_distribution(P)
    log_pi = _safe_log(pi)
    log_P = _safe_log(P)

    u = r_arr - m
    var = sigma * sigma
    log_phi = -0.5 * np.log(2.0 * np.pi * var[None, :]) - (u[:, None] ** 2) / (
        2.0 * var[None, :]
    )

    weights = np.empty(n_paths, dtype=np.float64)
    paths = np.empty((n_paths, T), dtype=np.int64)

    for idx, path in enumerate(itertools.product(range(K), repeat=T)):
        paths[idx] = path
        s0 = path[0]
        w = float(log_pi[s0]) + float(log_phi[0, s0])
        for t in range(1, T):
            w += float(log_P[path[t - 1], path[t]]) + float(log_phi[t, path[t]])
        weights[idx] = w

    loglik = float(logsumexp(weights))
    marginals = np.zeros((T, K), dtype=np.float64)

    for t in range(T):
        col = paths[:, t]
        for j in range(K):
            mask = col == j
            if np.any(mask):
                w_tj = weights[mask]
                if np.any(np.isfinite(w_tj)):
                    marginals[t, j] = math.exp(float(logsumexp(w_tj)) - loglik)
        row_sum = float(marginals[t].sum())
        if row_sum > 0.0:
            marginals[t] /= row_sum

    return loglik, marginals


def _unpack_theta(theta: np.ndarray, K: int) -> tuple[np.ndarray, np.ndarray]:
    """Unpack unconstrained parameter vector theta into (sigma, P)."""
    sigma = np.exp(theta[:K])
    if K == 1:
        P = np.ones((1, 1), dtype=np.float64)
    else:
        logits = theta[K:].reshape((K, K - 1))
        full_logits = np.concatenate(
            [logits, np.zeros((K, 1), dtype=np.float64)], axis=1
        )
        shifted = full_logits - np.max(full_logits, axis=1, keepdims=True)
        exp_logits = np.exp(shifted)
        P = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    return sigma, P


def fit_kns(
    r_train: np.ndarray,
    K: int = 3,
    n_starts: int = 10,
    seed: int = 0,
) -> tuple[KNSParams, float, np.ndarray]:
    """Fit K-state KNS model by multi-start maximum likelihood (L-BFGS-B).

    Sets ``m = mean(r_train)``, parametrises ``log(sigma)`` and row-softmax
    logits (last column fixed at 0), runs ``n_starts`` sequential starts from
    ``np.random.default_rng(seed)``, sorts regimes by ascending ``sigma`` with
    joint permutation of ``P``, and picks the highest log-likelihood (first on
    ties).

    Returns:
        Tuple ``(params, best_loglik, start_logliks)`` with ``params`` sorted
        by ascending ``sigma``, ``best_loglik`` float, and ``start_logliks``
        shape ``(n_starts,)``, float64.
    """
    r_arr = _validate_returns(r_train, min_len=2)
    K = _validate_positive_int(K, "K", minimum=1)
    n_starts = _validate_positive_int(n_starts, "n_starts", minimum=1)

    m = float(np.mean(r_arr))
    std_u = max(float(np.std(r_arr - m)), 1e-6)

    bounds = [_LOG_SIGMA_BOUNDS] * K + [_LOGIT_BOUNDS] * (K * (K - 1))

    def neg_loglik(theta: np.ndarray) -> float:
        sigma, P = _unpack_theta(theta, K)
        try:
            _, _, ll = _hamilton_filter_core(r_arr, m, sigma, P, return_arrays=False)
        except ValueError:
            return 1e30
        if not math.isfinite(ll):
            return 1e30
        return -ll

    rng = np.random.default_rng(seed)
    start_logliks = np.empty(n_starts, dtype=np.float64)
    start_params: list[KNSParams] = []

    eye_prefix = np.eye(K, dtype=np.float64)[:, : K - 1]
    log_std_u = math.log(std_u)

    for i in range(n_starts):
        log_sigma0 = np.sort(log_std_u + rng.uniform(-1.0, 1.0, K))
        logits0 = 3.0 * eye_prefix + rng.normal(0.0, 0.5, (K, K - 1))
        log_sigma0 = np.clip(log_sigma0, _LOG_SIGMA_BOUNDS[0], _LOG_SIGMA_BOUNDS[1])
        logits0 = np.clip(logits0, _LOGIT_BOUNDS[0], _LOGIT_BOUNDS[1])
        theta0 = np.concatenate([log_sigma0, logits0.ravel()])

        res = minimize(
            neg_loglik,
            theta0,
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": 2000},
        )

        sigma, P = _unpack_theta(res.x, K)
        perm = np.argsort(sigma, kind="mergesort")
        sigma_sorted = sigma[perm].astype(np.float64, copy=True)
        P_sorted = P[np.ix_(perm, perm)].astype(np.float64, copy=True)
        params_i = KNSParams(m=m, sigma=sigma_sorted, P=P_sorted)

        _, _, ll_i = hamilton_filter(r_arr, params_i)
        start_logliks[i] = ll_i if math.isfinite(ll_i) else -np.inf
        start_params.append(params_i)

    best_idx = int(np.argmax(start_logliks))
    return start_params[best_idx], float(start_logliks[best_idx]), start_logliks


def simulate_kns(
    T: int,
    params: KNSParams,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate a T-step series from a K-state KNS model using default_rng(seed).

    Draws ``s[0] ~ stationary(P)``, ``s[t] ~ P[s[t-1]]`` sequentially, then
    ``z ~ N(0, I_T)`` and sets ``r = m + sigma[s] * z``.

    Returns:
        Tuple ``(r, s)`` where ``r`` has shape ``(T,)``, float64 (per cent),
        and ``s`` has shape ``(T,)``, int64 (0-based regime indices).
    """
    T = _validate_positive_int(T, "T", minimum=1)
    m, sigma, P = _validate_params(params)
    K = sigma.shape[0]

    pi = stationary_distribution(P)
    P_norm = P / P.sum(axis=1, keepdims=True)

    rng = np.random.default_rng(seed)
    s = np.empty(T, dtype=np.int64)
    s[0] = int(rng.choice(K, p=pi))
    for t in range(1, T):
        s[t] = int(rng.choice(K, p=P_norm[s[t - 1]]))

    z = rng.standard_normal(T)
    r = (m + sigma[s] * z).astype(np.float64, copy=False)
    return r, s


def kns_forward(
    params: KNSParams,
    r: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Run ``hamilton_filter`` over ``r`` with fixed ``params`` unchanged.

    Returns:
        Tuple ``(filtered, predicted, loglik)`` identical to ``hamilton_filter``.
    """
    return hamilton_filter(r, params)


def smoothed_labels(smoothed: np.ndarray) -> np.ndarray:
    """Compute hard regime labels ``k_t = argmax_j xi_{t|T,j}`` (first on ties).

    Returns:
        np.ndarray of shape ``(T,)``, int64 (0-based regime indices).
    """
    arr = np.asarray(smoothed, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] < 1:
        raise ValueError("smoothed must be a 2D array with at least one column.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("smoothed must contain only finite values.")
    if arr.shape[0] == 0:
        return np.empty(0, dtype=np.int64)
    return np.argmax(arr, axis=1).astype(np.int64, copy=False)


def apply_min_spell(
    labels: np.ndarray,
    smoothed: np.ndarray,
    min_spell: int = 0,
) -> np.ndarray:
    """Iteratively merge spells shorter than ``min_spell`` into best neighbour.

    Never mutates ``labels`` or ``smoothed``. Picks the shortest spell below
    ``min_spell`` (leftmost on ties) and relabels it to the adjacent spell with
    higher mean ``smoothed`` probability on those days (left on ties).

    Returns:
        np.ndarray of shape ``(T,)``, int64 relabelled 0-based regime sequence.
    """
    if isinstance(min_spell, bool) or not isinstance(min_spell, (int, np.integer)):
        raise ValueError("min_spell must be an integer.")
    min_spell_int = int(min_spell)

    lab_arr = np.asarray(labels)
    if lab_arr.ndim != 1:
        raise ValueError("labels must be a 1D array.")
    if lab_arr.size > 0 and (
        lab_arr.dtype == bool or not np.issubdtype(lab_arr.dtype, np.integer)
    ):
        raise ValueError("labels must contain integer regime indices.")

    smooth_arr = np.asarray(smoothed, dtype=np.float64)
    if smooth_arr.ndim != 2 or smooth_arr.shape[0] != lab_arr.shape[0] or smooth_arr.shape[1] < 1:
        raise ValueError("smoothed must have shape (len(labels), K) with K >= 1.")
    if not np.all(np.isfinite(smooth_arr)):
        raise ValueError("smoothed must contain only finite values.")

    out = np.array(lab_arr, dtype=np.int64, copy=True)
    K = smooth_arr.shape[1]
    if out.size > 0 and np.any((out < 0) | (out >= K)):
        raise ValueError(f"labels must be in [0, {K - 1}].")

    if min_spell_int <= 1 or out.size == 0:
        return out

    n = out.shape[0]
    while True:
        runs: list[tuple[int, int, int]] = []
        start = 0
        cur = int(out[0])
        for i in range(1, n):
            val = int(out[i])
            if val != cur:
                runs.append((start, i, cur))
                start = i
                cur = val
        runs.append((start, n, cur))

        if len(runs) <= 1:
            break

        best_idx = -1
        best_len = min_spell_int
        for idx, (s, e, _lab) in enumerate(runs):
            length = e - s
            if length < best_len:
                best_len = length
                best_idx = idx

        if best_idx == -1:
            break

        s, e, _lab = runs[best_idx]
        if best_idx == 0:
            new_lab = runs[1][2]
        elif best_idx == len(runs) - 1:
            new_lab = runs[best_idx - 1][2]
        else:
            left_lab = runs[best_idx - 1][2]
            right_lab = runs[best_idx + 1][2]
            left_score = float(np.mean(smooth_arr[s:e, left_lab]))
            right_score = float(np.mean(smooth_arr[s:e, right_lab]))
            new_lab = left_lab if left_score >= right_score else right_lab

        out[s:e] = new_lab

    return out


def counted_chain(labels: np.ndarray, K: int) -> np.ndarray:
    """Estimate a smoothed KxK Markov transition matrix from a label sequence.

    Computes ``C[i, j] = #{t : labels[t] == i and labels[t+1] == j} + 0.5`` and
    normalises each row to sum to 1.

    Returns:
        np.ndarray of shape ``(K, K)``, float64 transition matrix.
    """
    K = _validate_positive_int(K, "K", minimum=1)
    lab_arr = np.asarray(labels)
    if lab_arr.ndim != 1:
        raise ValueError("labels must be a 1D array.")

    if lab_arr.size == 0:
        lab = np.empty(0, dtype=np.int64)
    else:
        if lab_arr.dtype == bool or not np.issubdtype(lab_arr.dtype, np.integer):
            raise ValueError("labels must contain integer regime indices.")
        lab = lab_arr.astype(np.int64, copy=False)
        if np.any((lab < 0) | (lab >= K)):
            raise ValueError(f"labels must be in [0, {K - 1}].")

    C = np.full((K, K), 0.5, dtype=np.float64)
    if lab.shape[0] >= 2:
        np.add.at(C, (lab[:-1], lab[1:]), 1.0)
    return C / C.sum(axis=1, keepdims=True)

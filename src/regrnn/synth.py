"""Synthetic regime-switching time series S1, S2, S3 and analysis helpers.

NumPy-only implementation reproducing Section IV-A of Ilhan et al.
(Markovian RNN) in raw series units (no per-cent log-return transform).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

PSI_S2: np.ndarray = np.array(
    [[0.998, 0.002], [0.004, 0.996]], dtype=np.float64
)
PSI_S3: np.ndarray = np.array(
    [[0.99, 0.01], [0.01, 0.99]], dtype=np.float64
)
AR_S2_REGIME1: np.ndarray = np.array([0.95, 0.5, -0.5], dtype=np.float64)
AR_S2_REGIME2: np.ndarray = np.array([0.95, -0.5, 0.5], dtype=np.float64)
VAR_S1: float = 0.01
VAR_S2: float = 0.01
VAR_S3: float = 0.0025
PERIODS_S3: tuple[float, float] = (50.0, 200.0)
DEFAULT_A_S3: float = 0.25


@dataclass(frozen=True)
class SynthSet:
    """Container for a generated synthetic regime-switching series.

    Attributes:
        name: Setup identifier in ``{'S1', 'S2', 'S3'}``.
        params: Dictionary of generator parameters (including ``n`` and ``seed``).
        x: Raw series ``x_0..x_n`` of shape ``(n + 1,)``, ``float64``.
        s: True regime path ``s_0..s_n`` of shape ``(n + 1,)``, ``int64`` in ``{1, 2}``.
        eps: Innovation draws, ``float64``, shape ``(n,)`` for S1/S2 or ``(n + 1,)`` for S3.
        inputs: One-step inputs ``x[:n]`` of shape ``(n,)``, ``float64``.
        y: One-step targets ``x[1:n+1]`` (``y_t = x_{t+1}``) of shape ``(n,)``, ``float64``.
        theta: Phase ``theta_0..theta_n`` in radians reduced modulo ``2*pi`` to
            ``[0, 2*pi)``, shape ``(n + 1,)``, ``float64`` for S3, or ``None``
            for S1 and S2.
        split: Chronological 60/20/20 index slices ``{'train', 'val', 'test'}`` over ``0..n-1``.
    """

    name: str
    params: dict[str, Any]
    x: np.ndarray
    s: np.ndarray
    eps: np.ndarray
    inputs: np.ndarray
    y: np.ndarray
    theta: np.ndarray | None
    split: dict[str, slice]


def _validate_n(n: int, min_n: int, name: str = "n") -> int:
    """Validate that ``n`` is a non-bool integer with ``n >= min_n``."""
    if isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer)):
        raise ValueError(f"{name} must be an integer >= {min_n}, got {n!r}.")
    n_int = int(n)
    if n_int < min_n:
        raise ValueError(f"{name} must be >= {min_n}, got {n_int}.")
    return n_int


def _validate_psi(psi: np.ndarray) -> np.ndarray:
    """Validate and return a float64 copy of a 2x2 row-stochastic matrix."""
    arr = np.asarray(psi, dtype=np.float64)
    if arr.shape != (2, 2):
        raise ValueError(f"psi must have shape (2, 2), got {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("psi entries must be finite.")
    if np.any((arr < 0.0) | (arr > 1.0)):
        raise ValueError("psi entries must lie in [0, 1].")
    if not np.allclose(arr.sum(axis=1), 1.0, atol=1e-12, rtol=0.0):
        raise ValueError("psi rows must sum to 1 within 1e-12.")
    return arr.copy()


def _validate_regimes(s: np.ndarray, min_len: int = 2) -> np.ndarray:
    """Validate 1D integer regime path with values in {1, 2}."""
    arr = np.asarray(s)
    if arr.ndim != 1:
        raise ValueError(f"s must be 1D, got shape {arr.shape}.")
    if arr.size < min_len:
        raise ValueError(f"s must have length >= {min_len}, got {arr.size}.")
    if np.issubdtype(arr.dtype, np.bool_) or not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(f"s must have an integer dtype, got {arr.dtype}.")
    s_int = arr.astype(np.int64, copy=False)
    if not np.all((s_int == 1) | (s_int == 2)):
        raise ValueError("s must contain only regime labels in {1, 2}.")
    return s_int


def _sample_markov(u: np.ndarray, psi: np.ndarray) -> np.ndarray:
    """Simulate a 2-state Markov chain starting at s_0 = 1 from uniforms ``u``."""
    p12 = float(psi[0, 1])
    p21 = float(psi[1, 0])
    cur = 1
    path = [1]
    append = path.append
    for ut in u.tolist():
        if cur == 1:
            cur = 2 if ut < p12 else 1
        else:
            cur = 1 if ut < p21 else 2
        append(cur)
    return np.array(path, dtype=np.int64)


def chrono_split(n: int) -> dict[str, slice]:
    """Return chronological 60/20/20 slices over ``n`` samples ``t = 0..n-1``.

    Computes ``n_tr = (6 * n) // 10`` and ``n_va = (8 * n) // 10`` and returns
    ``{'train': slice(0, n_tr), 'val': slice(n_tr, n_va), 'test': slice(n_va, n)}``.
    Raises ``ValueError`` if ``n < 1``.
    """
    n_int = _validate_n(n, min_n=1)
    n_tr = (6 * n_int) // 10
    n_va = (8 * n_int) // 10
    return {
        "train": slice(0, n_tr),
        "val": slice(n_tr, n_va),
        "test": slice(n_va, n_int),
    }


def make_s1(n: int = 5000, seed: int = 0) -> SynthSet:
    """Generate S1: AR process with deterministic regime switching (paper eq. 16).

    Uses ``rng = np.random.default_rng(seed)`` once to draw ``eps`` of shape ``(n,)``
    with variance ``0.01``. Sets ``s_t = 1`` if ``t % 1000 < 500`` else ``2`` for
    ``t = 0..n``, ``x_0 = 0.0``, and iterates ``x_{t+1} = x_t + eps[t]`` if ``s_t == 1``
    else ``x_{t+1} = -0.9 * x_t + eps[t]`` (regime at ``t`` governs step ``t -> t+1``).

    Returns:
        Frozen ``SynthSet`` with ``theta=None``. Raises ``ValueError`` if ``n < 10``.
    """
    n_int = _validate_n(n, min_n=10)
    rng = np.random.default_rng(seed)
    eps = (rng.standard_normal(n_int) * np.sqrt(VAR_S1)).astype(np.float64)

    t = np.arange(n_int + 1, dtype=np.int64)
    s = np.where((t % 1000) < 500, 1, 2).astype(np.int64)

    x_list = [0.0]
    append = x_list.append
    xt = 0.0
    for st, et in zip(s[:-1].tolist(), eps.tolist()):
        if st == 1:
            xt = xt + et
        else:
            xt = -0.9 * xt + et
        append(xt)
    x = np.array(x_list, dtype=np.float64)

    return SynthSet(
        name="S1",
        params={"n": n_int, "seed": seed, "var": VAR_S1},
        x=x,
        s=s,
        eps=eps,
        inputs=x[:n_int],
        y=x[1 : n_int + 1],
        theta=None,
        split=chrono_split(n_int),
    )


def make_s2(
    n: int = 5000,
    seed: int = 0,
    psi: np.ndarray = PSI_S2,
) -> SynthSet:
    """Generate S2: AR(3) process with two-state Markovian switching.

    Uses ``rng = np.random.default_rng(seed)`` once with fixed draw order:
    (a) ``u = rng.random(n)`` for the Markov chain starting at ``s_0 = 1`` with
    transition matrix ``psi``, then (b) ``eps = rng.standard_normal(n) * sqrt(0.01)``.
    With internal padding ``x_{-2} = x_{-1} = x_0 = 0.0``, iterates
    ``x_{t+1} = a(s_t) . (x_t, x_{t-1}, x_{t-2}) + eps[t]`` using
    ``a(1) = (0.95, 0.5, -0.5)`` and ``a(2) = (0.95, -0.5, 0.5)`` (regime at ``t``
    governs step ``t -> t+1``).

    Returns:
        Frozen ``SynthSet`` with ``theta=None``. Raises ``ValueError`` if ``n < 10``
        or ``psi`` is not a valid 2x2 row-stochastic matrix.
    """
    n_int = _validate_n(n, min_n=10)
    psi_arr = _validate_psi(psi)

    rng = np.random.default_rng(seed)
    u = rng.random(n_int)
    eps = (rng.standard_normal(n_int) * np.sqrt(VAR_S2)).astype(np.float64)

    s = _sample_markov(u, psi_arr)

    a1_0, a1_1, a1_2 = (float(v) for v in AR_S2_REGIME1)
    a2_0, a2_1, a2_2 = (float(v) for v in AR_S2_REGIME2)

    x_list = [0.0]
    append = x_list.append
    xm2 = 0.0
    xm1 = 0.0
    x0 = 0.0
    for st, et in zip(s[:-1].tolist(), eps.tolist()):
        if st == 1:
            x_next = a1_0 * x0 + a1_1 * xm1 + a1_2 * xm2 + et
        else:
            x_next = a2_0 * x0 + a2_1 * xm1 + a2_2 * xm2 + et
        append(x_next)
        xm2 = xm1
        xm1 = x0
        x0 = x_next
    x = np.array(x_list, dtype=np.float64)

    return SynthSet(
        name="S2",
        params={"n": n_int, "seed": seed, "psi": psi_arr, "var": VAR_S2},
        x=x,
        s=s,
        eps=eps,
        inputs=x[:n_int],
        y=x[1 : n_int + 1],
        theta=None,
        split=chrono_split(n_int),
    )


def make_s3(
    n: int = 5000,
    seed: int = 0,
    A: float = DEFAULT_A_S3,
    psi: np.ndarray = PSI_S3,
) -> SynthSet:
    """Generate S3: noisy sinusoid with two-state Markovian switching.

    Uses ``rng = np.random.default_rng(seed)`` once with fixed draw order:
    (a) ``u = rng.random(n)`` for the Markov chain starting at ``s_0 = 1`` with
    transition matrix ``psi``, then (b) ``eps = rng.standard_normal(n + 1) * sqrt(0.0025)``.
    Sets ``theta_0 = 0.0`` and ``theta_{t+1} = (theta_t + 2*pi / period(s_{t+1})) mod 2*pi``
    in ``[0, 2*pi)`` with period ``50`` in regime 1 and ``200`` in regime 2 (regime at
    ``t+1`` governs the phase increment, keeping ``sin(theta_t)`` continuous across
    switches and modular increments ``(theta_{t+1} - theta_t) mod 2*pi`` exact to
    machine precision even at ``n = 1,000,000``), and ``x_t = A * sin(theta_t) + eps[t]``.

    Amplitude convention: the paper states magnitude ``0.5`` and then "scale the
    magnitude to half"; this implementation defaults to ``A = 0.25`` (the half-magnitude
    reading) while exposing ``A`` as a parameter so the ``0.5`` reading can be selected.

    Returns:
        Frozen ``SynthSet`` with ``theta`` of shape ``(n + 1,)`` in ``[0, 2*pi)`` rad.
        Raises ``ValueError`` if ``n < 10``, ``A <= 0``, or ``psi`` is not a valid
        2x2 row-stochastic matrix.
    """
    n_int = _validate_n(n, min_n=10)
    if isinstance(A, (bool, np.bool_)):
        raise ValueError(f"A must be a positive finite number, got {A!r}.")
    try:
        a_val = float(A)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"A must be a positive finite number, got {A!r}.") from exc
    if not np.isfinite(a_val) or a_val <= 0.0:
        raise ValueError(f"A must be a positive finite number, got {A!r}.")

    psi_arr = _validate_psi(psi)

    rng = np.random.default_rng(seed)
    u = rng.random(n_int)
    eps = (rng.standard_normal(n_int + 1) * np.sqrt(VAR_S3)).astype(np.float64)

    s = _sample_markov(u, psi_arr)

    k = np.empty(n_int + 1, dtype=np.int64)
    k[0] = 0
    np.cumsum(np.where(s[1:] == 1, 4, 1), out=k[1:])
    theta = (k % 200).astype(np.float64) * (2.0 * np.pi / 200.0)
    x = (a_val * np.sin(theta) + eps).astype(np.float64)

    return SynthSet(
        name="S3",
        params={
            "n": n_int,
            "seed": seed,
            "A": a_val,
            "psi": psi_arr,
            "var": VAR_S3,
            "periods": PERIODS_S3,
        },
        x=x,
        s=s,
        eps=eps,
        inputs=x[:n_int],
        y=x[1 : n_int + 1],
        theta=theta,
        split=chrono_split(n_int),
    )


def generate(
    name: str,
    n: int = 5000,
    seed: int = 0,
    **params: Any,
) -> SynthSet:
    """Dispatch synthetic dataset generation for ``name in {'S1', 'S2', 'S3'}``.

    Forwards ``n``, ``seed``, and any keyword ``params`` to ``make_s1``, ``make_s2``,
    or ``make_s3``. Raises ``ValueError`` on an unknown ``name`` or ``n < 10``.
    """
    n_int = _validate_n(n, min_n=10)
    dispatch = {
        "S1": make_s1,
        "S2": make_s2,
        "S3": make_s3,
    }
    if name not in dispatch:
        raise ValueError(
            f"Unknown synthetic setup {name!r}; expected one of 'S1', 'S2', 'S3'."
        )
    return dispatch[name](n=n_int, seed=seed, **params)


def transition_counts(
    s: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Estimate the 2x2 Markov transition matrix and binomial SEs from a regime path.

    Args:
        s: 1D integer array of shape ``(T,)`` with values in ``{1, 2}``, ``T >= 2``.

    Returns:
        Tuple ``(counts, psi_hat, se)``, each of shape ``(2, 2)``:
        ``counts`` (``int64``) transition counts ``N[i, j]``,
        ``psi_hat`` (``float64``) row-normalised frequencies ``N / rowsum``, and
        ``se`` (``float64``) binomial standard errors ``sqrt(psi_hat * (1 - psi_hat) / rowsum)``
        (``nan`` in rows with zero count).
    """
    s_arr = _validate_regimes(s, min_len=2)
    idx = 2 * (s_arr[:-1] - 1) + (s_arr[1:] - 1)
    counts = np.bincount(idx, minlength=4).reshape(2, 2).astype(np.int64)
    row = counts.sum(axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        psi_hat = np.where(row > 0, counts / row, np.nan).astype(np.float64)
        var_term = np.maximum(psi_hat * (1.0 - psi_hat), 0.0)
        se = np.where(row > 0, np.sqrt(var_term / row), np.nan).astype(np.float64)
    return counts, psi_hat, se


def regime_ols(
    x: np.ndarray,
    s: np.ndarray,
    lags: int = 3,
) -> dict[int, tuple[np.ndarray, np.ndarray, float]]:
    """Run no-intercept per-regime OLS of ``x_{t+1}`` on ``(x_t, ..., x_{t-lags+1})``.

    Over indices ``t = lags - 1 .. T - 2`` grouped by ``s[t] == j`` for ``j in {1, 2}``,
    fits OLS without intercept and computes unbiased residual variance
    ``rss / (m_j - lags)`` and classical OLS standard errors.

    Returns:
        Dictionary mapping ``j -> (coef, se, resid_var)`` where ``coef`` and ``se``
        are ``float64`` arrays of shape ``(lags,)`` and ``resid_var`` is ``float``.
    """
    p = _validate_n(lags, min_n=1, name="lags")
    x_arr = np.asarray(x, dtype=np.float64)
    if x_arr.ndim != 1 or not np.all(np.isfinite(x_arr)):
        raise ValueError("x must be a 1D array of finite numbers.")
    s_arr = _validate_regimes(s, min_len=p + 1)
    if x_arr.shape != s_arr.shape:
        raise ValueError(
            f"x and s must have the same shape, got {x_arr.shape} and {s_arr.shape}."
        )
    T = x_arr.size
    if T <= p:
        raise ValueError(f"Series length T={T} must exceed lags={p}.")

    X = np.empty((T - p, p), dtype=np.float64)
    for k in range(p):
        X[:, k] = x_arr[p - 1 - k : T - 1 - k]
    y = x_arr[p:T]
    reg = s_arr[p - 1 : T - 1]

    out: dict[int, tuple[np.ndarray, np.ndarray, float]] = {}
    for j in (1, 2):
        mask = reg == j
        m = int(np.sum(mask))
        if m <= p:
            raise ValueError(
                f"Insufficient observations for regime {j}: {m} <= lags ({p})."
            )
        Xj = X[mask]
        yj = y[mask]
        coef = np.linalg.lstsq(Xj, yj, rcond=None)[0].astype(np.float64)
        resid = yj - Xj @ coef
        resid_var = float((resid @ resid) / (m - p))
        xtx_inv = np.linalg.pinv(Xj.T @ Xj)
        se = np.sqrt(np.maximum(np.diag(resid_var * xtx_inv), 0.0)).astype(np.float64)
        out[j] = (coef, se, resid_var)
    return out


def inverted_noise_s1(x: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Invert the S1 recursion to recover innovation draws ``eps_t``.

    Returns a ``float64`` array of shape ``(T - 1,)`` equal to ``x[t+1] - x[t]``
    where ``s[t] == 1`` and ``x[t+1] + 0.9 * x[t]`` where ``s[t] == 2``.
    """
    x_arr = np.asarray(x, dtype=np.float64)
    if x_arr.ndim != 1 or not np.all(np.isfinite(x_arr)):
        raise ValueError("x must be a 1D array of finite numbers.")
    s_arr = _validate_regimes(s, min_len=2)
    if x_arr.shape != s_arr.shape:
        raise ValueError(
            f"x and s must have the same shape, got {x_arr.shape} and {s_arr.shape}."
        )
    return np.where(
        s_arr[:-1] == 1,
        x_arr[1:] - x_arr[:-1],
        x_arr[1:] + 0.9 * x_arr[:-1],
    ).astype(np.float64)


def spell_periodogram(
    signal: np.ndarray,
    s: np.ndarray,
    regime: int,
    min_len: int = 400,
    f_grid: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute the pooled direct-DFT periodogram over long spells of one regime.

    Finds all maximal contiguous spells with ``s == regime`` and length ``>= min_len``,
    demeans each spell, computes ``|sum_{m=0}^{L-1} seg[m] * exp(-2*pi*i*f*m)|^2``
    for each ``f`` in ``f_grid``, and sums power across qualifying spells.
    Default ``f_grid`` is ``np.linspace(1/500, 1/20, 4801, dtype=np.float64)``
    (step ``1e-5`` cycles/step, finer than 1% of ``1/200``).

    Returns:
        Tuple ``(f_grid, power, peak_period)`` with ``f_grid`` and ``power`` as
        ``float64`` arrays of shape ``(F,)`` and ``peak_period = 1.0 / f_grid[argmax(power)]``
        in steps. Raises ``ValueError`` if no spell meets ``min_len`` or inputs are invalid.
    """
    sig_arr = np.asarray(signal, dtype=np.float64)
    if sig_arr.ndim != 1 or not np.all(np.isfinite(sig_arr)):
        raise ValueError("signal must be a 1D array of finite numbers.")
    s_arr = _validate_regimes(s, min_len=2)
    if sig_arr.shape != s_arr.shape:
        raise ValueError(
            f"signal and s must have the same shape, got {sig_arr.shape} and {s_arr.shape}."
        )
    if isinstance(regime, (bool, np.bool_)) or not isinstance(
        regime, (int, np.integer)
    ):
        raise ValueError(f"regime must be 1 or 2, got {regime!r}.")
    reg_int = int(regime)
    if reg_int not in (1, 2):
        raise ValueError(f"regime must be 1 or 2, got {reg_int}.")
    min_l = _validate_n(min_len, min_n=2, name="min_len")

    if f_grid is None:
        grid = np.linspace(1.0 / 500.0, 1.0 / 20.0, 4801, dtype=np.float64)
    else:
        grid = np.asarray(f_grid, dtype=np.float64)
        if grid.ndim != 1 or grid.size < 1:
            raise ValueError("f_grid must be a non-empty 1D array.")
        if not np.all(np.isfinite(grid)) or np.any(grid <= 0.0):
            raise ValueError("f_grid must contain finite positive frequencies.")
        grid = grid.copy()

    in_reg = (s_arr == reg_int).astype(np.int8)
    padded = np.empty(in_reg.size + 2, dtype=np.int8)
    padded[0] = 0
    padded[1:-1] = in_reg
    padded[-1] = 0
    diffs = np.diff(padded)
    starts = np.flatnonzero(diffs == 1)
    ends = np.flatnonzero(diffs == -1)
    lengths = ends - starts

    keep = lengths >= min_l
    starts = starts[keep]
    ends = ends[keep]
    lengths = lengths[keep]
    if starts.size == 0:
        raise ValueError(
            f"No spells of regime {reg_int} with length >= {min_l} found."
        )

    num_spells = int(starts.size)
    max_len = int(np.max(lengths))
    Z = np.zeros((max_len, num_spells), dtype=np.float64)
    for idx, (a, b) in enumerate(zip(starts.tolist(), ends.tolist())):
        seg = sig_arr[a:b]
        Z[: b - a, idx] = seg - np.mean(seg)

    num_f = grid.size
    re = np.zeros((num_f, num_spells), dtype=np.float64)
    im = np.zeros((num_f, num_spells), dtype=np.float64)
    two_pi_f = (2.0 * np.pi) * grid[:, None]

    block_size = 512
    for m0 in range(0, max_len, block_size):
        m1 = min(m0 + block_size, max_len)
        m_blk = np.arange(m0, m1, dtype=np.float64)[None, :]
        ang = two_pi_f * m_blk
        z_blk = Z[m0:m1]
        re += np.cos(ang) @ z_blk
        im -= np.sin(ang) @ z_blk

    power = np.sum(re * re + im * im, axis=1, dtype=np.float64)
    peak_period = float(1.0 / grid[int(np.argmax(power))])
    return grid, power, peak_period

"""Synthetic forecasting and link checks on S1-S3 with true regime labels (M5)."""

from __future__ import annotations

import csv
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch

from regrnn.kns import counted_chain
from regrnn.model import RegimeRNN, build_inputs, loss_regime, loss_return
from regrnn.synth import chrono_split, generate
from regrnn.train import SeqData, StageResult
from regrnn.two_stage import _init_weights, run_grid, set_determinism

NOISE_STD: dict[str, float] = {"S1": 0.1, "S2": 0.1, "S3": 0.05}
LAPLACE_ALPHA: float = 0.5
LINK_CHECK_TOL: float = 1e-12
RATIO_LIMITS: dict[str, float] = {"S1": 0.95, "S2": 1.00, "S3": 1.00}
L1_DIFF_LIMIT: float = 0.01
S1_TIME_LIMIT_S: float = 120.0
KNS_REJECT_MSG: str = (
    "synthetic checks require --labels true; "
    "KNS on S1\u2013S3 is reported by the study script"
)


def _validate_labels(labels: str) -> None:
    """Validate that label mode is ``'true'``, rejecting ``'kns'`` explicitly."""
    if labels == "kns":
        raise ValueError(KNS_REJECT_MSG)
    if labels != "true":
        raise ValueError(f"Unsupported labels mode {labels!r}; expected 'true'.")


def _validate_int_arg(value: int, name: str, minimum: int) -> int:
    """Validate a non-bool integer argument >= ``minimum``."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}.")
    ival = int(value)
    if ival < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {ival}.")
    return ival


def _configure_determinism(seed: int) -> tuple[np.random.Generator, torch.Generator]:
    """Configure float64, deterministic algorithms, single thread, and seed RNGs."""
    seed_int = _validate_int_arg(seed, "seed", minimum=0)
    np.random.seed(seed_int)
    return set_determinism(seed_int)


def _full_sequence_forward(
    model: RegimeRNN,
    x: np.ndarray,
    xi_filt: np.ndarray,
    xi_pred: np.ndarray,
) -> dict[str, torch.Tensor]:
    """Run one no-grad float64 forward pass over the full sequence from h_0 = 0."""
    x_t = torch.as_tensor(np.asarray(x, dtype=np.float64), dtype=torch.float64)
    xi_f_t = torch.as_tensor(np.asarray(xi_filt, dtype=np.float64), dtype=torch.float64)
    xi_p_t = torch.as_tensor(np.asarray(xi_pred, dtype=np.float64), dtype=torch.float64)
    h0 = torch.zeros((model.n_h,), dtype=torch.float64)
    with torch.no_grad():
        return model(x_t, xi_f_t, xi_p_t, h0=h0)


def _make_seqdata(
    x: np.ndarray,
    xi_filt: np.ndarray,
    xi_pred: np.ndarray,
    k_next: np.ndarray,
    y: np.ndarray,
    indices: np.ndarray,
) -> SeqData:
    """Build a float64/int64 :class:`SeqData` slice for the given index array."""
    return SeqData(
        x=torch.as_tensor(x[indices], dtype=torch.float64),
        xi_filt=torch.as_tensor(xi_filt[indices], dtype=torch.float64),
        xi_pred=torch.as_tensor(xi_pred[indices], dtype=torch.float64),
        k_next=torch.as_tensor(k_next[indices], dtype=torch.int64),
        y_next=torch.as_tensor(y[indices], dtype=torch.float64),
    )


def _read_grid_rows(csv_path: Path) -> list[dict[str, Any]]:
    """Read an M9 grid CSV into rows with parsed float ``val_L2`` and ``val_L1``."""
    rows: list[dict[str, Any]] = []
    with csv_path.open("r", newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for raw in reader:
            val_l2 = float(raw["best_val_stage2"]) if raw.get("best_val_stage2", "") != "" else math.inf
            raw_s1 = raw.get("best_val_stage1", "")
            val_l1 = float(raw_s1) if raw_s1 != "" else None
            rows.append(
                {
                    "model": raw["model"],
                    "n_h": int(raw["n_h"]),
                    "tau": int(raw["tau"]),
                    "eta": float(raw["eta"]),
                    "val_L1": val_l1,
                    "val_L2": val_l2,
                    "epochs_stage1": int(raw["epochs_stage1"]) if raw.get("epochs_stage1", "") != "" else None,
                    "epochs_stage2": int(raw["epochs_stage2"]) if raw.get("epochs_stage2", "") != "" else None,
                    "status": raw["status"],
                }
            )
    return rows


def prepare_synthetic(
    name: str,
    n: int = 5000,
    seed: int = 0,
    labels: str = "true",
) -> dict[str, Any]:
    """Generate and align one synthetic dataset (S1, S2, or S3) for M5 checks.

    Validates ``labels == 'true'`` (raising ``ValueError(KNS_REJECT_MSG)`` when
    ``labels == 'kns'``), ``name in {'S1', 'S2', 'S3'}``, and ``n >= 10``.
    Reuses ``regrnn.synth`` with explicit ``seed`` (local RNG, no global state
    leakage) to generate ``x_0..x_{n-1}`` and true states ``s_0..s_{n-1}``
    (converted to 0-based ``{0, 1}``), forms ``N = n - 1`` pairs ``t = 0..n-2``,
    splits chronologically 60/20/20 via M2's split rule, standardises
    ``(x_t, x_t^2)`` using train-pair mean/std only (ddof=0), leaves
    ``one-hot(s_t)`` unscaled, and estimates ``P`` on training pairs via M1's
    counted chain with ``+0.5`` smoothing.

    Returns
    -------
    dict[str, Any]
        Dictionary with float64/int64 arrays:
        - ``X_aware``: ``np.ndarray`` shape ``[n-1, 4]``, ``[z(x_t), z(x_t^2), one-hot(s_t)]``
        - ``X_vanilla``: ``np.ndarray`` shape ``[n-1, 2]``, ``[z(x_t), z(x_t^2)]``
        - ``belief``: ``np.ndarray`` shape ``[n-1, 2]``, ``one-hot(s_t)``
        - ``log_prior``: ``np.ndarray`` shape ``[n-1, 2]``, exact ``log P[s_t, :]``
        - ``y``: ``np.ndarray`` shape ``[n-1]``, raw target ``x_{t+1}``
        - ``s_now``: ``np.ndarray`` shape ``[n-1]`` int, 0-based ``s_t``
        - ``k_next``: ``np.ndarray`` shape ``[n-1]`` int, 0-based ``s_{t+1}``
        - ``P``: ``np.ndarray`` shape ``[2, 2]``, row-stochastic counted chain
        - ``idx``: ``dict[str, np.ndarray]`` with int index arrays ``'train'``, ``'val'``, ``'test'``
        - ``noise_std``: ``float`` true innovation std ``sigma_eps``
    """
    _validate_labels(labels)
    if name not in NOISE_STD:
        raise ValueError(
            f"Unknown synthetic dataset {name!r}; expected one of 'S1', 'S2', 'S3'."
        )
    n_int = _validate_int_arg(n, "n", minimum=10)
    seed_int = _validate_int_arg(seed, "seed", minimum=0)

    ds = generate(name, n=n_int, seed=seed_int)
    x = np.asarray(ds.x[:n_int], dtype=np.float64)
    s_raw = np.asarray(ds.s[:n_int], dtype=np.int64)
    if np.all((s_raw == 1) | (s_raw == 2)):
        s = s_raw - 1
    else:
        s = s_raw.copy()
    if not np.all((s == 0) | (s == 1)):
        raise ValueError("True regime labels must be in {0, 1}.")

    n_pairs = n_int - 1
    x_now = x[:-1].copy()
    y = x[1:].copy()
    s_now = s[:-1].copy()
    k_next = s[1:].copy()

    slices = chrono_split(n_pairs)
    idx: dict[str, np.ndarray] = {
        split_name: np.arange(sl.start, sl.stop, dtype=np.int64)
        for split_name, sl in slices.items()
    }

    train_mask = np.zeros(n_pairs, dtype=np.bool_)
    train_mask[idx["train"]] = True

    belief = np.eye(2, dtype=np.float64)[s_now]
    X_aware, _ = build_inputs(x_now, belief, train_mask)
    X_vanilla = X_aware[:, :2].copy()

    # Training transitions (s_t, s_{t+1}) for t in idx['train'] correspond to the
    # contiguous state subsequence s[:len(idx['train']) + 1].
    tr_idx = idx["train"]
    s_train_path = np.concatenate([s_now[tr_idx], k_next[tr_idx[-1:]]])
    P = counted_chain(s_train_path, K=2)
    log_prior = np.log(P)[s_now].astype(np.float64, copy=False)

    return {
        "X_aware": X_aware,
        "X_vanilla": X_vanilla,
        "belief": belief,
        "log_prior": log_prior,
        "y": y,
        "s_now": s_now,
        "k_next": k_next,
        "P": P,
        "idx": idx,
        "noise_std": float(NOISE_STD[name]),
    }


def chain_log_loss(
    P: np.ndarray,
    s_now: np.ndarray,
    s_next: np.ndarray,
) -> float:
    """Compute mean transition negative log-likelihood in nats for a 2-state chain.

    Parameters
    ----------
    P : np.ndarray
        Transition matrix of shape ``[2, 2]`` with strictly positive entries
        and rows summing to 1.
    s_now : np.ndarray
        1-D integer array of shape ``[T]`` with values in ``{0, 1}``.
    s_next : np.ndarray
        1-D integer array of shape ``[T]`` with values in ``{0, 1}``.

    Returns
    -------
    float
        ``-mean(log(P[s_now, s_next]))`` computed in float64 (nats).
    """
    P_arr = np.asarray(P, dtype=np.float64)
    if P_arr.shape != (2, 2):
        raise ValueError(f"P must have shape (2, 2), got {P_arr.shape}.")
    if not np.all(np.isfinite(P_arr)) or np.any(P_arr <= 0.0):
        raise ValueError("P entries must be finite and strictly positive.")
    if not np.allclose(P_arr.sum(axis=1), 1.0, atol=1e-9, rtol=0.0):
        raise ValueError("Rows of P must sum to 1 within 1e-9.")

    s_now_raw = np.asarray(s_now)
    s_next_raw = np.asarray(s_next)
    for arr_name, arr in (("s_now", s_now_raw), ("s_next", s_next_raw)):
        if arr.ndim != 1 or arr.size < 1:
            raise ValueError(f"{arr_name} must be a non-empty 1-D array, got shape {arr.shape}.")
        if np.issubdtype(arr.dtype, np.bool_) or not np.issubdtype(arr.dtype, np.integer):
            raise ValueError(f"{arr_name} must have an integer dtype, got {arr.dtype}.")

    if s_now_raw.shape != s_next_raw.shape:
        raise ValueError(
            f"s_now and s_next must have the same shape, got {s_now_raw.shape} and {s_next_raw.shape}."
        )

    s_now_arr = s_now_raw.astype(np.int64, copy=False)
    s_next_arr = s_next_raw.astype(np.int64, copy=False)
    if not np.all((s_now_arr == 0) | (s_now_arr == 1)):
        raise ValueError("s_now entries must be in {0, 1}.")
    if not np.all((s_next_arr == 0) | (s_next_arr == 1)):
        raise ValueError("s_next entries must be in {0, 1}.")

    return float(-np.mean(np.log(P_arr[s_now_arr, s_next_arr]), dtype=np.float64))


def select_best(rows: list[dict[str, Any]], key: str = "val_L2") -> dict[str, Any]:
    """Select the grid row with the minimum finite value for ``key``.

    Parameters
    ----------
    rows : list[dict[str, Any]]
        Grid search result rows; may contain rows with ``NaN``/``inf`` losses.
    key : str, default ``'val_L2'``
        Metric key to minimise over finite entries only.

    Returns
    -------
    dict[str, Any]
        First row achieving the minimum finite ``float(row[key])``.

    Raises
    ------
    ValueError
        If ``rows`` is empty or no row has a finite value for ``key``.
    """
    best_row: dict[str, Any] | None = None
    best_val = math.inf

    for row in rows:
        if key not in row:
            continue
        raw_val = row[key]
        if raw_val is None or isinstance(raw_val, (bool, np.bool_)):
            continue
        try:
            val = float(raw_val)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(val):
            continue
        if best_row is None or val < best_val:
            best_val = val
            best_row = row

    if best_row is None:
        raise ValueError(f"No row with a finite value for key {key!r}.")
    return best_row


def run_link_check(
    data: dict[str, Any],
    n_h: int = 8,
    tau: int = 8,
    eta: float = 1e-3,
    seed: int = 0,
) -> dict[str, float]:
    """Verify untrained regime head matches the counted chain log loss on test pairs.

    Deterministically reseeds torch via M9's ``(seed, n_h, tau, eta)`` config
    seeding rule (independent of any prior RNG draws), builds the regime-aware
    network (``K=2``, ``d_x=4``, ``n_h``) with seeded Xavier init and
    ``W_r = 0, b_r = 0``, runs one float64 no-grad forward pass over ``0..n-2``
    from ``h_0 = 0``, and compares test ``L_1`` against ``chain_log_loss`` on
    ``idx['test']``.

    Returns
    -------
    dict[str, float]
        Keys ``'L1_net'``, ``'L1_chain'``, ``'abs_diff'`` (all float64).
    """
    _ = (tau, eta)
    n_h_int = _validate_int_arg(n_h, "n_h", minimum=1)
    _, torch_gen = _configure_determinism(seed)

    X_aware = np.asarray(data["X_aware"], dtype=np.float64)
    belief = np.asarray(data["belief"], dtype=np.float64)
    P = np.asarray(data["P"], dtype=np.float64)
    k_next = np.asarray(data["k_next"], dtype=np.int64)
    s_now = (
        np.asarray(data["s_now"], dtype=np.int64)
        if "s_now" in data
        else np.argmax(belief, axis=1).astype(np.int64)
    )
    te = np.asarray(data["idx"]["test"], dtype=np.int64)

    xi_pred = P[s_now].astype(np.float64, copy=False)

    model = RegimeRNN(
        d_in=int(X_aware.shape[1]),
        n_h=n_h_int,
        K=2,
        regime_head=True,
        seed=int(seed),
    )
    _init_weights(model, torch_gen)

    out = _full_sequence_forward(model, X_aware, belief, xi_pred)
    k_next_te = torch.as_tensor(k_next[te], dtype=torch.int64)
    l1_net = float(loss_regime({"logits": out["logits"][te]}, k_next_te).item())
    l1_chain = chain_log_loss(P, s_now[te], k_next[te])

    return {
        "L1_net": l1_net,
        "L1_chain": l1_chain,
        "abs_diff": float(abs(l1_net - l1_chain)),
    }


def run_synthetic_check(
    name: str,
    n: int,
    seed: int,
    draft: bool,
    out_dir: str,
    labels: str = "true",
) -> dict[str, Any]:
    """Run link check, aware and vanilla grids, and test evaluation on one set.

    Validates ``labels == 'true'`` (raising ``ValueError(KNS_REJECT_MSG)`` on
    ``'kns'``), configures float64 / ``torch.use_deterministic_algorithms(True)``
    / ``torch.set_num_threads(1)``, and reseeds deterministically from ``seed``
    at entry. Inside both the aware (two-stage, ``K=2``) and vanilla
    (single-stage ``L_2``, ``K=1``, no head) grids, every ``(n_h, tau, eta)``
    config deterministically reseeds torch (and any numpy RNG) from ``seed``
    via M9's ``(seed, n_h, tau, eta)`` rule immediately before model
    instantiation and training. Consequently, results for a given set are
    bit-identical whether run standalone (e.g. ``--sets S2``) or together with
    other sets (``--sets S1 S2 S3``), and vanilla initialisations do not depend
    on draws consumed by the aware grid or prior configs.

    Times the aware and vanilla grids together with ``time.perf_counter()``,
    writes ``{out_dir}/grid_{name}_aware.csv`` and
    ``{out_dir}/grid_{name}_vanilla.csv`` (retaining flagged non-finite rows),
    evaluates selected models with one full-sequence no-grad forward pass from
    ``h_0 = 0``, and computes all acceptance booleans.

    Returns
    -------
    dict[str, Any]
        JSON-serialisable summary entry containing ``labels``,
        ``selected_aware``, ``selected_vanilla``, ``rmse_net``,
        ``rmse_vanilla``, ``ratio``, ``L1_net``, ``L1_chain``, ``L1_diff``,
        ``link_check_abs_diff``, ``noise_std``, ``rmse_over_noise``,
        ``rmse_vanilla_over_noise``, ``wall_time_s``, ``wall_time_aware_s``,
        ``wall_time_vanilla_s``, ``best_epoch``, ``best_val``,
        ``non_finite_counts``, and ``checks``.
    """
    _validate_labels(labels)
    seed_int = _validate_int_arg(seed, "seed", minimum=0)
    _configure_determinism(seed_int)

    data = prepare_synthetic(name=name, n=n, seed=seed_int, labels=labels)
    link_res = run_link_check(data, n_h=8, tau=8, eta=1e-3, seed=seed_int)

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    aware_csv = out_path / f"grid_{name}_aware.csv"
    vanilla_csv = out_path / f"grid_{name}_vanilla.csv"

    X_aware = data["X_aware"]
    X_vanilla = data["X_vanilla"]
    belief = data["belief"]
    P = data["P"]
    s_now = data["s_now"]
    k_next = data["k_next"]
    y = data["y"]
    idx = data["idx"]
    tr = idx["train"]
    va = idx["val"]
    te = idx["test"]

    n_pairs = int(X_aware.shape[0])
    xi_pred = P[s_now].astype(np.float64, copy=False)
    ones_belief = np.ones((n_pairs, 1), dtype=np.float64)
    zeros_k = np.zeros((n_pairs,), dtype=np.int64)

    train_aware = _make_seqdata(X_aware, belief, xi_pred, k_next, y, tr)
    val_aware = _make_seqdata(X_aware, belief, xi_pred, k_next, y, va)

    train_vanilla = _make_seqdata(X_vanilla, ones_belief, ones_belief, zeros_k, y, tr)
    val_vanilla = _make_seqdata(X_vanilla, ones_belief, ones_belief, zeros_k, y, va)

    t0 = time.perf_counter()

    best_cfg_aware, best_res_aware = run_grid(
        kind="regime",
        train=train_aware,
        val=val_aware,
        K=2,
        seed=seed_int,
        draft=bool(draft),
        out_csv=str(aware_csv),
    )
    t1 = time.perf_counter()

    best_cfg_vanilla, best_res_vanilla = run_grid(
        kind="vanilla",
        train=train_vanilla,
        val=val_vanilla,
        K=1,
        seed=seed_int,
        draft=bool(draft),
        out_csv=str(vanilla_csv),
    )
    t2 = time.perf_counter()

    aware_rows = _read_grid_rows(aware_csv)
    vanilla_rows = _read_grid_rows(vanilla_csv)

    non_finite_aware = sum(
        1 for row in aware_rows if row["status"] != "ok" or not math.isfinite(row["val_L2"])
    )
    non_finite_vanilla = sum(
        1 for row in vanilla_rows if row["status"] != "ok" or not math.isfinite(row["val_L2"])
    )

    # Validate at least one finite config per grid via select_best.
    best_aware_row = select_best(aware_rows, key="val_L2")
    best_vanilla_row = select_best(vanilla_rows, key="val_L2")

    assert (best_aware_row["n_h"], best_aware_row["tau"], best_aware_row["eta"]) == best_cfg_aware
    assert (
        best_vanilla_row["n_h"],
        best_vanilla_row["tau"],
        best_vanilla_row["eta"],
    ) == best_cfg_vanilla

    assert isinstance(best_res_aware, tuple)
    stage1_res, stage2_res, _info = best_res_aware
    assert isinstance(best_res_vanilla, StageResult)
    van_res = best_res_vanilla

    # Full-sequence no-grad test evaluation from h_0 = 0 (warmed on train + val).
    aware_model = RegimeRNN(
        d_in=int(X_aware.shape[1]),
        n_h=int(best_cfg_aware[0]),
        K=2,
        regime_head=True,
        seed=seed_int,
    )
    k_next_te = torch.as_tensor(k_next[te], dtype=torch.int64)
    y_te = torch.as_tensor(y[te], dtype=torch.float64)

    aware_model.load_state_dict(stage1_res.state)
    out_s1 = _full_sequence_forward(aware_model, X_aware, belief, xi_pred)
    l1_net = float(loss_regime({"logits": out_s1["logits"][te]}, k_next_te).item())

    aware_model.load_state_dict(stage2_res.state)
    out_s2 = _full_sequence_forward(aware_model, X_aware, belief, xi_pred)
    l2_net = float(loss_return({"yhat": out_s2["yhat"][te]}, y_te).item())
    rmse_net = float(math.sqrt(l2_net))

    vanilla_model = RegimeRNN(
        d_in=int(X_vanilla.shape[1]),
        n_h=int(best_cfg_vanilla[0]),
        K=1,
        regime_head=False,
        seed=seed_int,
    )
    vanilla_model.load_state_dict(van_res.state)
    out_van = _full_sequence_forward(vanilla_model, X_vanilla, ones_belief, ones_belief)
    l2_van = float(loss_return({"yhat": out_van["yhat"][te]}, y_te).item())
    rmse_vanilla = float(math.sqrt(l2_van))

    ratio = float(rmse_net / rmse_vanilla)
    l1_chain = chain_log_loss(P, s_now[te], k_next[te])
    l1_diff = float(l1_net - l1_chain)
    noise_std = float(data["noise_std"])
    rmse_over_noise = float(rmse_net / noise_std)
    rmse_vanilla_over_noise = float(rmse_vanilla / noise_std)

    wall_time_aware_s = float(t1 - t0)
    wall_time_vanilla_s = float(t2 - t1)
    wall_time_s = float(t2 - t0)

    checks: dict[str, bool | None] = {
        "ratio_ok": bool(ratio <= RATIO_LIMITS[name]),
        "L1_ok": bool(l1_diff <= L1_DIFF_LIMIT) if name in ("S2", "S3") else None,
        "link_ok": bool(link_res["abs_diff"] <= LINK_CHECK_TOL),
        "time_ok": bool(wall_time_s <= S1_TIME_LIMIT_S) if name == "S1" else None,
    }

    best_val_s1 = (
        float(stage1_res.best_val) if math.isfinite(stage1_res.best_val) else None
    )

    return {
        "labels": labels,
        "selected_aware": {
            "n_h": int(best_cfg_aware[0]),
            "tau": int(best_cfg_aware[1]),
            "eta": float(best_cfg_aware[2]),
        },
        "selected_vanilla": {
            "n_h": int(best_cfg_vanilla[0]),
            "tau": int(best_cfg_vanilla[1]),
            "eta": float(best_cfg_vanilla[2]),
        },
        "rmse_net": rmse_net,
        "rmse_vanilla": rmse_vanilla,
        "ratio": ratio,
        "L1_net": l1_net,
        "L1_chain": l1_chain,
        "L1_diff": l1_diff,
        "link_check_abs_diff": float(link_res["abs_diff"]),
        "noise_std": noise_std,
        "rmse_over_noise": rmse_over_noise,
        "rmse_vanilla_over_noise": rmse_vanilla_over_noise,
        "wall_time_s": wall_time_s,
        "wall_time_aware_s": wall_time_aware_s,
        "wall_time_vanilla_s": wall_time_vanilla_s,
        "best_epoch": {
            "aware_stage1": int(stage1_res.best_epoch),
            "aware_stage2": int(stage2_res.best_epoch),
            "vanilla": int(van_res.best_epoch),
        },
        "best_val": {
            "aware_stage1": best_val_s1,
            "aware_stage2": float(stage2_res.best_val),
            "vanilla": float(van_res.best_val),
        },
        "non_finite_counts": {
            "aware": int(non_finite_aware),
            "vanilla": int(non_finite_vanilla),
        },
        "checks": checks,
    }

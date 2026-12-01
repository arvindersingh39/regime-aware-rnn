"""Two-stage regime-aware training, vanilla RNN training, determinism, and grid search."""

from __future__ import annotations

import csv
import logging
import math
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.nn as nn

from regrnn.model import RegimeRNN

if TYPE_CHECKING:
    from regrnn.train import SeqData, StageResult

logger = logging.getLogger(__name__)

_FULL_NH = (4, 8, 16, 32, 64)
_FULL_TAU = (4, 8, 16, 32, 64)
_FULL_ETA = (1e-4, 3e-4, 1e-3, 3e-3)

_DRAFT_NH = (8, 16)
_DRAFT_TAU = (8, 16)
_DRAFT_ETA = (1e-3,)

_GRID_COLUMNS = [
    "model",
    "n_h",
    "tau",
    "eta",
    "best_val_stage1",
    "best_val_stage2",
    "epochs_stage1",
    "epochs_stage2",
    "status",
]


def set_determinism(seed: int) -> tuple[np.random.Generator, torch.Generator]:
    """Configure deterministic float64 single-threaded execution and return seeded RNGs.

    Calls ``torch.use_deterministic_algorithms(True)``,
    ``torch.set_default_dtype(torch.float64)``, ``torch.set_num_threads(1)``, and
    ``torch.manual_seed(seed)``. All Xavier weight initialisations must draw from the
    returned ``torch.Generator``.

    Parameters
    ----------
    seed : int
        Non-negative integer seed for both NumPy and PyTorch generators.

    Returns
    -------
    tuple[np.random.Generator, torch.Generator]
        ``(np_rng, torch_gen)`` initialised from ``seed``.
    """
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError(f"seed must be a non-negative integer, got {seed!r}")

    torch.use_deterministic_algorithms(True)
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    torch.manual_seed(seed)

    np_rng = np.random.default_rng(seed)
    torch_gen = torch.Generator()
    torch_gen.manual_seed(seed)
    return np_rng, torch_gen


def _init_weights(model: RegimeRNN, torch_gen: torch.Generator) -> None:
    """Initialise ``RegimeRNN`` parameters deterministically in canonical draw order.

    Draws strictly from ``torch_gen`` under ``torch.no_grad()``:
    1. For ``j = 0 .. K - 1`` ascending:
       - ``xavier_uniform_(W_hh[j], generator=torch_gen)`` (shape ``(n_h, n_h)``)
       - ``xavier_uniform_(W_xh[j], generator=torch_gen)`` (shape ``(n_h, d)``)
    2. Return-head weights ``w_y`` (shape ``(K, n_h)``):
       - For ``K == 1`` (vanilla) or 1D ``(n_h,)``: ``xavier_uniform_(view(1, -1))``
         (``fan_in = n_h, fan_out = 1``).
       - For stacked 2D ``(K, n_h)``: ``xavier_uniform_(w_y, generator=torch_gen)``
         (``fan_in = n_h, fan_out = K``).
    3. Zero all biases (``b``, ``c``) and regime-head weights/biases (``W_r``, ``b_r``).
    """
    with torch.no_grad():
        K = int(model.K)
        for j in range(K):
            nn.init.xavier_uniform_(model.W_hh[j], generator=torch_gen)
            nn.init.xavier_uniform_(model.W_xh[j], generator=torch_gen)

        w_y = model.w_y
        if w_y.ndim == 1:
            nn.init.xavier_uniform_(w_y.view(1, -1), generator=torch_gen)
        elif w_y.ndim == 2:
            nn.init.xavier_uniform_(w_y, generator=torch_gen)
        else:
            raise ValueError(f"Unsupported w_y shape {tuple(w_y.shape)}")

        model.b.zero_()
        model.c.zero_()
        if hasattr(model, "W_r") and model.W_r is not None:
            model.W_r.zero_()
        if hasattr(model, "b_r") and model.b_r is not None:
            model.b_r.zero_()


def _adapt_seqdata_for_vanilla(data: SeqData) -> SeqData:
    """Return a shallow ``SeqData`` view with trivial ``K=1`` ones beliefs if needed."""
    from regrnn.train import SeqData as SeqDataCls

    if data.xi_filt.ndim == 2 and data.xi_filt.shape[1] == 1 and data.xi_pred.shape[1] == 1:
        return data
    T = len(data)
    ones = torch.ones((T, 1), dtype=torch.float64, device=data.x.device)
    zeros_k = torch.zeros((T,), dtype=torch.int64, device=data.x.device)
    return SeqDataCls(
        x=data.x,
        xi_filt=ones,
        xi_pred=ones,
        k_next=zeros_k,
        y_next=data.y_next,
    )


def train_regime_aware(
    train: SeqData,
    val: SeqData,
    K: int,
    n_h: int,
    tau: int,
    eta: float,
    seed: int,
    max_epochs: int = 200,
) -> tuple[StageResult, StageResult, dict]:
    """Train the K-regime RNN in two stages (L1 on cells+regime head, then L2 on return head).

    Calls ``set_determinism(seed)``, constructs a float64 K-regime RNN from
    ``regrnn.model``, and initialises weights strictly from the returned
    ``torch.Generator`` in fixed canonical order: for ``j = 0 .. K-1``,
    ``W_hh^(j)`` (shape ``(n_h, n_h)``, Xavier fans ``n_h, n_h``) then ``W_xh^(j)``
    (shape ``(n_h, d)``, fans ``d, n_h``); then return-head weights ``W_y`` (2D
    ``(K, n_h)`` with fans ``n_h, K``, or ``K`` separate ``(1, n_h)`` rows in ascending
    ``j`` with fans ``n_h, 1``); all biases ``(b, c)`` and regime head ``(W_r, b_r)``
    are zeroed. Reuses ``regrnn.model``'s forward pass (including its positive floor
    before ``log(xi_{t+1|t})``) and ``L_1``/``L_2`` losses identically in training and
    validation. Stage 1 trains cells and regime head on ``'L1'`` via
    ``regrnn.train.train_stage`` (``patience=20``). Stage 1's deep-copied best
    finite-validation snapshot (or initial weights if ``nonfinite``) is loaded, then
    Stage 2 trains only return-head parameters ``(W_y, c)`` on ``'L2'`` with a fresh
    Adam optimiser (``patience=20``).

    Parameters
    ----------
    train, val : SeqData
        Chronological training and validation sequence containers.
    K : int
        Number of regimes (K >= 2).
    n_h : int
        Hidden state dimension per regime cell.
    tau : int
        TBPTT truncation window length.
    eta : float
        Adam learning rate used in each stage.
    seed : int
        Run seed passed to ``set_determinism``.
    max_epochs : int, default 200
        Maximum epochs per stage (early-stop patience is fixed at 20).

    Returns
    -------
    tuple[StageResult, StageResult, dict]
        ``(stage1, stage2, info)`` where ``info`` contains:
        - ``'frozen_identical'`` (bool): every cell and regime-head tensor in
          ``stage2.state`` is bit-identical via ``torch.equal`` to ``stage1.state``;
        - ``'return_head_changed'`` (bool): at least one return-head tensor in
          ``stage2.state`` differs from its Stage 2 start value (per spec task);
        - ``'return_head_changed_per_tensor'`` (dict[str, bool]): per-parameter movement
          flag for every return-head tensor (e.g. ``W_y``/``w_y`` and ``c``).
    """
    from regrnn.train import train_stage

    if isinstance(K, bool) or not isinstance(K, int) or K < 2:
        raise ValueError(f"K must be an integer >= 2 for regime-aware training, got {K!r}")

    _, torch_gen = set_determinism(seed)

    d_in = int(train.x.shape[-1])
    model = RegimeRNN(d_in=d_in, n_h=n_h, K=K, regime_head=True, seed=seed)
    _init_weights(model, torch_gen)

    stage1_names = {"W_hh", "W_xh", "b", "W_r", "b_r"}
    stage2_names = {"w_y", "c"}

    named_params = dict(model.named_parameters())
    stage1_keys = [name for name in named_params if name in stage1_names]
    stage2_keys = [name for name in named_params if name in stage2_names]

    assert set(stage1_keys).isdisjoint(set(stage2_keys)), (
        "Stage 1 and Stage 2 parameter sets must be disjoint"
    )
    assert set(stage1_keys) | set(stage2_keys) == set(named_params.keys()), (
        f"Stage partition does not cover all model parameters: {set(named_params.keys())}"
    )

    stage1_params = [named_params[k] for k in stage1_keys]
    stage2_params = [named_params[k] for k in stage2_keys]

    stage1 = train_stage(
        model=model,
        params=stage1_params,
        loss="L1",
        train=train,
        val=val,
        tau=tau,
        eta=eta,
        max_epochs=max_epochs,
        patience=20,
    )

    stage1_best_copy = {k: v.detach().clone() for k, v in stage1.state.items()}
    model.load_state_dict(stage1_best_copy)

    ret_before = {k: named_params[k].detach().clone() for k in stage2_keys}

    stage2 = train_stage(
        model=model,
        params=stage2_params,
        loss="L2",
        train=train,
        val=val,
        tau=tau,
        eta=eta,
        max_epochs=max_epochs,
        patience=20,
    )

    frozen_identical = bool(
        stage2.frozen_identical
        and all(torch.equal(stage2.state[k], stage1.state[k]) for k in stage1_keys)
    )
    per_tensor = {
        k: not torch.equal(stage2.state[k], ret_before[k]) for k in stage2_keys
    }
    return_head_changed = any(per_tensor.values())

    info = {
        "frozen_identical": frozen_identical,
        "return_head_changed": return_head_changed,
        "return_head_changed_per_tensor": per_tensor,
    }
    return stage1, stage2, info


def train_vanilla(
    train: SeqData,
    val: SeqData,
    n_h: int,
    tau: int,
    eta: float,
    seed: int,
    max_epochs: int = 200,
) -> StageResult:
    """Train a K=1 vanilla Elman RNN (no regime head) in one stage on L2.

    Calls ``set_determinism(seed)``, constructs a float64 K=1 RNN without a regime head
    from ``regrnn.model``, and initialises weights strictly from the returned
    ``torch.Generator`` in canonical order: ``W_hh`` ``(n_h, n_h)``, ``W_xh``
    ``(n_h, d)``, then ``W_y`` ``(1, n_h)`` (via ``.view(1, -1)`` if stored 1D, giving
    Xavier fans ``n_in=n_h, n_out=1``), with biases ``(b, c)`` zeroed. Trains all
    parameters on ``'L2'`` via ``regrnn.train.train_stage`` (``patience=20``). If
    ``train``/``val`` carry multi-regime beliefs, adapts them to trivial K=1 ones
    without mutating the caller's data.

    Parameters
    ----------
    train, val : SeqData
        Chronological training and validation sequence containers.
    n_h : int
        Hidden state dimension.
    tau : int
        TBPTT truncation window length.
    eta : float
        Adam learning rate.
    seed : int
        Run seed passed to ``set_determinism``.
    max_epochs : int, default 200
        Maximum epochs (early-stop patience is fixed at 20).

    Returns
    -------
    StageResult
        Stage result with deep-copied best weights, ``best_epoch``, and ``best_val``
        equal to ``min`` of finite ``history_val`` entries (or ``inf`` with
        ``status='nonfinite'``).
    """
    from regrnn.train import train_stage

    _, torch_gen = set_determinism(seed)

    train_v = _adapt_seqdata_for_vanilla(train)
    val_v = _adapt_seqdata_for_vanilla(val)

    d_in = int(train_v.x.shape[-1])
    model = RegimeRNN(d_in=d_in, n_h=n_h, K=1, regime_head=False, seed=seed)
    _init_weights(model, torch_gen)

    return train_stage(
        model=model,
        params=list(model.parameters()),
        loss="L2",
        train=train_v,
        val=val_v,
        tau=tau,
        eta=eta,
        max_epochs=max_epochs,
        patience=20,
    )


def grid_configs(draft: bool) -> list[tuple[int, int, float]]:
    """Return hyperparameter triples ``(n_h, tau, eta)`` in canonical grid order.

    Order is ascending ``n_h`` (outer), ascending ``tau`` (middle), ascending ``eta``
    (inner). Full mode (``draft=False``) returns 100 configs from
    ``n_h, tau in {4, 8, 16, 32, 64}`` and ``eta in {1e-4, 3e-4, 1e-3, 3e-3}``.
    Draft mode (``draft=True``) returns 4 configs from ``n_h, tau in {8, 16}`` and
    ``eta = 1e-3``.

    Parameters
    ----------
    draft : bool
        If True, return the 4-configuration draft grid; otherwise the 100-config grid.

    Returns
    -------
    list[tuple[int, int, float]]
        Ordered list of ``(n_h, tau, eta)`` tuples.
    """
    if draft:
        nh_vals, tau_vals, eta_vals = _DRAFT_NH, _DRAFT_TAU, _DRAFT_ETA
    else:
        nh_vals, tau_vals, eta_vals = _FULL_NH, _FULL_TAU, _FULL_ETA
    return [
        (int(n_h), int(tau), float(eta))
        for n_h in nh_vals
        for tau in tau_vals
        for eta in eta_vals
    ]


def _format_val(val: float) -> str:
    """Format a validation loss value for CSV output, mapping non-finite values to ``'inf'``."""
    return repr(float(val)) if math.isfinite(val) else "inf"


def run_grid(
    kind: str,
    train: SeqData,
    val: SeqData,
    K: int,
    seed: int,
    draft: bool,
    out_csv: str | None = None,
) -> tuple[tuple[int, int, float], tuple[StageResult, StageResult, dict] | StageResult]:
    """Run grid search for ``'regime'`` or ``'vanilla'``, write CSV, and return best config.

    Evaluates every configuration in ``grid_configs(draft)`` with ``max_epochs=30`` in
    draft mode or ``200`` in full mode, using the same ``seed`` for each configuration.
    Overwrites ``out_csv`` (mode ``'w'``; defaults: ``'results/grid.csv'`` for
    ``'regime'``, ``'results/grid_vanilla.csv'`` for ``'vanilla'``) with one header and
    one row per configuration in grid order, columns:
    ``model,n_h,tau,eta,best_val_stage1,best_val_stage2,epochs_stage1,epochs_stage2,status``.
    Vanilla rows leave stage-1 columns empty and place their L2 stage in stage-2
    columns; regime rows set ``status='ok'`` iff both stages are ``'ok'``, else
    ``'nonfinite'``; non-finite best values are written as ``inf``. Selects the lowest
    ``best_val_stage2`` using strict ``<`` (first in grid order on ties) and logs the
    chosen configuration.

    Parameters
    ----------
    kind : str
        ``'regime'`` or ``'vanilla'`` (raises ``ValueError`` otherwise).
    train, val : SeqData
        Chronological training and validation splits.
    K : int
        Number of regimes (used for ``kind='regime'``).
    seed : int
        Deterministic seed reused for every grid configuration.
    draft : bool
        If True, use draft grid (4 configs, ``max_epochs=30``); else full (100, ``200``).
    out_csv : str | None, default None
        Destination CSV path; uses kind-specific default when ``None``.

    Returns
    -------
    tuple[tuple[int, int, float], tuple[StageResult, StageResult, dict] | StageResult]
        ``(best_cfg, best_result)`` where ``best_result`` is the ``train_regime_aware``
        tuple for ``kind='regime'`` or the ``StageResult`` for ``kind='vanilla'``.
    """
    if kind not in ("regime", "vanilla"):
        raise ValueError(f"kind must be 'regime' or 'vanilla', got {kind!r}")

    max_epochs = 30 if draft else 200
    csv_path = Path(
        out_csv
        if out_csv is not None
        else ("results/grid.csv" if kind == "regime" else "results/grid_vanilla.csv")
    )

    configs = grid_configs(draft)
    rows: list[dict[str, object]] = []

    best_cfg: tuple[int, int, float] | None = None
    best_res: tuple[StageResult, StageResult, dict] | StageResult | None = None
    best_score = math.inf

    for cfg in configs:
        n_h, tau, eta = cfg
        if kind == "regime":
            res_regime = train_regime_aware(
                train=train,
                val=val,
                K=K,
                n_h=n_h,
                tau=tau,
                eta=eta,
                seed=seed,
                max_epochs=max_epochs,
            )
            stage1, stage2, _ = res_regime
            val1 = stage1.best_val if math.isfinite(stage1.best_val) else math.inf
            val2 = stage2.best_val if math.isfinite(stage2.best_val) else math.inf
            row_status = (
                "ok"
                if (stage1.status == "ok" and stage2.status == "ok")
                else "nonfinite"
            )
            rows.append(
                {
                    "model": "regime",
                    "n_h": n_h,
                    "tau": tau,
                    "eta": eta,
                    "best_val_stage1": _format_val(val1),
                    "best_val_stage2": _format_val(val2),
                    "epochs_stage1": stage1.epochs_run,
                    "epochs_stage2": stage2.epochs_run,
                    "status": row_status,
                }
            )
            score = val2
            res_cur: tuple[StageResult, StageResult, dict] | StageResult = res_regime
        else:
            res_van = train_vanilla(
                train=train,
                val=val,
                n_h=n_h,
                tau=tau,
                eta=eta,
                seed=seed,
                max_epochs=max_epochs,
            )
            val2 = res_van.best_val if math.isfinite(res_van.best_val) else math.inf
            rows.append(
                {
                    "model": "vanilla",
                    "n_h": n_h,
                    "tau": tau,
                    "eta": eta,
                    "best_val_stage1": "",
                    "best_val_stage2": _format_val(val2),
                    "epochs_stage1": "",
                    "epochs_stage2": res_van.epochs_run,
                    "status": res_van.status,
                }
            )
            score = val2
            res_cur = res_van

        if best_cfg is None or (math.isfinite(score) and score < best_score):
            best_cfg = cfg
            best_res = res_cur
            best_score = score

    assert best_cfg is not None and best_res is not None

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=_GRID_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    logger.info(
        "Selected %s grid config (n_h=%d, tau=%d, eta=%g) with best_val_stage2=%s (wrote %s)",
        kind,
        best_cfg[0],
        best_cfg[1],
        best_cfg[2],
        _format_val(best_score),
        csv_path,
    )

    return best_cfg, best_res

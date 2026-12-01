"""Joint stage 2 (the M5 fix) and the grid that uses it.

The original stage 2 (``two_stage.train_regime_aware``) freezes the cells, which stage 1 trained
only on the regime loss L1, and fits a linear return head on top. On the paper's synthetic sets
that made the regime-aware network lose to the vanilla RNN. Here stage 2 trains the cells and the
return head on L = L2 + λ·L1 with the regime head frozen, so the memory learns the return target
while the λ·L1 term keeps the regime forecasts close to stage 1's.

Stage 1 does not depend on λ, so the grid trains it once per (n_h, τ, η) and reuses it.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass, field
from pathlib import Path

import torch

from regrnn.model import RegimeRNN
from regrnn.train import SeqData, StageResult, _compute_window_loss, train_stage
from regrnn.two_stage import _adapt_seqdata_for_vanilla, _init_weights, set_determinism

CELLS = ("W_hh", "W_xh", "b")
RETURN_HEAD = ("w_y", "c")
REGIME_HEAD = ("W_r", "b_r")

DRAFT = {"n_h": (8, 16), "tau": (8, 16), "eta": (1e-3,), "lam": (0.1, 1.0), "max_epochs": 60}
FULL = {"n_h": (4, 8, 16, 32, 64), "tau": (4, 8, 16, 32, 64), "eta": (1e-4, 3e-4, 1e-3, 3e-3),
        "lam": (0.1, 1.0), "max_epochs": 200}
PATIENCE = 20


@dataclass
class FittedModel:
    """A trained network with its configuration and validation scores."""

    kind: str                                   # "regime" or "vanilla"
    model: RegimeRNN
    n_h: int
    tau: int
    eta: float
    lam: float | None = None
    stage2: str | None = None                   # "joint" or "head_only" for kind == "regime"
    val_L1: float = math.nan
    val_L2: float = math.nan
    epochs: dict[str, int] = field(default_factory=dict)
    history: dict[str, list[float]] = field(default_factory=dict)


def validation_losses(model: RegimeRNN, train: SeqData, val: SeqData) -> tuple[float, float]:
    """(L1, L2) on the validation split, hidden state carried on from the end of training."""
    with torch.no_grad():
        h0 = torch.zeros(model.n_h, dtype=torch.float64)
        out_tr = model(train.x, train.xi_filt, train.xi_pred, h0)
        out = model(val.x, val.xi_filt, val.xi_pred, out_tr["h_last"])
        l2 = float(torch.mean((out["yhat"] - val.y_next) ** 2))
        if not model.regime_head:
            return math.nan, l2
        p = out["pi"].clamp_min(1e-300)
        l1 = float(-torch.log(p[torch.arange(len(val)), val.k_next]).mean())
    return l1, l2


def train_stage1(train: SeqData, val: SeqData, K: int, n_h: int, tau: int, eta: float, seed: int,
                 max_epochs: int) -> tuple[RegimeRNN, StageResult]:
    """Stage 1: cells and regime head on L1 (as in two_stage.train_regime_aware)."""
    _, gen = set_determinism(seed)
    model = RegimeRNN(d_in=int(train.x.shape[-1]), n_h=n_h, K=K, regime_head=True, seed=seed)
    _init_weights(model, gen)
    named = dict(model.named_parameters())
    res = train_stage(model, [named[k] for k in CELLS + REGIME_HEAD], "L1", train, val, tau, eta,
                      max_epochs, PATIENCE)
    model.load_state_dict(res.state)
    return model, res


def train_stage2(stage1_model: RegimeRNN, train: SeqData, val: SeqData, tau: int, eta: float,
                 lam: float, max_epochs: int, mode: str = "joint") -> tuple[RegimeRNN, StageResult]:
    """Stage 2 on a copy of the stage-1 model.

    mode="joint":     cells + return head on L2 + lam·L1 (regime head frozen).
    mode="head_only": return head only on L2 (the original eq. 13).
    """
    if mode not in ("joint", "head_only"):
        raise ValueError(f"mode must be 'joint' or 'head_only', got {mode!r}")
    model = RegimeRNN(d_in=stage1_model.d_in, n_h=stage1_model.n_h, K=stage1_model.K,
                      regime_head=True, seed=stage1_model.seed)
    model.load_state_dict({k: v.detach().clone() for k, v in stage1_model.state_dict().items()})
    named = dict(model.named_parameters())
    keys = CELLS + RETURN_HEAD if mode == "joint" else RETURN_HEAD
    loss = f"joint:{lam!r}" if mode == "joint" else "L2"
    torch.manual_seed(0)
    res = train_stage(model, [named[k] for k in keys], loss, train, val, tau, eta, max_epochs, PATIENCE)
    model.load_state_dict(res.state)
    return model, res


def train_vanilla(train: SeqData, val: SeqData, n_h: int, tau: int, eta: float, seed: int,
                  max_epochs: int) -> tuple[RegimeRNN, StageResult]:
    """K = 1 Elman RNN, all parameters on L2 (same as two_stage.train_vanilla, returns the model)."""
    _, gen = set_determinism(seed)
    tr, va = _adapt_seqdata_for_vanilla(train), _adapt_seqdata_for_vanilla(val)
    model = RegimeRNN(d_in=int(tr.x.shape[-1]), n_h=n_h, K=1, regime_head=False, seed=seed)
    _init_weights(model, gen)
    res = train_stage(model, list(model.parameters()), "L2", tr, va, tau, eta, max_epochs, PATIENCE)
    model.load_state_dict(res.state)
    return model, res


def run_grid(train: SeqData, val: SeqData, K: int, seed: int = 0, draft: bool = True,
             stage2_modes: tuple[str, ...] = ("joint",), out_csv: str | Path | None = None,
             log=print, vanilla_train: SeqData | None = None,
             vanilla_val: SeqData | None = None) -> dict[str, FittedModel]:
    """Grid over (n_h, τ, η) and, for the joint stage 2, λ. Returns the best model of each kind.

    Kinds: "regime:<mode>" for each stage-2 mode, and "vanilla". Selection is on validation L2
    (the return goal), ties to the first in grid order; every row also records validation L1.
    """
    grid = DRAFT if draft else FULL
    rows, best = [], {}
    vtr = _adapt_seqdata_for_vanilla(vanilla_train if vanilla_train is not None else train)
    vva = _adapt_seqdata_for_vanilla(vanilla_val if vanilla_val is not None else val)

    def consider(name: str, fm: FittedModel) -> None:
        rows.append({"model": name, "n_h": fm.n_h, "tau": fm.tau, "eta": fm.eta, "lam": fm.lam,
                     "val_L1": fm.val_L1, "val_L2": fm.val_L2, **{f"epochs_{k}": v for k, v in fm.epochs.items()}})
        if name not in best or fm.val_L2 < best[name].val_L2:
            best[name] = fm

    for n_h in grid["n_h"]:
        for tau in grid["tau"]:
            for eta in grid["eta"]:
                m1, r1 = train_stage1(train, val, K, n_h, tau, eta, seed, grid["max_epochs"])
                for mode in stage2_modes:
                    for lam in (grid["lam"] if mode == "joint" else (None,)):
                        m2, r2 = train_stage2(m1, train, val, tau, eta, lam or 0.0, grid["max_epochs"], mode)
                        l1, l2 = validation_losses(m2, train, val)
                        consider(f"regime:{mode}", FittedModel(
                            "regime", m2, n_h, tau, eta, lam, mode, l1, l2,
                            {"stage1": r1.epochs_run, "stage2": r2.epochs_run},
                            {"stage1_val": r1.history_val, "stage2_val": r2.history_val}))
                        log(f"  regime:{mode} n_h={n_h} tau={tau} eta={eta} lam={lam}: val L1 {l1:.4f}, "
                            f"L2 {l2:.5f} ({r1.epochs_run}+{r2.epochs_run} epochs)")
                mv, rv = train_vanilla(vtr, vva, n_h, tau, eta, seed, grid["max_epochs"])
                _, l2v = validation_losses(mv, vtr, vva)
                consider("vanilla", FittedModel("vanilla", mv, n_h, tau, eta, None, None, math.nan, l2v,
                                                {"stage2": rv.epochs_run}, {"val": rv.history_val}))
                log(f"  vanilla n_h={n_h} tau={tau} eta={eta}: val L2 {l2v:.5f} ({rv.epochs_run} epochs)")
    if out_csv is not None:
        Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
        cols = sorted({k for r in rows for k in r}, key=lambda c: list(rows[0]).index(c) if c in rows[0] else 99)
        with open(out_csv, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)
    return best

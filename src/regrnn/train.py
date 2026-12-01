"""Single-stage TBPTT(tau) trainer for the regime-aware RNN (Section 5, eq. 12).

Time-alignment convention
-------------------------
Every row ``t`` (0-based, ``t = 0, ..., T - 1``) of :class:`SeqData` holds only
inputs dated ``<= t`` (``x[t]``, ``xi_filt[t]``, ``xi_pred[t]``) together with
the one-step-ahead targets for step ``t + 1`` (``k_next[t]``, ``y_next[t]``).
Accordingly, the model outputs ``pi_t`` and ``y_hat_t`` produced from row ``t``
are scored directly against ``k_next[t]`` and ``y_next[t]``. The trainer never
shifts indices.

Hidden-state indexing convention
--------------------------------
The initial hidden state prior to row ``0`` is ``h_0 = 0`` (shape ``(n_h,)``).
Processing 0-based row ``t`` maps the pre-step hidden state ``h_t`` to the
post-step hidden state ``h_{t+1}`` and produces ``(pi_t, y_hat_t)`` from
``h_{t+1}``. Thus a window ``[a, b)`` of length ``b - a`` executes exactly
``b - a`` recurrence steps (rows ``a, ..., b - 1``) and returns terminal state
``h_end = h_b`` (the state left immediately after row ``b - 1``). After the
full training sequence (rows ``0, ..., T_train - 1``), the terminal state is
``h_{T_train}``, and validation row ``0`` is the first row processed from
``h_{T_train}`` (executing ``T_val`` steps with no extra step or repeated row).

Validation convention
---------------------
At the end of each epoch ``e = 1, ..., epochs_run`` (and diagnostically before
epoch 1), the validation loss is recomputed under ``torch.no_grad()`` using the
current (end-of-epoch) weights by propagating the hidden state from ``h_0 = 0``
across the full training sequence (rows ``0, ..., T_train - 1``) to obtain
``h_{T_train}`` and then scoring the validation sequence starting at validation
row ``0`` from ``h_{T_train}``. Because ``h_{T_train}`` is recomputed from the
current weights rather than reused from mid-epoch training steps, ``val_loss``
depends only on the weights. The pre-epoch-1 losses ``init_train_loss`` and
``init_val_loss`` are diagnostic fields only: they are never appended to
``train_loss`` or ``val_loss`` (which have length ``epochs_run``) and never
enter best-weight selection or the patience counter (``best_epoch >= 1``).

Defaults: ``tau = 8``, ``eta = 1e-3``, ``max_epochs = 200``, ``patience = 20``.
Stage freezing, hyperparameter grids, and random seeding belong to a later
milestone and are intentionally absent here.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable

import torch

from regrnn.model import loss_regime, loss_return


@dataclass(frozen=True)
class SeqData:
    """Time-aligned sequence container for TBPTT training and evaluation.

    Row ``t`` contains only inputs dated ``<= t`` and targets for ``t + 1``.
    All five tensors share leading length ``T``.

    Attributes
    ----------
    x : torch.Tensor
        Standardised feature matrix of shape ``(T, d)``, dtype ``torch.float64``.
    xi_filt : torch.Tensor
        Filtered regime belief vectors ``xi_{t|t}`` of shape ``(T, K)``,
        dtype ``torch.float64``.
    xi_pred : torch.Tensor
        One-step-ahead predicted regime probabilities ``xi_{t+1|t}`` of shape
        ``(T, K)``, dtype ``torch.float64``.
    k_next : torch.Tensor
        0-based target regime labels ``k_{t+1}`` of shape ``(T,)``,
        dtype ``torch.int64``.
    y_next : torch.Tensor
        One-step-ahead scalar targets ``r_{t+1}`` (per cent log returns) or
        ``x_{t+1}`` (synthetic units) of shape ``(T,)``, dtype ``torch.float64``.
    """

    x: torch.Tensor
    xi_filt: torch.Tensor
    xi_pred: torch.Tensor
    k_next: torch.Tensor
    y_next: torch.Tensor

    def __len__(self) -> int:
        """Return the number of time steps ``T`` in the sequence."""
        return int(self.x.shape[0])

    def window(self, a: int, b: int) -> SeqData:
        """Return a :class:`SeqData` view slicing every field on ``[a, b)``.

        Parameters
        ----------
        a : int
            Inclusive start index, ``0 <= a <= b <= len(self)``.
        b : int
            Exclusive end index, ``0 <= a <= b <= len(self)``.

        Returns
        -------
        SeqData
            New :class:`SeqData` whose fields are ``field[a:b]`` with no index
            shifting.

        Raises
        ------
        ValueError
            If ``a < 0``, ``b > len(self)``, or ``a > b``.
        """
        if (
            isinstance(a, bool)
            or not isinstance(a, int)
            or isinstance(b, bool)
            or not isinstance(b, int)
        ):
            raise ValueError(f"Window bounds must be integers, got a={a!r}, b={b!r}")
        n = len(self)
        if a < 0 or b > n or a > b:
            raise ValueError(
                f"Window bounds must satisfy 0 <= a <= b <= {n}, got a={a}, b={b}"
            )
        return SeqData(
            x=self.x[a:b],
            xi_filt=self.xi_filt[a:b],
            xi_pred=self.xi_pred[a:b],
            k_next=self.k_next[a:b],
            y_next=self.y_next[a:b],
        )


WindowLoss = Callable[
    [torch.nn.Module, SeqData, torch.Tensor],
    tuple[torch.Tensor, torch.Tensor],
]
"""Callable ``(model, window, h0) -> (mean_loss, h_end)``.

``h0`` has shape ``(n_h,)`` and dtype ``torch.float64`` (the pre-step state
before ``window`` row ``0``); ``mean_loss`` is a 0-D scalar ``torch.float64``
tensor giving the mean loss over the steps of ``window``; ``h_end`` has shape
``(n_h,)`` and dtype ``torch.float64`` and holds the post-step hidden state
immediately after ``window``'s final row ``len(window) - 1``.
"""


@dataclass
class StageResult:
    """Outputs and diagnostics from a single :func:`train_stage` run.

    Attributes
    ----------
    state : dict[str, torch.Tensor]
        Detached cloned ``state_dict`` snapshot from ``best_epoch`` (or initial
        weights when ``status == 'nonfinite'``).
    best_epoch : int
        1-based epoch index achieving the strictly lowest finite validation loss
        (earliest epoch on ties), or ``0`` when ``status == 'nonfinite'``.
    best_val : float
        Lowest finite validation loss observed, or ``math.inf`` when
        ``status == 'nonfinite'``.
    history_train : list[float]
        Length-weighted per-epoch training losses, one entry per epoch run.
    history_val : list[float]
        Per-epoch validation losses, one entry per epoch run.
    epochs_run : int
        Total number of completed epochs (``len(history_val)``).
    status : str
        ``'ok'`` if at least one epoch had a finite validation loss, else
        ``'nonfinite'``.
    frozen_identical : bool
        ``True`` if every parameter outside ``params`` remained bit-identical
        (``torch.equal``) across the stage.
    """

    state: dict[str, torch.Tensor]
    best_epoch: int
    best_val: float
    history_train: list[float]
    history_val: list[float]
    epochs_run: int
    status: str = "ok"
    frozen_identical: bool = True


@dataclass
class TrainResult:
    """Outputs and diagnostics from a single :func:`train_stage` run.

    Attributes
    ----------
    best_state : dict[str, torch.Tensor]
        Detached cloned parameter snapshot ``{name: p.detach().clone()}`` for
        every parameter of ``model`` at ``best_epoch``.
    best_epoch : int
        1-based epoch index (``1 <= best_epoch <= epochs_run``) achieving the
        strictly lowest validation loss in ``val_loss`` (earliest epoch on
        ties). Pre-epoch-1 weights are never selected.
    best_val : float
        Lowest validation loss observed in ``val_loss``, achieved at
        ``best_epoch``.
    train_loss : list[float]
        Length-weighted per-epoch training losses of length ``epochs_run`` (one
        entry per epoch ``1..epochs_run``), computed from pre-step window
        losses. Does not include ``init_train_loss``.
    val_loss : list[float]
        Per-epoch validation losses of length ``epochs_run`` (one entry per
        epoch ``1..epochs_run``), computed under ``torch.no_grad()`` from
        end-of-epoch weights. Does not include ``init_val_loss``.
    init_train_loss : float
        Diagnostic pre-epoch-1 no-grad training loss from ``h_0 = 0``. Excluded
        from ``train_loss``, best-weight selection, and early stopping.
    init_val_loss : float
        Diagnostic pre-epoch-1 no-grad validation loss from
        :func:`evaluate_stage`. Excluded from ``val_loss``, best-weight
        selection, and early stopping.
    steps_per_epoch : int
        Number of TBPTT windows (and Adam steps) per epoch,
        ``ceil(len(train) / tau)``.
    epochs_run : int
        Total number of completed epochs (``1 <= epochs_run <= max_epochs``).
    stopped_early : bool
        ``True`` if early stopping (``patience`` consecutive epochs without
        strict validation improvement) ended the run before ``max_epochs``.
    """

    best_state: dict[str, torch.Tensor]
    best_epoch: int
    best_val: float
    train_loss: list[float]
    val_loss: list[float]
    init_train_loss: float
    init_val_loss: float
    steps_per_epoch: int
    epochs_run: int
    stopped_early: bool


def _validate_seqdata(data: SeqData, *, require_non_empty: bool = True) -> None:
    """Validate field types, non-emptiness, dtypes, and shapes of a :class:`SeqData`."""
    if not isinstance(data, SeqData):
        raise TypeError(f"Expected SeqData, got {type(data).__name__}")

    fields = (
        ("x", data.x),
        ("xi_filt", data.xi_filt),
        ("xi_pred", data.xi_pred),
        ("k_next", data.k_next),
        ("y_next", data.y_next),
    )
    for name, tensor in fields:
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(
                f"SeqData.{name} must be a torch.Tensor, got {type(tensor).__name__}"
            )

    for name, tensor in fields:
        if tensor.ndim < 1:
            raise ValueError(
                f"SeqData.{name} must have at least 1 dimension, got shape {tuple(tensor.shape)}"
            )

    T = int(data.x.shape[0])
    if require_non_empty and T == 0:
        raise ValueError("SeqData must be non-empty (len(data) >= 1)")

    for name in ("x", "xi_filt", "xi_pred", "y_next"):
        tensor = getattr(data, name)
        if tensor.dtype != torch.float64:
            raise TypeError(
                f"SeqData.{name} must have dtype torch.float64, got {tensor.dtype}"
            )
    if data.k_next.dtype != torch.int64:
        raise TypeError(
            f"SeqData.k_next must have dtype torch.int64, got {data.k_next.dtype}"
        )

    if data.x.ndim != 2 or data.x.shape[1] < 1:
        raise ValueError(
            f"SeqData.x must have shape (T, d) with d >= 1, got {tuple(data.x.shape)}"
        )
    if data.xi_filt.ndim != 2 or data.xi_filt.shape[0] != T or data.xi_filt.shape[1] < 1:
        raise ValueError(
            f"SeqData.xi_filt must have shape ({T}, K) with K >= 1, got {tuple(data.xi_filt.shape)}"
        )
    if data.xi_pred.ndim != 2 or data.xi_pred.shape != data.xi_filt.shape:
        raise ValueError(
            f"SeqData.xi_pred must have shape {tuple(data.xi_filt.shape)}, got {tuple(data.xi_pred.shape)}"
        )
    if data.k_next.ndim != 1 or data.k_next.shape[0] != T:
        raise ValueError(
            f"SeqData.k_next must have shape ({T},), got {tuple(data.k_next.shape)}"
        )
    if data.y_next.ndim != 1 or data.y_next.shape[0] != T:
        raise ValueError(
            f"SeqData.y_next must have shape ({T},), got {tuple(data.y_next.shape)}"
        )


def _validate_h0(h0: torch.Tensor) -> None:
    """Validate hidden state tensor ``h0`` is 1-D ``torch.float64``."""
    if not isinstance(h0, torch.Tensor):
        raise TypeError(f"h0 must be a torch.Tensor, got {type(h0).__name__}")
    if h0.ndim != 1:
        raise ValueError(f"h0 must be 1-D of shape (n_h,), got shape {tuple(h0.shape)}")
    if h0.dtype != torch.float64:
        raise TypeError(f"h0 must have dtype torch.float64, got {h0.dtype}")


def regime_window_loss(
    model: torch.nn.Module,
    data: SeqData,
    h0: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute M3's regime negative log-likelihood ``L_1`` [nats] on one window.

    Runs ``model`` forward over the ``len(data)`` rows of ``data`` starting
    from pre-step hidden state ``h0`` and delegates loss computation directly
    to M3's ``L_1`` loss function on ``(pi, data.k_next)`` without clamping
    probabilities or re-deriving ``L_1``.

    Parameters
    ----------
    model : torch.nn.Module
        M3 regime-aware RNN model with a regime head.
    data : SeqData
        Non-empty window of length ``T_w >= 1``.
    h0 : torch.Tensor
        Initial pre-step hidden state before row ``0`` of ``data``, of shape
        ``(n_h,)`` and dtype ``torch.float64``.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        ``(mean_loss, h_end)`` where ``mean_loss`` is a 0-D ``float64`` scalar
        tensor (mean ``L_1`` over the window's steps, in nats) and ``h_end`` is
        a 1-D ``float64`` tensor of shape ``(n_h,)`` giving the post-step
        hidden state immediately after row ``len(data) - 1`` (still attached to
        the autograd graph).

    Raises
    ------
    ValueError
        If ``len(data) == 0``, ``h0.ndim != 1``, or ``model`` has no regime
        head.
    TypeError
        If ``h0`` or any floating tensor in ``data`` is not ``torch.float64``,
        or ``data.k_next`` is not ``torch.int64``.
    FloatingPointError
        If any per-step loss in the window is non-finite (e.g. ``log 0`` from
        a zero entry in ``xi_pred``), naming the offending 0-based step index
        within the window.
    """
    _validate_seqdata(data, require_non_empty=True)
    _validate_h0(h0)
    if hasattr(model, "regime_head") and not model.regime_head:
        raise ValueError("Model has no regime head (regime_head=False)")

    out = model(data.x, data.xi_filt, data.xi_pred, h0)
    if ("pi" in out and out["pi"] is None) or out.get("logits") is None:
        raise ValueError("Model output has no regime head predictions")

    h_end = out["h_last"]
    loss_val = loss_regime(out, data.k_next)

    if not bool(torch.isfinite(loss_val).item()):
        with torch.no_grad():
            logits = out["logits"]
            for s in range(len(data)):
                step_loss = loss_regime(
                    {"logits": logits[s : s + 1]},
                    data.k_next[s : s + 1],
                )
                if not bool(torch.isfinite(step_loss).item()):
                    raise FloatingPointError(f"Non-finite loss at step {s}")
        raise FloatingPointError("Non-finite loss in window")

    # Also catch zero-probability targets masked by M3's internal log-clamp when
    # xi_pred[s, k_next[s]] == 0 (which mathematically corresponds to -log 0 = inf).
    with torch.no_grad():
        t_idx = torch.arange(len(data), dtype=torch.long, device=data.xi_pred.device)
        target_pred = data.xi_pred[t_idx, data.k_next]
        bad_mask = target_pred <= 0.0
        if bool(torch.any(bad_mask).item()):
            bad_steps = torch.nonzero(bad_mask, as_tuple=False).view(-1)
            s = int(bad_steps[0].item())
            raise FloatingPointError(
                f"Non-finite loss at step {s}: xi_pred[{s}, {int(data.k_next[s].item())}] <= 0 (log 0)"
            )

    return loss_val, h_end


def return_window_loss(
    model: torch.nn.Module,
    data: SeqData,
    h0: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute M3's return MSE loss ``L_2`` [target units^2] on one window.

    Runs ``model`` forward over the ``len(data)`` rows of ``data`` starting
    from pre-step hidden state ``h0`` and delegates loss computation directly
    to M3's ``L_2`` loss function on ``(y_hat, data.y_next)`` without
    re-deriving ``L_2``.

    Parameters
    ----------
    model : torch.nn.Module
        M3 regime-aware RNN (or ``K = 1`` vanilla RNN) model.
    data : SeqData
        Non-empty window of length ``T_w >= 1``.
    h0 : torch.Tensor
        Initial pre-step hidden state before row ``0`` of ``data``, of shape
        ``(n_h,)`` and dtype ``torch.float64``.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        ``(mean_loss, h_end)`` where ``mean_loss`` is a 0-D ``float64`` scalar
        tensor (mean ``L_2`` over the window's steps, in target units squared)
        and ``h_end`` is a 1-D ``float64`` tensor of shape ``(n_h,)`` giving
        the post-step hidden state immediately after row ``len(data) - 1``
        (still attached to the autograd graph).

    Raises
    ------
    ValueError
        If ``len(data) == 0`` or ``h0.ndim != 1``.
    TypeError
        If ``h0`` or any floating tensor in ``data`` is not ``torch.float64``,
        or ``data.k_next`` is not ``torch.int64``.
    FloatingPointError
        If any per-step loss in the window is non-finite, naming the offending
        0-based step index within the window.
    """
    _validate_seqdata(data, require_non_empty=True)
    _validate_h0(h0)

    out = model(data.x, data.xi_filt, data.xi_pred, h0)
    h_end = out["h_last"]
    loss_val = loss_return(out, data.y_next)

    if not bool(torch.isfinite(loss_val).item()):
        with torch.no_grad():
            yhat = out["yhat"]
            for s in range(len(data)):
                step_loss = loss_return(
                    {"yhat": yhat[s : s + 1]},
                    data.y_next[s : s + 1],
                )
                if not bool(torch.isfinite(step_loss).item()):
                    raise FloatingPointError(f"Non-finite loss at step {s}")
        raise FloatingPointError("Non-finite loss in window")

    return loss_val, h_end


def evaluate_stage(
    model: torch.nn.Module,
    loss: WindowLoss,
    train: SeqData,
    val: SeqData,
) -> float:
    """Compute mean validation loss under ``torch.no_grad()`` carrying ``h_{T_train}``.

    Propagates the hidden state from ``h_0 = 0`` (shape ``(n_h,)``,
    ``torch.float64``) across all ``T_train = len(train)`` rows of ``train``
    (rows ``0, ..., T_train - 1``) using the model's current weights to obtain
    the post-step state ``h_{T_train}`` left immediately after training row
    ``T_train - 1``. Then evaluates ``loss`` over ``val`` starting directly at
    validation row ``0`` from ``h_{T_train}`` (executing ``len(val)`` steps
    with no extra step and no repeated row). Touches no parameters, gradients,
    or optimiser state.

    Parameters
    ----------
    model : torch.nn.Module
        Model to evaluate using its current weights.
    loss : WindowLoss
        Window-level loss callable returning ``(mean_loss, h_end)``.
    train : SeqData
        Non-empty training sequence used to spin up ``h_{T_train}`` from
        ``h_0 = 0``.
    val : SeqData
        Non-empty validation sequence scored starting at row ``0`` from
        ``h_{T_train}``.

    Returns
    -------
    float
        Mean validation loss over all steps of ``val``.

    Raises
    ------
    ValueError
        If ``len(train) == 0`` or ``len(val) == 0``.
    TypeError
        If any floating data tensor is not ``torch.float64`` or ``k_next`` is
        not ``torch.int64``.
    FloatingPointError
        Propagated from ``loss`` if any per-step loss is non-finite.
    """
    _validate_seqdata(train, require_non_empty=True)
    _validate_seqdata(val, require_non_empty=True)

    n_h = int(model.n_h)
    with torch.no_grad():
        h0 = torch.zeros(n_h, dtype=torch.float64, device=train.x.device)
        _, h_train_end = loss(model, train, h0)
        val_t, _ = loss(model, val, h_train_end)
        return float(val_t.item())


def _compute_window_loss(
    model: torch.nn.Module,
    data: SeqData,
    h0: torch.Tensor,
    loss_name: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate M3's L1 or L2 window loss without raising on non-finite values."""
    _validate_seqdata(data, require_non_empty=True)
    _validate_h0(h0)
    if loss_name == "L1":
        if hasattr(model, "regime_head") and not model.regime_head:
            raise ValueError("Model has no regime head (regime_head=False)")
        out = model(data.x, data.xi_filt, data.xi_pred, h0)
        if ("pi" in out and out["pi"] is None) or out.get("logits") is None:
            raise ValueError("Model output has no regime head predictions")
        h_end = out["h_last"]
        loss_val = loss_regime(out, data.k_next)
        return loss_val, h_end
    if loss_name == "L2":
        out = model(data.x, data.xi_filt, data.xi_pred, h0)
        h_end = out["h_last"]
        loss_val = loss_return(out, data.y_next)
        return loss_val, h_end
    lam = joint_lambda(loss_name)
    if lam is not None:
        out = model(data.x, data.xi_filt, data.xi_pred, h0)
        loss_val = loss_return(out, data.y_next) + lam * loss_regime(out, data.k_next)
        return loss_val, out["h_last"]
    raise ValueError(f"loss must be 'L1', 'L2' or 'joint:<lambda>', got {loss_name!r}")


def joint_lambda(loss_name: str) -> float | None:
    """λ of a joint loss name 'joint:<λ>' (L = L2 + λ·L1), or None for any other name."""
    if isinstance(loss_name, str) and loss_name.startswith("joint:"):
        lam = float(loss_name.split(":", 1)[1])
        if not (lam >= 0 and math.isfinite(lam)):
            raise ValueError(f"joint loss weight must be finite and >= 0, got {lam!r}")
        return lam
    return None


def _evaluate_stage_loss(
    model: torch.nn.Module,
    loss_name: str,
    train: SeqData,
    val: SeqData,
) -> float:
    """Evaluate validation loss under ``torch.no_grad()`` carrying ``h_{T_train}``."""
    n_h = int(model.n_h)
    with torch.no_grad():
        h0 = torch.zeros(n_h, dtype=torch.float64, device=train.x.device)
        _, h_train_end = _compute_window_loss(model, train, h0, loss_name)
        val_t, _ = _compute_window_loss(model, val, h_train_end, loss_name)
        return float(val_t.item())


def train_stage(
    model: torch.nn.Module,
    params: list[torch.nn.Parameter],
    loss: str,
    train: SeqData,
    val: SeqData,
    tau: int,
    eta: float,
    max_epochs: int = 200,
    patience: int = 20,
) -> StageResult:
    """Train one stage with chronological TBPTT(tau), Adam, parameter freezing, and early stopping.

    Freezes every parameter of ``model`` outside ``params`` via
    ``requires_grad_(False)`` for the duration of the stage (restoring original
    ``requires_grad`` flags in a ``finally`` block) and asserts bit-identity
    (``torch.equal``) of all frozen parameters after the stage.

    Constructs a fresh ``torch.optim.Adam(params, lr=eta)`` per call and steps
    strictly on ``params``. Each epoch resets ``h_0 = 0``, iterates consecutive
    TBPTT(``tau``) windows over ``train`` detaching ``h`` at boundaries, and
    evaluates validation loss under ``torch.no_grad()`` carrying ``h_{T_train}``.
    A non-finite validation loss never counts as an improvement, counts toward
    ``patience``, and if no epoch produces a finite validation loss, returns a
    deep copy of the initial weights with ``status='nonfinite'``,
    ``best_val=math.inf``, and ``best_epoch=0``.

    Parameters
    ----------
    model : torch.nn.Module
        Model whose parameters are trained, frozen, and snapshotted.
    params : list[torch.nn.Parameter]
        Active parameters updated by Adam during this stage (all ``torch.float64``).
    loss : str
        Loss identifier: ``'L1'`` (regime cross-entropy) or ``'L2'`` (return MSE).
    train : SeqData
        Non-empty training sequence.
    val : SeqData
        Non-empty validation sequence.
    tau : int
        TBPTT truncation window length (``tau >= 1``).
    eta : float
        Adam learning rate (``eta > 0``).
    max_epochs : int, default=200
        Maximum number of training epochs (``max_epochs >= 1``).
    patience : int, default=20
        Stop after ``patience`` consecutive epochs without strict finite
        validation loss improvement (``patience >= 1``).

    Returns
    -------
    StageResult
        Deep-copied best-weight snapshot, epoch metadata, per-epoch training and
        validation loss histories of length ``epochs_run``, status, and frozen
        bit-identity flag.
    """
    if loss not in ("L1", "L2") and joint_lambda(loss) is None:
        raise ValueError(f"loss must be 'L1', 'L2' or 'joint:<lambda>', got {loss!r}")
    if isinstance(tau, bool) or not isinstance(tau, int) or tau < 1:
        raise ValueError(f"tau must be an integer >= 1, got {tau!r}")
    if isinstance(max_epochs, bool) or not isinstance(max_epochs, int) or max_epochs < 1:
        raise ValueError(f"max_epochs must be an integer >= 1, got {max_epochs!r}")
    if isinstance(patience, bool) or not isinstance(patience, int) or patience < 1:
        raise ValueError(f"patience must be an integer >= 1, got {patience!r}")
    if (
        isinstance(eta, bool)
        or not isinstance(eta, (int, float))
        or not math.isfinite(eta)
        or eta <= 0.0
    ):
        raise ValueError(f"eta must be a finite float > 0, got {eta!r}")
    eta_f = float(eta)

    param_list = list(params)
    if len(param_list) == 0:
        raise ValueError("params must be non-empty")

    _validate_seqdata(train, require_non_empty=True)
    _validate_seqdata(val, require_non_empty=True)

    for idx, p in enumerate(param_list):
        if not isinstance(p, torch.Tensor):
            raise TypeError(
                f"params[{idx}] must be a torch.Tensor, got {type(p).__name__}"
            )
        if p.dtype != torch.float64:
            raise TypeError(
                f"params[{idx}] must have dtype torch.float64, got {p.dtype}"
            )

    if loss == "L1" and hasattr(model, "regime_head") and not model.regime_head:
        raise ValueError("Cannot train loss='L1' on a model without a regime head")

    T_train = len(train)
    n_win = (T_train + tau - 1) // tau
    windows = [
        train.window(i * tau, min((i + 1) * tau, T_train))
        for i in range(n_win)
    ]

    active_ids = {id(p) for p in param_list}
    orig_req_grad = {name: p.requires_grad for name, p in model.named_parameters()}

    for _, p in model.named_parameters():
        p.requires_grad_(id(p) in active_ids)

    frozen_before = {
        name: p.detach().clone()
        for name, p in model.named_parameters()
        if id(p) not in active_ids
    }
    init_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    optimizer = torch.optim.Adam(param_list, lr=eta_f, betas=(0.9, 0.999), eps=1e-8)

    n_h = int(model.n_h)
    device = train.x.device

    best_state = {k: v.detach().clone() for k, v in init_state.items()}
    best_val = math.inf
    best_epoch = 0
    no_improve = 0
    history_train: list[float] = []
    history_val: list[float] = []

    try:
        for epoch in range(1, max_epochs + 1):
            h = torch.zeros(n_h, dtype=torch.float64, device=device)
            wsum = 0.0

            for win in windows:
                model.zero_grad()
                optimizer.zero_grad()
                L_w, h_end = _compute_window_loss(model, win, h, loss)
                loss_item = float(L_w.item())
                wsum += len(win) * loss_item
                if math.isfinite(loss_item):
                    L_w.backward()
                    optimizer.step()
                h = h_end.detach()

            ep_tr = float(wsum / T_train)
            ep_va = _evaluate_stage_loss(model, loss, train, val)

            history_train.append(ep_tr)
            history_val.append(ep_va)

            if math.isfinite(ep_va) and ep_va < best_val:
                best_val = float(ep_va)
                best_epoch = epoch
                best_state = {
                    k: v.detach().clone() for k, v in model.state_dict().items()
                }
                no_improve = 0
            else:
                no_improve += 1

            if no_improve >= patience:
                break

        frozen_identical = all(
            torch.equal(p.detach(), frozen_before[name])
            for name, p in model.named_parameters()
            if name in frozen_before
        )
        assert frozen_identical, "Frozen parameters changed during train_stage"

        if best_epoch > 0 and math.isfinite(best_val):
            status = "ok"
            final_state = {k: v.detach().clone() for k, v in best_state.items()}
        else:
            status = "nonfinite"
            final_state = {k: v.detach().clone() for k, v in init_state.items()}
            best_val = math.inf
            best_epoch = 0

        model.load_state_dict(final_state)

        return StageResult(
            state={k: v.detach().clone() for k, v in final_state.items()},
            best_epoch=best_epoch,
            best_val=best_val,
            history_train=history_train,
            history_val=history_val,
            epochs_run=len(history_val),
            status=status,
            frozen_identical=frozen_identical,
        )
    finally:
        for name, p in model.named_parameters():
            p.requires_grad_(orig_req_grad[name])


from regrnn.two_stage import (  # noqa: E402
    grid_configs,
    run_grid,
    set_determinism,
    train_regime_aware,
    train_vanilla,
)

__all__ = [
    "SeqData",
    "StageResult",
    "TrainResult",
    "WindowLoss",
    "evaluate_stage",
    "grid_configs",
    "regime_window_loss",
    "return_window_loss",
    "run_grid",
    "set_determinism",
    "train_regime_aware",
    "train_stage",
    "train_vanilla",
]

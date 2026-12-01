"""Tests for the modules added after the pipeline stopped: joint stage 2, baselines, evaluation."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from regrnn import baselines as bl
from regrnn import evaluate as ev
from regrnn.joint import train_stage1, train_stage2
from regrnn.model import loss_regime, loss_return
from regrnn.train import SeqData, _compute_window_loss

torch.set_default_dtype(torch.float64)


def toy(T, seed=0, K=2, d=4):
    rng = np.random.default_rng(seed)
    t = lambda a, dt=torch.float64: torch.as_tensor(a, dtype=dt)
    return SeqData(t(rng.normal(size=(T, d))), t(rng.dirichlet(np.ones(K), T)), t(rng.dirichlet(np.ones(K), T)),
                   t(rng.integers(0, K, T), torch.int64), t(rng.normal(size=T)))


# ------------------------------------------------------------------ joint stage 2
def test_joint_loss_equals_L2_plus_lambda_L1():
    tr = toy(30)
    model, _ = train_stage1(tr, toy(10, 1), K=2, n_h=3, tau=8, eta=1e-2, seed=0, max_epochs=2)
    h0 = torch.zeros(3)
    joint, _ = _compute_window_loss(model, tr, h0, "joint:0.7")
    out = model(tr.x, tr.xi_filt, tr.xi_pred, h0)
    direct = loss_return(out, tr.y_next) + 0.7 * loss_regime(out, tr.k_next)
    assert abs(joint.item() - direct.item()) < 1e-12


def test_joint_stage2_freezes_regime_head_and_moves_cells():
    tr, va = toy(60), toy(20, 1)
    m1, _ = train_stage1(tr, va, K=2, n_h=3, tau=8, eta=1e-2, seed=0, max_epochs=3)
    m2, _ = train_stage2(m1, tr, va, tau=8, eta=1e-2, lam=1.0, max_epochs=3, mode="joint")
    for k in ("W_r", "b_r"):
        assert torch.equal(getattr(m1, k), getattr(m2, k))
    for k in ("W_hh", "W_xh", "b", "w_y", "c"):
        assert not torch.equal(getattr(m1, k), getattr(m2, k))


def test_head_only_stage2_freezes_cells():
    tr, va = toy(60), toy(20, 1)
    m1, _ = train_stage1(tr, va, K=2, n_h=3, tau=8, eta=1e-2, seed=0, max_epochs=3)
    m2, _ = train_stage2(m1, tr, va, tau=8, eta=1e-2, lam=0.0, max_epochs=3, mode="head_only")
    for k in ("W_hh", "W_xh", "b", "W_r", "b_r"):
        assert torch.equal(getattr(m1, k), getattr(m2, k))


def test_stage2_is_deterministic():
    tr, va = toy(60), toy(20, 1)
    runs = []
    for _ in range(2):
        m1, _ = train_stage1(tr, va, K=2, n_h=3, tau=8, eta=1e-2, seed=4, max_epochs=3)
        m2, r2 = train_stage2(m1, tr, va, tau=8, eta=1e-2, lam=0.1, max_epochs=3)
        runs.append((m2.state_dict(), r2.history_val))
    assert runs[0][1] == runs[1][1]
    assert all(torch.equal(runs[0][0][k], runs[1][0][k]) for k in runs[0][0])


# ------------------------------------------------------------------ evaluation
def test_regime_metrics_perfect_and_known_values():
    k = np.array([0, 1, 1, 0])
    perfect = np.eye(2)[k]
    m = ev.regime_metrics(perfect, k, np.array([0, 0, 1, 0]))
    assert m["brier"] == 0 and m["accuracy"] == 1 and m["n_switch"] == 1
    p = np.full((4, 2), 0.5)
    assert np.isclose(ev.regime_log_loss(p, k).mean(), np.log(2))


def test_return_metrics_fixture():
    y, f = np.array([1.0, -1.0, 2.0]), np.array([0.0, 0.0, 1.0])
    m = ev.return_metrics(y, f)
    assert np.isclose(m["rmse"], np.sqrt(1.0)) and np.isclose(m["mae"], 1.0)


def test_dm_hand_value_h1():
    a, b = np.array([1.0, 2.0, 3.0, 4.0]), np.array([1.5, 1.5, 2.5, 2.5])
    d = a - b
    T = 4
    dm = d.mean() / np.sqrt(np.var(d) / T)
    hln = dm * np.sqrt((T + 1 - 2) / T)
    assert np.isclose(ev.diebold_mariano(a, b)["stat"], hln)


def test_dm_size_under_equal_forecasts():
    rng = np.random.default_rng(1)
    rejections = 0
    for _ in range(200):
        y = rng.normal(size=300)
        e1, e2 = y - rng.normal(0, 0.3, 300), y - rng.normal(0, 0.3, 300)
        rejections += ev.diebold_mariano(e1 ** 2, e2 ** 2)["p_value"] < 0.05
    assert rejections / 200 <= 0.10


def test_mixture_log_score_integrates_to_one():
    grid = np.linspace(-20, 20, 40001)
    pi = np.array([[0.3, 0.7]])
    dens = np.exp(ev.mixture_log_score(grid, np.repeat(pi, len(grid), 0), np.repeat([[0.5, -1.0]], len(grid), 0),
                                       np.array([1.0, 4.0])))
    assert abs(np.trapezoid(dens, grid) - 1) < 1e-6


# ------------------------------------------------------------------ baselines
def test_arma11_recovers_coefficients_and_is_causal():
    rng = np.random.default_rng(0)
    e = rng.normal(size=5001)
    x = np.zeros(5001)
    for t in range(1, 5001):
        x[t] = 0.6 * x[t - 1] + e[t] + 0.3 * e[t - 1]
    from statsmodels.tsa.arima.model import ARIMA
    fit = ARIMA(x, order=(1, 0, 1), trend="c").fit()
    assert abs(fit.params[1] - 0.6) < 3 * fit.bse[1] and abs(fit.params[2] - 0.3) < 3 * fit.bse[2]
    rows = np.arange(5000)
    f1 = bl._one_step(x, 3001, (1, 1))
    x2 = x.copy()
    x2[4001:] = 99.0
    f2 = bl._one_step(x2, 3001, (1, 1))
    assert np.allclose(f1[:4000], f2[:4000])                  # forecasts at t <= 3999 ignore later data
    assert len(f1) == len(rows)


def test_regime_baselines_shapes_and_rows():
    xi = np.array([[0.9, 0.1], [0.2, 0.8], [0.6, 0.4]])
    p = bl.persistence_forecast(xi)
    assert np.allclose(p.sum(1), 1) and p[1, 1] == pytest.approx(0.999)
    c = bl.chain_forecast(xi, np.array([0, 0, 1, 1, 0]), 2)
    assert np.allclose(c.sum(1), 1)
    rng = np.random.default_rng(0)
    x = rng.normal(size=(400, 2))
    k = (x[:, 0] > 0).astype(int)
    lg = bl.logistic_forecast(x, k, np.arange(300), 2)
    assert np.mean(lg[300:].argmax(1) == k[300:]) > 0.9


# ------------------------------------------------------------------ goal 1 day counts and lags
def test_wrong_days_and_switch_lags():
    k = np.array([0, 0, 0, 2, 2, 2, 2, 0, 0, 1, 1, 0])
    p = np.array([0, 0, 0, 0, 0, 2, 2, 2, 0, 0, 0, 0])
    w = ev.wrong_days(p, k, 3)
    assert w["wrong"] == 5 and w["wrong_in_regime2"] == 2 and w["wrong_in_regime1"] == 2
    eps = ev.switch_lags(p, k)
    assert [(e["regime"], e["lag"], e["length"]) for e in eps] == [(2, 2, 4), (0, 1, 2), (1, None, 2), (0, 0, 1)]
    s = ev.lag_summary(eps)
    assert s["missed"] == 1 and s["mean_lag"] == pytest.approx(1.0) and s["caught_by_day1"] == 2

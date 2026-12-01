"""Print and verify M3 acceptance criteria AC1-AC5 on seeded synthetic arrays."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.integrate import quad
import torch

from regrnn.model import (
    RegimeRNN,
    align_next_step,
    build_inputs,
    fit_residual_variances,
    log_density,
    loss_regime,
    loss_return,
    tbptt_grads,
)
from regrnn.reference import numpy_elman, numpy_heads

torch.use_deterministic_algorithms(True)


def _random_row_stochastic(rng: np.random.Generator, K: int) -> np.ndarray:
    """Draw a random K x K row-stochastic transition matrix from Dirichlet rows."""
    return rng.dirichlet(np.ones(K, dtype=np.float64), size=K).astype(np.float64)


def _make_synthetic_aligned(
    rng: np.random.Generator,
    T: int,
    K: int,
    *,
    one_hot_beliefs: bool = False,
    n_exog: int = 0,
) -> dict[str, np.ndarray]:
    """Generate N+1 = T+1 synthetic observations and align them to T next-step rows."""
    N_plus_1 = T + 1
    r = rng.normal(loc=0.1, scale=1.5, size=N_plus_1).astype(np.float64)
    k = rng.integers(0, K, size=N_plus_1, dtype=np.int64)
    P = _random_row_stochastic(rng, K)
    if one_hot_beliefs:
        xi_filt = np.eye(K, dtype=np.float64)[k]
    else:
        xi_filt = rng.dirichlet(np.ones(K, dtype=np.float64), size=N_plus_1).astype(np.float64)
    exog = (
        rng.normal(loc=-0.5, scale=2.0, size=(N_plus_1, n_exog)).astype(np.float64)
        if n_exog > 0
        else None
    )
    return align_next_step(r, xi_filt, P, k, exog=exog)


def check_ac1(seed: int = 0) -> dict[str, Any]:
    """Verify input standardisation and K=1 Elman RNN agreement (T=50, n_h=8).

    Returns:
        Dict of measured diagnostics and errors for AC1.
    """
    rng = np.random.default_rng(seed)
    T = 50
    n_h = 8
    K_std = 3
    n_exog = 2

    # Part A: Standardisation check with K=3 beliefs and 2 exog columns, train split = first 30 rows
    aligned_std = _make_synthetic_aligned(rng, T=T, K=K_std, one_hot_beliefs=False, n_exog=n_exog)
    train_mask = np.zeros(T, dtype=np.bool_)
    train_mask[:30] = True

    x_std, stats = build_inputs(
        aligned_std["r_t"],
        aligned_std["xi_filt"],
        train_mask,
        exog=aligned_std["exog"],
    )
    cols = stats["cols"]
    prob_cols = list(range(2, 2 + K_std))

    train_mean_err = float(np.max(np.abs(np.mean(x_std[train_mask][:, cols], axis=0))))
    train_std_err = float(np.max(np.abs(np.std(x_std[train_mask][:, cols], axis=0, ddof=0) - 1.0)))
    prob_unchanged_err = float(np.max(np.abs(x_std[:, prob_cols] - aligned_std["xi_filt"])))

    # Verify non-train rows do NOT affect standardisation stats
    r_mod = aligned_std["r_t"].copy()
    r_mod[~train_mask] = 1e6
    _, stats_mod = build_inputs(
        r_mod,
        aligned_std["xi_filt"],
        train_mask,
        exog=aligned_std["exog"],
    )
    no_leakage = bool(
        np.array_equal(stats["mean"], stats_mod["mean"])
        and np.array_equal(stats["std"], stats_mod["std"])
    )

    # Part B: K=1, regime_head=False vs pure numpy Elman RNN
    aligned_k1 = _make_synthetic_aligned(rng, T=T, K=1, one_hot_beliefs=True, n_exog=1)
    train_mask_k1 = np.zeros(T, dtype=np.bool_)
    train_mask_k1[:35] = True
    x_k1, _ = build_inputs(
        aligned_k1["r_t"],
        aligned_k1["xi_filt"],
        train_mask_k1,
        exog=aligned_k1["exog"],
    )
    d_in = x_k1.shape[1]

    model = RegimeRNN(d_in=d_in, n_h=n_h, K=1, regime_head=False, seed=seed)
    x_t = torch.tensor(x_k1, dtype=torch.float64)
    xi_f_t = torch.tensor(aligned_k1["xi_filt"], dtype=torch.float64)
    xi_p_t = torch.tensor(aligned_k1["xi_pred"], dtype=torch.float64)

    with torch.no_grad():
        out = model(x_t, xi_f_t, xi_p_t)

    h_torch = out["h"].numpy()
    h_np = numpy_elman(
        x_k1,
        model.W_hh.detach().numpy()[0],
        model.W_xh.detach().numpy()[0],
        model.b.detach().numpy()[0],
        h0=0.0,
    )
    elman_max_diff = float(np.max(np.abs(h_torch - h_np)))
    pi_is_one = bool(np.all(out["pi"].numpy() == 1.0))
    yhat_eq_mu0 = bool(np.array_equal(out["yhat"].numpy(), out["mu"].numpy()[:, 0]))
    no_regime_params = (not hasattr(model, "W_r")) and (not hasattr(model, "b_r"))

    passed = (
        train_mean_err <= 1e-12
        and train_std_err <= 1e-12
        and prob_unchanged_err == 0.0
        and no_leakage
        and elman_max_diff <= 1e-12
        and pi_is_one
        and yhat_eq_mu0
        and no_regime_params
    )

    return {
        "train_mean_err": train_mean_err,
        "train_std_err": train_std_err,
        "prob_unchanged_err": prob_unchanged_err,
        "no_leakage": no_leakage,
        "elman_max_diff": elman_max_diff,
        "pi_is_one": pi_is_one,
        "yhat_eq_mu0": yhat_eq_mu0,
        "no_regime_params": no_regime_params,
        "passed": passed,
    }


def check_ac2(seed: int = 0) -> dict[str, Any]:
    """Verify zero-head pi==xi_pred, one-hot h==h_cand[argmax], and Xavier init (K=3, T=50).

    Returns:
        Dict of measured diagnostics and errors for AC2.
    """
    rng = np.random.default_rng(seed)
    T = 50
    K = 3
    n_h = 6

    # Dirichlet beliefs for zero-head pi == xi_pred
    aligned_dir = _make_synthetic_aligned(rng, T=T, K=K, one_hot_beliefs=False)
    train_mask = np.ones(T, dtype=np.bool_)
    x_dir, _ = build_inputs(aligned_dir["r_t"], aligned_dir["xi_filt"], train_mask)
    d_in = x_dir.shape[1]

    model = RegimeRNN(d_in=d_in, n_h=n_h, K=K, regime_head=True, seed=seed)
    model_same = RegimeRNN(d_in=d_in, n_h=n_h, K=K, regime_head=True, seed=seed)

    with torch.no_grad():
        out_dir = model(
            torch.tensor(x_dir, dtype=torch.float64),
            torch.tensor(aligned_dir["xi_filt"], dtype=torch.float64),
            torch.tensor(aligned_dir["xi_pred"], dtype=torch.float64),
        )
    zero_head_pi_max_diff = float(np.max(np.abs(out_dir["pi"].numpy() - aligned_dir["xi_pred"])))

    # One-hot beliefs for h_t == h_t^(argmax)
    aligned_oh = _make_synthetic_aligned(rng, T=T, K=K, one_hot_beliefs=True)
    x_oh, _ = build_inputs(aligned_oh["r_t"], aligned_oh["xi_filt"], train_mask)
    with torch.no_grad():
        out_oh = model(
            torch.tensor(x_oh, dtype=torch.float64),
            torch.tensor(aligned_oh["xi_filt"], dtype=torch.float64),
            torch.tensor(aligned_oh["xi_pred"], dtype=torch.float64),
        )
    argmax_idx = np.argmax(aligned_oh["xi_filt"], axis=1)
    h_sel = out_oh["h_cand"].numpy()[np.arange(T), argmax_idx]
    onehot_cell_max_diff = float(np.max(np.abs(out_oh["h"].numpy() - h_sel)))

    # Xavier bounds & determinism & zero init checks
    a_hh = math.sqrt(6.0 / (n_h + n_h))
    a_xh = math.sqrt(6.0 / (d_in + n_h))
    a_wy = math.sqrt(6.0 / (n_h + 1))

    W_hh_np = model.W_hh.detach().numpy()
    W_xh_np = model.W_xh.detach().numpy()
    w_y_np = model.w_y.detach().numpy()

    xavier_bounds_ok = bool(
        np.all(np.abs(W_hh_np) <= a_hh)
        and np.all(np.abs(W_xh_np) <= a_xh)
        and np.all(np.abs(w_y_np) <= a_wy)
    )
    zero_init_ok = bool(
        np.all(model.b.detach().numpy() == 0.0)
        and np.all(model.c.detach().numpy() == 0.0)
        and np.all(model.W_r.detach().numpy() == 0.0)
        and np.all(model.b_r.detach().numpy() == 0.0)
    )
    deterministic_init = all(
        torch.equal(p1, p2)
        for p1, p2 in zip(model.parameters(), model_same.parameters())
    )

    passed = (
        zero_head_pi_max_diff <= 1e-14
        and onehot_cell_max_diff == 0.0
        and xavier_bounds_ok
        and zero_init_ok
        and deterministic_init
    )

    return {
        "zero_head_pi_max_diff": zero_head_pi_max_diff,
        "onehot_cell_max_diff": onehot_cell_max_diff,
        "xavier_bounds_ok": xavier_bounds_ok,
        "zero_init_ok": zero_init_ok,
        "deterministic_init": deterministic_init,
        "passed": passed,
    }


def check_ac3(seed: int = 0) -> dict[str, Any]:
    """Verify return head, variances, log density vs numpy, and quad integral (T=50).

    Returns:
        Dict of measured diagnostics and errors for AC3.
    """
    rng = np.random.default_rng(seed)
    T = 50
    K = 3
    n_h = 5

    aligned = _make_synthetic_aligned(rng, T=T, K=K, one_hot_beliefs=False)
    # Guarantee all K regimes appear in k_next for non-fallback test, and check fallback separately
    k_next = aligned["k_next"].copy()
    for j in range(K):
        k_next[j] = j

    train_mask = np.ones(T, dtype=np.bool_)
    x_np, _ = build_inputs(aligned["r_t"], aligned["xi_filt"], train_mask)
    d_in = x_np.shape[1]

    model = RegimeRNN(d_in=d_in, n_h=n_h, K=K, regime_head=True, seed=seed)
    # Populate non-zero regime head & return biases so all terms are exercised
    with torch.no_grad():
        model.W_r.copy_(torch.tensor(rng.normal(0.0, 0.3, size=(K, n_h)), dtype=torch.float64))
        model.b_r.copy_(torch.tensor(rng.normal(0.0, 0.2, size=(K,)), dtype=torch.float64))
        model.c.copy_(torch.tensor(rng.normal(0.0, 0.2, size=(K,)), dtype=torch.float64))

        out = model(
            torch.tensor(x_np, dtype=torch.float64),
            torch.tensor(aligned["xi_filt"], dtype=torch.float64),
            torch.tensor(aligned["xi_pred"], dtype=torch.float64),
        )
        L1_torch = float(loss_regime(out, torch.tensor(k_next, dtype=torch.int64)).item())
        L2_torch = float(loss_return(out, torch.tensor(aligned["r_next"], dtype=torch.float64)).item())

    h_np = out["h"].numpy()
    pi_torch = out["pi"].numpy()
    mu_torch = out["mu"].numpy()
    yhat_torch = out["yhat"].numpy()

    var, fallback = fit_residual_variances(mu_torch, yhat_torch, aligned["r_next"], k_next)
    logdens_torch = log_density(pi_torch, mu_torch, var, aligned["r_next"])

    pi_ref, yhat_ref, L1_ref, L2_ref, logdens_ref = numpy_heads(
        h=h_np,
        xi_pred=aligned["xi_pred"],
        W_r=model.W_r.detach().numpy(),
        b_r=model.b_r.detach().numpy(),
        w_y=model.w_y.detach().numpy(),
        c=model.c.detach().numpy(),
        var=var,
        r_next=aligned["r_next"],
        k_next=k_next,
    )

    pi_diff = float(np.max(np.abs(pi_torch - pi_ref)))
    yhat_diff = float(np.max(np.abs(yhat_torch - yhat_ref)))
    L1_diff = abs(L1_torch - L1_ref)
    L2_diff = abs(L2_torch - L2_ref)
    logdens_diff = float(np.max(np.abs(logdens_torch - logdens_ref)))

    # Integrate exp(log_density) over (-inf, inf) for t in {0, T//2, T-1}
    integral_errors: dict[int, float] = {}
    for t in (0, T // 2, T - 1):
        pi_row = pi_torch[t : t + 1]
        mu_row = mu_torch[t : t + 1]

        def _pdf(r_val: float, pi_r: np.ndarray = pi_row, mu_r: np.ndarray = mu_row) -> float:
            ld = log_density(pi_r, mu_r, var, np.array([r_val], dtype=np.float64))[0]
            return float(np.exp(ld))

        val, _ = quad(_pdf, -np.inf, np.inf, epsabs=1e-11, epsrel=1e-11, limit=200)
        integral_errors[t] = abs(val - 1.0)

    max_integral_err = max(integral_errors.values())

    # Also verify fallback behaviour when regime K-1 is absent
    k_missing = np.where(k_next == K - 1, 0, k_next)
    var_fb, fb_list = fit_residual_variances(mu_torch, yhat_torch, aligned["r_next"], k_missing)
    pooled_mse = float(np.mean((aligned["r_next"] - yhat_torch) ** 2))
    fallback_ok = fb_list == [K - 1] and abs(var_fb[K - 1] - pooled_mse) <= 1e-14

    passed = (
        pi_diff <= 1e-12
        and yhat_diff <= 1e-12
        and L1_diff <= 1e-12
        and L2_diff <= 1e-12
        and logdens_diff <= 1e-12
        and max_integral_err <= 1e-8
        and len(fallback) == 0
        and fallback_ok
    )

    return {
        "pi_diff": pi_diff,
        "yhat_diff": yhat_diff,
        "L1_diff": L1_diff,
        "L2_diff": L2_diff,
        "logdens_diff": logdens_diff,
        "integral_errors": integral_errors,
        "max_integral_err": max_integral_err,
        "fallback_ok": fallback_ok,
        "passed": passed,
    }


def check_ac4(seed: int = 0) -> dict[str, Any]:
    """Verify autograd vs central finite differences (eps=1e-6) for L1 and L2 (T=12, n_h=3, K=3).

    Returns:
        Dict of per-parameter relative and zero-gradient absolute errors for AC4.
    """
    rng = np.random.default_rng(seed)
    T = 12
    n_h = 3
    K = 3
    eps = 1e-6

    aligned = _make_synthetic_aligned(rng, T=T, K=K, one_hot_beliefs=False)
    train_mask = np.ones(T, dtype=np.bool_)
    x_np, _ = build_inputs(aligned["r_t"], aligned["xi_filt"], train_mask)
    d_in = x_np.shape[1]

    model = RegimeRNN(d_in=d_in, n_h=n_h, K=K, regime_head=True, seed=seed)
    # Non-zero W_r, b_r, b, c so all active paths have non-trivial gradients
    with torch.no_grad():
        model.W_r.copy_(torch.tensor(rng.normal(0.0, 0.2, size=(K, n_h)), dtype=torch.float64))
        model.b_r.copy_(torch.tensor(rng.normal(0.0, 0.1, size=(K,)), dtype=torch.float64))
        model.b.copy_(torch.tensor(rng.normal(0.0, 0.1, size=(K, n_h)), dtype=torch.float64))
        model.c.copy_(torch.tensor(rng.normal(0.0, 0.1, size=(K,)), dtype=torch.float64))

    x_t = torch.tensor(x_np, dtype=torch.float64)
    xi_f_t = torch.tensor(aligned["xi_filt"], dtype=torch.float64)
    xi_p_t = torch.tensor(aligned["xi_pred"], dtype=torch.float64)
    k_t = torch.tensor(aligned["k_next"], dtype=torch.int64)
    r_t = torch.tensor(aligned["r_next"], dtype=torch.float64)

    results: dict[str, dict[str, dict[str, float | bool]]] = {}
    all_passed = True

    for loss_name in ("L1", "L2"):
        def _eval_loss(name: str = loss_name) -> torch.Tensor:
            out = model(x_t, xi_f_t, xi_p_t)
            return loss_regime(out, k_t) if name == "L1" else loss_return(out, r_t)

        params = list(model.named_parameters())
        loss_val = _eval_loss()
        ad_grads_raw = torch.autograd.grad(
            loss_val,
            [p for _, p in params],
            allow_unused=True,
        )
        ad_grads = {
            name: (torch.zeros_like(p) if g is None else g.detach().clone())
            for (name, p), g in zip(params, ad_grads_raw)
        }

        loss_res: dict[str, dict[str, float | bool]] = {}
        for name, param in params:
            g_ad = ad_grads[name].numpy()
            g_fd = np.zeros_like(g_ad)
            flat = param.data.view(-1)
            for idx in range(flat.numel()):
                orig = float(flat[idx].item())
                with torch.no_grad():
                    flat[idx] = orig + eps
                    l_plus = float(_eval_loss().item())
                    flat[idx] = orig - eps
                    l_minus = float(_eval_loss().item())
                    flat[idx] = orig
                g_fd.reshape(-1)[idx] = (l_plus - l_minus) / (2.0 * eps)

            diff_norm = float(np.linalg.norm(g_ad - g_fd))
            fd_norm = float(np.linalg.norm(g_fd))
            ad_norm = float(np.linalg.norm(g_ad))
            rel_err = diff_norm / max(fd_norm, 1e-12)
            max_abs = float(np.max(np.abs(g_ad - g_fd)))

            is_zero_grad = ad_norm == 0.0 and fd_norm <= 1e-10
            if is_zero_grad:
                ok = max_abs <= 1e-10
            else:
                ok = rel_err < 1e-5
            all_passed = all_passed and ok

            loss_res[name] = {
                "rel_err": rel_err,
                "max_abs": max_abs,
                "ad_norm": ad_norm,
                "fd_norm": fd_norm,
                "is_zero": is_zero_grad,
                "passed": ok,
            }
        results[loss_name] = loss_res

    return {"losses": results, "passed": all_passed}


def check_ac5(seed: int = 0) -> dict[str, Any]:
    """Verify TBPTT truncation (T=32, tau=8) and full BPTT equivalence (tau=40).

    Returns:
        Dict of truncation max-abs errors and full-BPTT diff for AC5.
    """
    rng = np.random.default_rng(seed)
    T = 32
    tau_trunc = 8
    tau_full = 40
    K = 3
    n_h = 4

    aligned = _make_synthetic_aligned(rng, T=T, K=K, one_hot_beliefs=False)
    train_mask = np.ones(T, dtype=np.bool_)
    x_np, _ = build_inputs(aligned["r_t"], aligned["xi_filt"], train_mask)
    d_in = x_np.shape[1]

    model = RegimeRNN(d_in=d_in, n_h=n_h, K=K, regime_head=True, seed=seed)
    with torch.no_grad():
        model.W_r.copy_(torch.tensor(rng.normal(0.0, 0.25, size=(K, n_h)), dtype=torch.float64))
        model.b_r.copy_(torch.tensor(rng.normal(0.0, 0.1, size=(K,)), dtype=torch.float64))

    x_t = torch.tensor(x_np, dtype=torch.float64)
    xi_f_t = torch.tensor(aligned["xi_filt"], dtype=torch.float64)
    xi_p_t = torch.tensor(aligned["xi_pred"], dtype=torch.float64)
    k_t = torch.tensor(aligned["k_next"], dtype=torch.int64)
    r_t = torch.tensor(aligned["r_next"], dtype=torch.float64)

    trunc_max_before: dict[str, float] = {}
    trunc_max_after: dict[str, float] = {}
    full_bptt_max_diff: dict[str, float] = {}
    all_passed = True

    for loss_name in ("L1", "L2"):
        # Truncated TBPTT with tau=8
        _, dx_windows = tbptt_grads(
            model, x_t, xi_f_t, xi_p_t, k_t, r_t, tau=tau_trunc, loss=loss_name
        )
        max_before = 0.0
        max_after = 0.0
        for w_idx, dx in enumerate(dx_windows):
            start = w_idx * tau_trunc
            end = min((w_idx + 1) * tau_trunc, T)
            if start > 0:
                max_before = max(max_before, float(torch.max(torch.abs(dx[:start])).item()))
            if end < T:
                max_after = max(max_after, float(torch.max(torch.abs(dx[end:])).item()))
        trunc_max_before[loss_name] = max_before
        trunc_max_after[loss_name] = max_after

        # Full BPTT via tau=40 >= T compared to direct single-pass autograd
        tbptt_param_grads, _ = tbptt_grads(
            model, x_t, xi_f_t, xi_p_t, k_t, r_t, tau=tau_full, loss=loss_name
        )
        assert len(tbptt_param_grads) == 1
        out_full = model(x_t, xi_f_t, xi_p_t)
        loss_full = loss_regime(out_full, k_t) if loss_name == "L1" else loss_return(out_full, r_t)
        named_params = list(model.named_parameters())
        raw_full_grads = torch.autograd.grad(
            loss_full,
            [p for _, p in named_params],
            allow_unused=True,
        )
        max_param_diff = 0.0
        for (pname, p), g_full in zip(named_params, raw_full_grads):
            g_ref = torch.zeros_like(p) if g_full is None else g_full.detach()
            diff = float(torch.max(torch.abs(tbptt_param_grads[0][pname] - g_ref)).item())
            max_param_diff = max(max_param_diff, diff)
        full_bptt_max_diff[loss_name] = max_param_diff

        ok = max_before == 0.0 and max_after == 0.0 and max_param_diff <= 1e-12
        all_passed = all_passed and ok

    return {
        "trunc_max_before": trunc_max_before,
        "trunc_max_after": trunc_max_after,
        "full_bptt_max_diff": full_bptt_max_diff,
        "passed": all_passed,
    }


def main() -> None:
    """Run AC1-AC5 with seed=0 and print all quantities and pass/fail summaries."""
    seed = 0
    print(f"=== M3 RegimeRNN Diagnostics (seed={seed}) ===")

    r1 = check_ac1(seed=seed)
    print("\n[AC1] Inputs & K=1 Elman RNN (T=50, n_h=8):")
    print(
        f"  train_mean_err={r1['train_mean_err']:.3e}, train_std_err={r1['train_std_err']:.3e}, "
        f"prob_unchanged_err={r1['prob_unchanged_err']:.3e}, no_leakage={r1['no_leakage']}"
    )
    print(
        f"  elman_max_diff={r1['elman_max_diff']:.3e} (<=1e-12), "
        f"pi_is_one={r1['pi_is_one']}, yhat_eq_mu0={r1['yhat_eq_mu0']}, "
        f"no_regime_params={r1['no_regime_params']} -> {'PASS' if r1['passed'] else 'FAIL'}"
    )

    r2 = check_ac2(seed=seed)
    print("\n[AC2] Zero-head pi==xi_pred, one-hot selection, Xavier init (K=3, T=50):")
    print(
        f"  zero_head_pi_max_diff={r2['zero_head_pi_max_diff']:.3e} (<=1e-14), "
        f"onehot_cell_max_diff={r2['onehot_cell_max_diff']:.3e} (==0)"
    )
    print(
        f"  xavier_bounds_ok={r2['xavier_bounds_ok']}, zero_init_ok={r2['zero_init_ok']}, "
        f"deterministic_init={r2['deterministic_init']} -> {'PASS' if r2['passed'] else 'FAIL'}"
    )

    r3 = check_ac3(seed=seed)
    print("\n[AC3] Return head, variances, log density vs numpy, and quad integral (T=50):")
    print(
        f"  pi_diff={r3['pi_diff']:.3e}, yhat_diff={r3['yhat_diff']:.3e}, "
        f"L1_diff={r3['L1_diff']:.3e}, L2_diff={r3['L2_diff']:.3e}, "
        f"logdens_diff={r3['logdens_diff']:.3e} (<=1e-12)"
    )
    print(
        f"  integral_errors={r3['integral_errors']}, max_integral_err={r3['max_integral_err']:.3e} (<=1e-8), "
        f"fallback_ok={r3['fallback_ok']} -> {'PASS' if r3['passed'] else 'FAIL'}"
    )

    r4 = check_ac4(seed=seed)
    print("\n[AC4] Autograd vs central finite differences (T=12, n_h=3, K=3, eps=1e-6):")
    for loss_name, pmap in r4["losses"].items():
        print(f"  Loss {loss_name}:")
        for pname, info in pmap.items():
            tag = "ZERO" if info["is_zero"] else "ACTIVE"
            print(
                f"    {pname:5s} [{tag:6s}]: rel_err={info['rel_err']:.3e}, "
                f"max_abs={info['max_abs']:.3e} -> {'PASS' if info['passed'] else 'FAIL'}"
            )
    print(f"  AC4 overall -> {'PASS' if r4['passed'] else 'FAIL'}")

    r5 = check_ac5(seed=seed)
    print("\n[AC5] TBPTT truncation (T=32, tau=8) and full BPTT (tau=40):")
    for loss_name in ("L1", "L2"):
        print(
            f"  Loss {loss_name}: max|dx[:start]|={r5['trunc_max_before'][loss_name]:.3e} (==0), "
            f"max|dx[end:]|={r5['trunc_max_after'][loss_name]:.3e} (==0), "
            f"full_bptt_diff={r5['full_bptt_max_diff'][loss_name]:.3e} (<=1e-12)"
        )
    print(f"  AC5 overall -> {'PASS' if r5['passed'] else 'FAIL'}")

    overall = r1["passed"] and r2["passed"] and r3["passed"] and r4["passed"] and r5["passed"]
    print(f"\nOVERALL: {'ALL CHECKS PASSED' if overall else 'SOME CHECKS FAILED'}")


if __name__ == "__main__":
    main()

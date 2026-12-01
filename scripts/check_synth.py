"""CLI diagnostic script verifying M2 acceptance criteria on S1, S2, and S3."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

import numpy as np

from regrnn.synth import (
    AR_S2_REGIME1,
    AR_S2_REGIME2,
    DEFAULT_A_S3,
    PERIODS_S3,
    PSI_S2,
    PSI_S3,
    VAR_S1,
    VAR_S2,
    VAR_S3,
    generate,
    inverted_noise_s1,
    regime_ols,
    spell_periodogram,
    transition_counts,
)


def _check_transition_z(
    label: str,
    psi_true: np.ndarray,
    counts: np.ndarray,
    psi_hat: np.ndarray,
    se: np.ndarray,
    z_max: float = 4.0,
) -> bool:
    """Print transition matrix estimates, SEs, z-scores, and check |z| <= z_max."""
    z = (psi_hat - psi_true) / se
    max_abs_z = float(np.max(np.abs(z)))
    ok = bool(np.all(np.isfinite(z)) and max_abs_z <= z_max)
    print(f"  {label} transition counts:\n    {counts[0].tolist()} | {counts[1].tolist()}")
    for i in range(2):
        for j in range(2):
            print(
                f"    Psi[{i+1},{j+1}]: true={psi_true[i, j]:.6f}, "
                f"hat={psi_hat[i, j]:.6f}, se={se[i, j]:.6e}, z={z[i, j]:+.2f}"
            )
    print(f"  {label} max |z| = {max_abs_z:.3f} (limit {z_max:.1f}) -> {'PASS' if ok else 'FAIL'}")
    return ok


def run_checks(seed: int = 0) -> bool:
    """Generate 5,000-step and 1,000,000-step S1-S3 and print all AC diagnostics.

    Prints determinism and split checks (AC1), S1 regime-pattern match, noise
    inversion residuals and variance (AC2), S2 1M transition frequencies/SEs and
    5k per-regime OLS coefficients/SEs/residual variances (AC3), S3 1M transition
    frequencies/SEs, modular phase-increment errors ``(theta[t+1] - theta[t]) mod 2*pi``
    checked to ``1e-12`` on both 5k and 1M series, and 5k noise variance (AC4),
    and S3 1M pooled spell periodogram peak periods (AC5).

    Returns:
        ``True`` if every acceptance check passes, ``False`` otherwise.
    """
    n_short = 5000
    n_long = 1_000_000
    all_ok = True

    print(f"=== M2 Synthetic Data Diagnostics (seed={seed}) ===")

    # ------------------------------------------------------------------
    # AC1: Generation, splits, determinism and seed sensitivity
    # ------------------------------------------------------------------
    print("\n[AC1] Determinism, seed sensitivity, shapes, and 60/20/20 splits:")
    s1_5k = generate("S1", n=n_short, seed=seed)
    s2_5k = generate("S2", n=n_short, seed=seed)
    s3_5k = generate("S3", n=n_short, seed=seed)

    ac1_ok = True
    for name, ds in (("S1", s1_5k), ("S2", s2_5k), ("S3", s3_5k)):
        ds_same = generate(name, n=n_short, seed=seed)
        ds_diff = generate(name, n=n_short, seed=seed + 1)

        identical = (
            np.array_equal(ds.x, ds_same.x)
            and np.array_equal(ds.s, ds_same.s)
            and np.array_equal(ds.eps, ds_same.eps)
            and np.array_equal(ds.inputs, ds_same.inputs)
            and np.array_equal(ds.y, ds_same.y)
            and (
                (ds.theta is None and ds_same.theta is None)
                or (
                    ds.theta is not None
                    and ds_same.theta is not None
                    and np.array_equal(ds.theta, ds_same.theta)
                )
            )
        )
        different = not np.array_equal(ds.x, ds_diff.x)
        split_ok = (
            ds.split["train"] == slice(0, 3000)
            and ds.split["val"] == slice(3000, 4000)
            and ds.split["test"] == slice(4000, 5000)
        )
        target_ok = (
            ds.x.shape == (n_short + 1,)
            and ds.s.shape == (n_short + 1,)
            and np.array_equal(ds.inputs, ds.x[:n_short])
            and np.array_equal(ds.y, ds.x[1 : n_short + 1])
        )
        ok_i = identical and different and split_ok and target_ok
        ac1_ok = ac1_ok and ok_i
        print(
            f"  {name}: identical_same_seed={identical}, diff_other_seed={different}, "
            f"split={ds.split}, shapes_ok={target_ok} -> {'PASS' if ok_i else 'FAIL'}"
        )
    all_ok = all_ok and ac1_ok

    # ------------------------------------------------------------------
    # AC2: S1 deterministic regime pattern, noise inversion, and variance
    # ------------------------------------------------------------------
    print("\n[AC2] S1 (5,000 steps) regime pattern, noise inversion, and variance:")
    t_idx = np.arange(n_short + 1, dtype=np.int64)
    expected_s1 = np.where((t_idx % 1000) < 500, 1, 2)
    s1_pattern_ok = bool(np.array_equal(s1_5k.s, expected_s1))
    s1_x0_ok = bool(s1_5k.x[0] == 0.0)
    inv_eps = inverted_noise_s1(s1_5k.x, s1_5k.s)
    inv_max_err = float(np.max(np.abs(inv_eps - s1_5k.eps)))
    inv_err_ok = inv_max_err <= 1e-12
    s1_var = float(np.var(inv_eps, ddof=1))
    s1_var_rel = abs(s1_var - VAR_S1) / VAR_S1
    s1_var_ok = s1_var_rel <= 0.06
    ac2_ok = s1_pattern_ok and s1_x0_ok and inv_err_ok and s1_var_ok
    all_ok = all_ok and ac2_ok
    print(f"  x_0 = {s1_5k.x[0]:.1f} (ok={s1_x0_ok}), regime_pattern_match = {s1_pattern_ok}")
    print(f"  max |inverted_eps - eps| = {inv_max_err:.3e} (limit 1e-12) -> {'PASS' if inv_err_ok else 'FAIL'}")
    print(
        f"  sample var = {s1_var:.6f} (true {VAR_S1:.6f}, rel_err={100.0 * s1_var_rel:.2f}%, limit 6%) "
        f"-> {'PASS' if s1_var_ok else 'FAIL'}"
    )

    # Also verify S1 at 1,000,000 steps as requested by the diagnostic script spec.
    s1_1m = generate("S1", n=n_long, seed=seed)
    t_long = np.arange(n_long + 1, dtype=np.int64)
    s1_1m_pattern_ok = bool(np.array_equal(s1_1m.s, np.where((t_long % 1000) < 500, 1, 2)))
    s1_1m_inv_err = float(np.max(np.abs(inverted_noise_s1(s1_1m.x, s1_1m.s) - s1_1m.eps)))
    s1_1m_var = float(np.var(s1_1m.eps, ddof=1))
    s1_1m_ok = s1_1m_pattern_ok and (s1_1m_inv_err <= 1e-12) and (abs(s1_1m_var - VAR_S1) / VAR_S1 <= 0.06)
    all_ok = all_ok and s1_1m_ok
    print(
        f"  S1 (1,000,000 steps): pattern_match={s1_1m_pattern_ok}, "
        f"max_inv_err={s1_1m_inv_err:.3e}, sample_var={s1_1m_var:.6f} "
        f"-> {'PASS' if s1_1m_ok else 'FAIL'}"
    )

    # ------------------------------------------------------------------
    # AC3: S2 1M transition frequencies and 5k per-regime OLS
    # ------------------------------------------------------------------
    print("\n[AC3] S2 (1,000,000-step transitions and 5,000-step per-regime OLS):")
    s2_1m = generate("S2", n=n_long, seed=seed)
    c_s2, psi_s2_hat, se_s2 = transition_counts(s2_1m.s)
    s2_trans_ok = _check_transition_z("S2 (1M)", PSI_S2, c_s2, psi_s2_hat, se_s2, z_max=4.0)
    print(f"  S2 max |x| (5k) = {float(np.max(np.abs(s2_5k.x))):.4f}, (1M) = {float(np.max(np.abs(s2_1m.x))):.4f}")

    ols_s2 = regime_ols(s2_5k.x, s2_5k.s, lags=3)
    s2_ols_ok = True
    true_ar = {1: AR_S2_REGIME1, 2: AR_S2_REGIME2}
    for j in (1, 2):
        coef, se, rvar = ols_s2[j]
        z_coef = (coef - true_ar[j]) / se
        coef_ok = bool(np.all(np.abs(z_coef) <= 3.0))
        rvar_rel = abs(rvar - VAR_S2) / VAR_S2
        rvar_ok = rvar_rel <= 0.10
        s2_ols_ok = s2_ols_ok and coef_ok and rvar_ok
        print(
            f"  Regime {j} OLS coef={np.round(coef, 5).tolist()}, "
            f"true={true_ar[j].tolist()}, se={np.round(se, 5).tolist()}, "
            f"z={np.round(z_coef, 2).tolist()} (limit 3.0) -> {'PASS' if coef_ok else 'FAIL'}"
        )
        print(
            f"  Regime {j} resid_var={rvar:.6f} (true {VAR_S2:.6f}, "
            f"rel_err={100.0 * rvar_rel:.2f}%, limit 10%) -> {'PASS' if rvar_ok else 'FAIL'}"
        )
    ac3_ok = s2_trans_ok and s2_ols_ok
    all_ok = all_ok and ac3_ok

    # ------------------------------------------------------------------
    # AC4: S3 1M transition frequencies, phase increments (5k & 1M), 5k noise var
    # ------------------------------------------------------------------
    print("\n[AC4] S3 (1,000,000-step transitions, phase increments, and 5,000-step noise variance):")
    s3_1m = generate("S3", n=n_long, seed=seed)
    c_s3, psi_s3_hat, se_s3 = transition_counts(s3_1m.s)
    s3_trans_ok = _check_transition_z("S3 (1M)", PSI_S3, c_s3, psi_s3_hat, se_s3, z_max=4.0)

    two_pi = 2.0 * np.pi
    phase_ok = True
    for tag, ds in (("5k", s3_5k), ("1M", s3_1m)):
        assert ds.theta is not None
        expected_inc = np.where(
            ds.s[1:] == 1,
            two_pi / PERIODS_S3[0],
            two_pi / PERIODS_S3[1],
        )
        mod_inc = np.mod(np.diff(ds.theta), two_pi)
        inc_err = float(np.max(np.abs(mod_inc - expected_inc)))
        inc_ok = inc_err <= 1e-12
        phase_ok = phase_ok and inc_ok
        print(
            f"  S3 ({tag}) max |mod(diff(theta), 2*pi) - 2*pi/P(s_{{t+1}})| = {inc_err:.3e} "
            f"(limit 1e-12) -> {'PASS' if inc_ok else 'FAIL'}"
        )

    assert s3_5k.theta is not None
    resid_s3 = s3_5k.x - DEFAULT_A_S3 * np.sin(s3_5k.theta)
    s3_var = float(np.var(resid_s3, ddof=1))
    s3_var_rel = abs(s3_var - VAR_S3) / VAR_S3
    s3_var_ok = s3_var_rel <= 0.06
    print(
        f"  S3 (5k) var(x - A*sin(theta)) = {s3_var:.6f} (true {VAR_S3:.6f}, "
        f"rel_err={100.0 * s3_var_rel:.2f}%, limit 6%) -> {'PASS' if s3_var_ok else 'FAIL'}"
    )
    ac4_ok = s3_trans_ok and phase_ok and s3_var_ok
    all_ok = all_ok and ac4_ok

    # ------------------------------------------------------------------
    # AC5: S3 1M pooled spell periodogram peak periods
    # ------------------------------------------------------------------
    print("\n[AC5] S3 (1,000,000 steps) pooled spell periodogram of noise-free A*sin(theta):")
    assert s3_1m.theta is not None
    clean_signal = DEFAULT_A_S3 * np.sin(s3_1m.theta)
    ac5_ok = True
    for reg, true_period in ((1, PERIODS_S3[0]), (2, PERIODS_S3[1])):
        f_grid, power, peak_period = spell_periodogram(
            clean_signal, s3_1m.s, regime=reg, min_len=400
        )
        df = float(f_grid[1] - f_grid[0])
        rel_err = abs(peak_period - true_period) / true_period
        reg_ok = (df <= 1e-5 + 1e-15) and (rel_err <= 0.05)
        ac5_ok = ac5_ok and reg_ok
        print(
            f"  Regime {reg}: peak_period={peak_period:.4f} (true {true_period:.1f}, "
            f"rel_err={100.0 * rel_err:.3f}%, limit 5%), df={df:.2e}, "
            f"max_power={float(np.max(power)):.3e} -> {'PASS' if reg_ok else 'FAIL'}"
        )
    all_ok = all_ok and ac5_ok

    print(f"\nOVERALL: {'ALL CHECKS PASSED' if all_ok else 'SOME CHECKS FAILED'}")
    return all_ok


def main(argv: Sequence[str] | None = None) -> int:
    """Parse ``--seed S`` (default ``0``), run ``run_checks``, and return exit code."""
    parser = argparse.ArgumentParser(
        description="Verify M2 synthetic datasets S1, S2, S3 against acceptance criteria."
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed passed to the synthetic generators (default: 0).",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)
    ok = run_checks(seed=args.seed)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

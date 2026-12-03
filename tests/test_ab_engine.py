"""Comprehensive pytest suite verifying statistical properties of ab_engine."""

from __future__ import annotations

import json
import py_compile
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

from src.ab_engine import (
    analyze_bayesian_ab,
    apply_cuped,
    benjamini_hochberg,
    compute_sequential_boundaries,
    holm_bonferroni,
    obrien_fleming_spending,
    pocock_spending,
    proportion_power,
    proportion_sample_size,
    simulate_bayesian_expected_loss_calibration,
    simulate_cuped_benchmark,
    simulate_peeking_vs_sequential,
    simulate_proportion_power,
    simulate_welch_power,
    welch_power,
    welch_sample_size,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# 1. Sample Size & Power Analysis
# ---------------------------------------------------------------------------


def test_proportion_power_matches_monte_carlo() -> None:
    spec = proportion_sample_size(p_control=0.10, mde=0.02, alpha=0.05, power=0.80)
    assert spec.achieved_power >= 0.80
    assert spec.total_sample_size == 2 * spec.sample_size_per_arm

    mc = simulate_proportion_power(
        p_control=0.10,
        p_treatment=0.12,
        n_per_arm=spec.sample_size_per_arm,
        alpha=0.05,
        n_simulations=5000,
        seed=101,
    )
    assert abs(mc["empirical_power"] - mc["analytical_power"]) < 0.02


def test_proportion_null_type_i_error_control() -> None:
    mc_null = simulate_proportion_power(
        p_control=0.10,
        p_treatment=0.10,
        n_per_arm=2000,
        alpha=0.05,
        n_simulations=4000,
        seed=102,
    )
    assert 0.04 <= mc_null["empirical_power"] <= 0.06


def test_welch_power_matches_monte_carlo() -> None:
    spec = welch_sample_size(delta=2.0, sd_control=10.0, sd_treatment=14.0, alpha=0.05, power=0.85)
    assert spec.achieved_power >= 0.85

    mc = simulate_welch_power(
        delta=2.0,
        sd_control=10.0,
        sd_treatment=14.0,
        n_per_arm=spec.sample_size_per_arm,
        alpha=0.05,
        n_simulations=5000,
        seed=103,
    )
    assert abs(mc["empirical_power"] - mc["analytical_power"]) < 0.02


def test_power_monotonicity_and_validation() -> None:
    n_small_mde = proportion_sample_size(0.10, mde=0.01, power=0.80).sample_size_per_arm
    n_large_mde = proportion_sample_size(0.10, mde=0.03, power=0.80).sample_size_per_arm
    assert n_small_mde > n_large_mde

    p_lo = welch_power(delta=1.0, sd_control=5.0, sd_treatment=5.0, n_per_arm=100)
    p_hi = welch_power(delta=1.0, sd_control=5.0, sd_treatment=5.0, n_per_arm=400)
    assert p_hi > p_lo

    with pytest.raises(ValueError):
        proportion_sample_size(0.10, mde=0.0)
    with pytest.raises(ValueError):
        welch_sample_size(delta=1.0, sd_control=-2.0)


# ---------------------------------------------------------------------------
# 2. Continuous Peeking vs. Group Sequential Boundaries
# ---------------------------------------------------------------------------


def test_alpha_spending_functions_endpoints() -> None:
    t = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    obf = obrien_fleming_spending(t, alpha=0.05)
    poc = pocock_spending(t, alpha=0.05)

    assert np.isclose(obf[0], 0.0) and np.isclose(obf[-1], 0.05)
    assert np.isclose(poc[0], 0.0) and np.isclose(poc[-1], 0.05)
    assert np.all(np.diff(obf) >= 0)
    assert np.all(np.diff(poc) >= 0)
    # OBF spends much less alpha early than Pocock
    assert obf[1] < poc[1]


def test_sequential_boundaries_structure_and_fwer_control() -> None:
    obf = compute_sequential_boundaries(n_looks=10, alpha=0.05, method="obrien_fleming")
    poc = compute_sequential_boundaries(n_looks=10, alpha=0.05, method="pocock")

    # OBF boundaries decrease strictly and finish near fixed 1.96
    assert all(a > b for a, b in zip(obf.z_boundaries, obf.z_boundaries[1:]))
    assert obf.z_boundaries[0] > 5.0
    assert 1.96 < obf.z_boundaries[-1] < 2.20
    assert np.isclose(sum(obf.incremental_alpha), 0.05, atol=1e-10)
    assert np.isclose(sum(poc.incremental_alpha), 0.05, atol=1e-10)

    # Monte Carlo check under H0: naive peeking inflates FPR, OBF & Pocock control it at ~5%
    sim = simulate_peeking_vs_sequential(
        n_looks=15,
        n_per_arm_total=1500,
        true_effect=0.0,
        alpha=0.05,
        n_trials=2500,
        seed=202,
    )
    assert sim.naive_rejection_rate > 0.18
    assert 0.038 <= sim.obf_rejection_rate <= 0.062
    assert 0.038 <= sim.pocock_rejection_rate <= 0.062
    assert 0.038 <= sim.fixed_horizon_rejection_rate <= 0.062


# ---------------------------------------------------------------------------
# 3. CUPED Unbiasedness & Variance Reduction Identity
# ---------------------------------------------------------------------------


def test_cuped_unbiasedness_and_variance_identity() -> None:
    # Single large experiment checks exact (1 - rho^2) identity tightly
    rng = np.random.default_rng(302)
    rho = 0.75
    xc = rng.standard_normal(10_000)
    xt = rng.standard_normal(10_000)
    yc = rho * xc + np.sqrt(1.0 - rho**2) * rng.standard_normal(10_000)
    yt = 0.15 + rho * xt + np.sqrt(1.0 - rho**2) * rng.standard_normal(10_000)
    single = apply_cuped(yc, xc, yt, xt)
    assert abs(single.empirical_variance_ratio - single.theoretical_variance_ratio) < 0.005
    assert abs(single.empirical_variance_ratio - (1.0 - rho**2)) < 0.015

    # Monte Carlo benchmark checks ATE unbiasedness, variance ratio, and power gain
    rows = simulate_cuped_benchmark(
        correlations=[0.0, 0.5, 0.8],
        n_per_arm=400,
        true_effect=0.15,
        n_trials=2500,
        seed=303,
    )
    for row in rows:
        assert abs(row["cuped_mean_ate"] - 0.15) < 0.012
        assert abs(row["empirical_variance_ratio"] - row["theoretical_variance_ratio"]) < 0.035

    # Strong correlation yields substantial power improvement
    assert rows[2]["cuped_power"] > rows[2]["raw_power"] + 0.25


def test_cuped_constant_covariate_edge_case() -> None:
    rng = np.random.default_rng(304)
    yc = rng.normal(0.0, 1.0, 200)
    yt = rng.normal(0.2, 1.0, 200)
    xc = np.ones(200)
    xt = np.ones(200)

    res = apply_cuped(yc, xc, yt, xt)
    assert res.theta == 0.0
    assert np.isclose(res.cuped_ate, res.raw_ate)
    assert np.isclose(res.cuped_se, res.raw_se)


# ---------------------------------------------------------------------------
# 4. Bayesian Beta-Binomial Conjugacy & Expected Loss
# ---------------------------------------------------------------------------


def test_bayesian_conjugacy_and_expected_loss_identity() -> None:
    res = analyze_bayesian_ab(
        visitors_a=2000,
        conversions_a=200,
        visitors_b=2000,
        conversions_b=235,
        prior_alpha=2.0,
        prior_beta=18.0,
        loss_threshold=0.001,
        n_mc_samples=100_000,
        seed=404,
    )
    # Exact conjugate parameters
    assert res.post_alpha_a == 202.0
    assert res.post_beta_a == 1818.0
    assert res.post_alpha_b == 237.0
    assert res.post_beta_b == 1783.0

    # Analytical posterior mean and credible interval match scipy.stats.beta
    assert np.isclose(res.mean_a, 202.0 / 2020.0)
    assert np.isclose(res.ci_a[0], stats.beta.ppf(0.025, 202.0, 1818.0))
    assert np.isclose(res.ci_b[1], stats.beta.ppf(0.975, 237.0, 1783.0))

    # Exact quadrature and MC P(B > A) agree tightly
    assert abs(res.prob_b_beats_a_exact - res.prob_b_beats_a_mc) < 0.004

    # Fundamental expected loss identity: E[max(B-A, 0)] - E[max(A-B, 0)] = E[B - A]
    assert abs((res.expected_loss_choosing_a - res.expected_loss_choosing_b) - res.lift_mean) < 0.0002
    assert res.decision == "Ship B"


def test_bayesian_expected_loss_calibration() -> None:
    cal = simulate_bayesian_expected_loss_calibration(
        prior_alpha=10.0,
        prior_beta=190.0,
        n_per_arm=800,
        n_trials=1200,
        n_posterior_draws=1000,
        loss_thresholds=[0.001, 0.002],
        seed=405,
    )
    assert cal["overall_calibration_abs_diff"] < 0.0002
    for row in cal["by_threshold"]:
        assert row["regret_below_threshold"] is True


# ---------------------------------------------------------------------------
# 5. Multiple Testing Corrections (Holm-Bonferroni & Benjamini-Hochberg)
# ---------------------------------------------------------------------------


def test_holm_and_bh_exact_values_and_monotonicity() -> None:
    p_vals = [0.005, 0.011, 0.025, 0.040, 0.200]
    holm = holm_bonferroni(p_vals, alpha=0.05)
    bh = benjamini_hochberg(p_vals, alpha=0.05)

    # Exact hand-calculated Holm adjusted p-values:
    # [min(1, 5*0.005)=0.025, max(0.025, 4*0.011)=0.044, max(0.044, 3*0.025)=0.075, max(0.075, 2*0.04)=0.080, 0.200]
    expected_holm = [0.025, 0.044, 0.075, 0.080, 0.200]
    assert np.allclose(holm.adjusted_p_values, expected_holm)
    assert holm.rejected == [True, True, False, False, False]

    # Exact hand-calculated BH adjusted q-values:
    # raw m/i * p: [0.025, 0.0275, 0.0416667, 0.05, 0.200] -> already monotone
    expected_bh = [0.025, 0.0275, 0.025 * 5 / 3, 0.05, 0.200]
    assert np.allclose(bh.adjusted_p_values, expected_bh)
    assert bh.rejected == [True, True, True, True, False]

    # Universal ordering invariant: p_i <= q_BH <= p_Holm <= min(1, m*p_i)
    m = len(p_vals)
    for p, q_bh, p_h in zip(p_vals, bh.adjusted_p_values, holm.adjusted_p_values):
        assert p <= q_bh + 1e-12
        assert q_bh <= p_h + 1e-12
        assert p_h <= min(1.0, m * p) + 1e-12


def test_multiple_testing_permutation_equivariance() -> None:
    p_orig = [0.04, 0.002, 0.50, 0.015, 0.09]
    perm = [2, 0, 4, 1, 3]
    p_perm = [p_orig[i] for i in perm]

    h_orig = holm_bonferroni(p_orig)
    h_perm = holm_bonferroni(p_perm)
    b_orig = benjamini_hochberg(p_orig)
    b_perm = benjamini_hochberg(p_perm)

    for idx_new, idx_old in enumerate(perm):
        assert np.isclose(h_perm.adjusted_p_values[idx_new], h_orig.adjusted_p_values[idx_old])
        assert np.isclose(b_perm.adjusted_p_values[idx_new], b_orig.adjusted_p_values[idx_old])


# ---------------------------------------------------------------------------
# 6. App & Artifact Integrity Checks
# ---------------------------------------------------------------------------


def test_streamlit_app_compiles_cleanly() -> None:
    app_path = REPO_ROOT / "app.py"
    assert app_path.exists()
    py_compile.compile(str(app_path), doraise=True)


def test_benchmark_outputs_exist_and_valid() -> None:
    metrics_path = REPO_ROOT / "outputs" / "metrics.json"
    assert metrics_path.exists()
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert metrics["seed"] == 42
    for fig_rel in metrics["figures"]:
        fig_path = REPO_ROOT / fig_rel
        assert fig_path.exists() and fig_path.stat().st_size > 10_000

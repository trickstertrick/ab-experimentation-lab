"""Core statistical experimentation engine for A/B testing analysis and simulation.

Implements:
1. Sample Size & Power Analysis (two-proportion z-test and two-sample Welch t-test)
   with both analytical calculations and Monte Carlo verification.
2. Continuous Peeking / p-Hacking Simulation vs. Group Sequential Testing
   using exact Lan-DeMets O'Brien-Fleming and Pocock alpha-spending boundaries
   computed via Armitage-McPherson-Rowe Gauss-Legendre numerical integration.
3. CUPED (Controlled-experiment Using Pre-Experiment Data) variance reduction
   estimator verifying the (1 - rho^2) variance factor and sample size savings.
4. Bayesian A/B Inference (Beta-Binomial closed-form posteriors, exact and
   Monte Carlo P(B > A), credible intervals, and Expected Loss decision rule).
5. Multiple Testing Corrections (Holm-Bonferroni FWER and Benjamini-Hochberg FDR).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal

import numpy as np
from scipy import integrate, optimize, stats

Alternative = Literal["two-sided", "greater", "less"]
SpendingType = Literal["obrien_fleming", "pocock"]


# ---------------------------------------------------------------------------
# Data Containers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PowerAnalysisResult:
    """Analytical power and sample size specification for an A/B test."""

    test_type: str
    sample_size_per_arm: int
    total_sample_size: int
    alpha: float
    target_power: float
    achieved_power: float
    effect_size: float
    alternative: str

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class SequentialBoundary:
    """Exact group sequential z-boundaries and incremental alpha spending."""

    method: str
    n_looks: int
    alpha: float
    information_fractions: list[float]
    cumulative_alpha: list[float]
    incremental_alpha: list[float]
    z_boundaries: list[float]
    nominal_p_boundaries: list[float]

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class SequentialSimulationResult:
    """Monte Carlo comparison of naive peeking vs. group sequential boundaries."""

    n_looks: int
    n_per_arm_total: int
    n_trials: int
    alpha: float
    true_effect: float
    naive_rejection_rate: float
    obf_rejection_rate: float
    pocock_rejection_rate: float
    fixed_horizon_rejection_rate: float
    naive_avg_looks: float
    obf_avg_looks: float
    pocock_avg_looks: float
    naive_cumulative_rejection_by_look: list[float]
    obf_cumulative_rejection_by_look: list[float]
    pocock_cumulative_rejection_by_look: list[float]

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class CUPEDResult:
    """Estimated treatment effect before and after CUPED variance reduction."""

    n_control: int
    n_treatment: int
    raw_ate: float
    raw_se: float
    raw_ci_low: float
    raw_ci_high: float
    raw_p_value: float
    cuped_ate: float
    cuped_se: float
    cuped_ci_low: float
    cuped_ci_high: float
    cuped_p_value: float
    theta: float
    sample_correlation: float
    empirical_variance_ratio: float
    theoretical_variance_ratio: float
    variance_reduction_pct: float
    equivalent_sample_size_savings_pct: float

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class BayesianABResult:
    """Conjugate Beta-Binomial posterior summary and Expected Loss metrics."""

    visitors_a: int
    conversions_a: int
    visitors_b: int
    conversions_b: int
    prior_alpha: float
    prior_beta: float
    post_alpha_a: float
    post_beta_a: float
    post_alpha_b: float
    post_beta_b: float
    mean_a: float
    mean_b: float
    ci_a: tuple[float, float]
    ci_b: tuple[float, float]
    prob_b_beats_a_mc: float
    prob_b_beats_a_exact: float
    expected_loss_choosing_b: float
    expected_loss_choosing_a: float
    lift_mean: float
    lift_ci: tuple[float, float]
    relative_lift_mean: float
    relative_lift_ci: tuple[float, float]
    decision: str
    loss_threshold: float

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class MultipleTestingResult:
    """Adjusted p-values and rejection indicators for multiple comparisons."""

    method: str
    alpha: float
    raw_p_values: list[float]
    adjusted_p_values: list[float]
    rejected: list[bool]
    n_rejected: int

    def to_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------------------
# 1. Sample Size & Power Analysis
# ---------------------------------------------------------------------------


def _critical_z(alpha: float, alternative: Alternative) -> float:
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be strictly between 0 and 1.")
    if alternative == "two-sided":
        return float(stats.norm.ppf(1.0 - alpha / 2.0))
    if alternative in ("greater", "less"):
        return float(stats.norm.ppf(1.0 - alpha))
    raise ValueError(f"Unsupported alternative: {alternative}")


def proportion_power(
    p_control: float,
    p_treatment: float,
    n_per_arm: int,
    alpha: float = 0.05,
    alternative: Alternative = "two-sided",
) -> float:
    """Analytical statistical power for a two-proportion z-test (equal arm sizes)."""
    if not (0.0 < p_control < 1.0 and 0.0 < p_treatment < 1.0):
        raise ValueError("Conversion rates must lie strictly in (0, 1).")
    if n_per_arm < 2:
        raise ValueError("n_per_arm must be at least 2.")

    delta = p_treatment - p_control
    p_bar = 0.5 * (p_control + p_treatment)
    se_null = np.sqrt(2.0 * p_bar * (1.0 - p_bar) / n_per_arm)
    se_alt = np.sqrt(
        (p_control * (1.0 - p_control) + p_treatment * (1.0 - p_treatment)) / n_per_arm
    )
    z_crit = _critical_z(alpha, alternative)

    if alternative == "two-sided":
        upper = 1.0 - stats.norm.cdf((z_crit * se_null - delta) / se_alt)
        lower = stats.norm.cdf((-z_crit * se_null - delta) / se_alt)
        return float(np.clip(upper + lower, 0.0, 1.0))
    if alternative == "greater":
        return float(np.clip(1.0 - stats.norm.cdf((z_crit * se_null - delta) / se_alt), 0.0, 1.0))
    return float(np.clip(stats.norm.cdf((-z_crit * se_null - delta) / se_alt), 0.0, 1.0))


def proportion_sample_size(
    p_control: float,
    mde: float,
    alpha: float = 0.05,
    power: float = 0.80,
    alternative: Alternative = "two-sided",
) -> PowerAnalysisResult:
    """Minimum per-arm sample size for a two-proportion z-test.

    Parameters
    ----------
    p_control : float
        Baseline conversion rate in (0, 1).
    mde : float
        Minimum detectable effect (absolute difference p_treatment - p_control).
    alpha : float
        Significance level (Type I error rate).
    power : float
        Desired statistical power (1 - beta).
    alternative : {"two-sided", "greater", "less"}
        Hypothesis direction.
    """
    if not (0.0 < power < 1.0):
        raise ValueError("power must be strictly between 0 and 1.")
    p_treatment = p_control + mde
    if not (0.0 < p_control < 1.0 and 0.0 < p_treatment < 1.0):
        raise ValueError("p_control and p_control + mde must lie strictly in (0, 1).")
    if abs(mde) < 1e-12:
        raise ValueError("mde must be non-zero.")
    if alternative == "greater" and mde <= 0:
        raise ValueError("mde must be positive for alternative='greater'.")
    if alternative == "less" and mde >= 0:
        raise ValueError("mde must be negative for alternative='less'.")

    z_alpha = _critical_z(alpha, alternative)
    z_beta = float(stats.norm.ppf(power))
    p_bar = 0.5 * (p_control + p_treatment)
    num = (
        z_alpha * np.sqrt(2.0 * p_bar * (1.0 - p_bar))
        + z_beta * np.sqrt(p_control * (1.0 - p_control) + p_treatment * (1.0 - p_treatment))
    ) ** 2
    n_est = max(2, int(np.ceil(num / (mde**2))))

    # Fine-tune exact integer threshold against analytical power function
    while n_est > 2 and proportion_power(p_control, p_treatment, n_est - 1, alpha, alternative) >= power:
        n_est -= 1
    while proportion_power(p_control, p_treatment, n_est, alpha, alternative) < power:
        n_est += 1

    achieved = proportion_power(p_control, p_treatment, n_est, alpha, alternative)
    return PowerAnalysisResult(
        test_type="two_proportion_z_test",
        sample_size_per_arm=n_est,
        total_sample_size=2 * n_est,
        alpha=alpha,
        target_power=power,
        achieved_power=achieved,
        effect_size=mde,
        alternative=alternative,
    )


def simulate_proportion_power(
    p_control: float,
    p_treatment: float,
    n_per_arm: int,
    alpha: float = 0.05,
    alternative: Alternative = "two-sided",
    n_simulations: int = 5000,
    seed: int = 42,
) -> dict[str, float]:
    """Monte Carlo verification of two-proportion z-test power / Type I error."""
    rng = np.random.default_rng(seed)
    x_c = rng.binomial(n_per_arm, p_control, size=n_simulations)
    x_t = rng.binomial(n_per_arm, p_treatment, size=n_simulations)

    p_c = x_c / n_per_arm
    p_t = x_t / n_per_arm
    p_pool = (x_c + x_t) / (2.0 * n_per_arm)
    se = np.sqrt(np.maximum(2.0 * p_pool * (1.0 - p_pool) / n_per_arm, 1e-18))
    z_stat = np.where((x_c + x_t == 0) | (x_c + x_t == 2 * n_per_arm), 0.0, (p_t - p_c) / se)

    z_crit = _critical_z(alpha, alternative)
    if alternative == "two-sided":
        rejections = np.abs(z_stat) > z_crit
    elif alternative == "greater":
        rejections = z_stat > z_crit
    else:
        rejections = z_stat < -z_crit

    emp_power = float(np.mean(rejections))
    mc_se = float(np.sqrt(emp_power * (1.0 - emp_power) / n_simulations))
    analytical = proportion_power(p_control, p_treatment, n_per_arm, alpha, alternative)
    return {
        "analytical_power": analytical,
        "empirical_power": emp_power,
        "mc_se": mc_se,
        "abs_diff": abs(emp_power - analytical),
        "n_simulations": float(n_simulations),
    }


def _welch_df(sd_control: float, sd_treatment: float, n_per_arm: int) -> float:
    v1 = sd_control**2
    v2 = sd_treatment**2
    return float((n_per_arm - 1) * ((v1 + v2) ** 2) / (v1**2 + v2**2))


def welch_power(
    delta: float,
    sd_control: float,
    sd_treatment: float,
    n_per_arm: int,
    alpha: float = 0.05,
    alternative: Alternative = "two-sided",
) -> float:
    """Analytical power for a two-sample Welch t-test using the non-central t distribution."""
    if sd_control <= 0 or sd_treatment <= 0:
        raise ValueError("Standard deviations must be strictly positive.")
    if n_per_arm < 2:
        raise ValueError("n_per_arm must be at least 2.")

    df = _welch_df(sd_control, sd_treatment, n_per_arm)
    se = np.sqrt((sd_control**2 + sd_treatment**2) / n_per_arm)
    ncp = delta / se

    if alternative == "two-sided":
        t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df))
        upper = float(stats.nct.sf(t_crit, df, ncp))
        lower = float(stats.nct.cdf(-t_crit, df, ncp))
        return float(np.clip(upper + lower, 0.0, 1.0))
    t_crit = float(stats.t.ppf(1.0 - alpha, df))
    if alternative == "greater":
        return float(np.clip(float(stats.nct.sf(t_crit, df, ncp)), 0.0, 1.0))
    return float(np.clip(float(stats.nct.cdf(-t_crit, df, ncp)), 0.0, 1.0))


def welch_sample_size(
    delta: float,
    sd_control: float,
    sd_treatment: float | None = None,
    alpha: float = 0.05,
    power: float = 0.80,
    alternative: Alternative = "two-sided",
) -> PowerAnalysisResult:
    """Minimum per-arm sample size for a two-sample Welch t-test."""
    if sd_treatment is None:
        sd_treatment = sd_control
    if sd_control <= 0 or sd_treatment <= 0:
        raise ValueError("Standard deviations must be strictly positive.")
    if not (0.0 < power < 1.0):
        raise ValueError("power must be strictly between 0 and 1.")
    if abs(delta) < 1e-12:
        raise ValueError("delta must be non-zero.")
    if alternative == "greater" and delta <= 0:
        raise ValueError("delta must be positive for alternative='greater'.")
    if alternative == "less" and delta >= 0:
        raise ValueError("delta must be negative for alternative='less'.")

    z_alpha = _critical_z(alpha, alternative)
    z_beta = float(stats.norm.ppf(power))
    n_est = max(2, int(np.ceil(((z_alpha + z_beta) ** 2) * (sd_control**2 + sd_treatment**2) / (delta**2))))

    while n_est > 2 and welch_power(delta, sd_control, sd_treatment, n_est - 1, alpha, alternative) >= power:
        n_est -= 1
    while welch_power(delta, sd_control, sd_treatment, n_est, alpha, alternative) < power:
        n_est += 1

    achieved = welch_power(delta, sd_control, sd_treatment, n_est, alpha, alternative)
    return PowerAnalysisResult(
        test_type="welch_t_test",
        sample_size_per_arm=n_est,
        total_sample_size=2 * n_est,
        alpha=alpha,
        target_power=power,
        achieved_power=achieved,
        effect_size=delta,
        alternative=alternative,
    )


def simulate_welch_power(
    delta: float,
    sd_control: float,
    sd_treatment: float,
    n_per_arm: int,
    alpha: float = 0.05,
    alternative: Alternative = "two-sided",
    n_simulations: int = 5000,
    seed: int = 42,
) -> dict[str, float]:
    """Exact Monte Carlo verification of two-sample Welch t-test power.

    Uses Cochran's theorem for Gaussian sufficient statistics:
      mean ~ Normal(mu, sd^2 / n) independently of s^2 ~ (sd^2 / (n - 1)) * Chi2(n - 1),
    yielding exact Welch t-test distributions at arbitrary n_per_arm in O(n_simulations) time.
    """
    rng = np.random.default_rng(seed)
    mean_c = rng.normal(0.0, sd_control / np.sqrt(n_per_arm), size=n_simulations)
    mean_t = rng.normal(delta, sd_treatment / np.sqrt(n_per_arm), size=n_simulations)

    var_c = (sd_control**2 / (n_per_arm - 1)) * rng.chisquare(n_per_arm - 1, size=n_simulations)
    var_t = (sd_treatment**2 / (n_per_arm - 1)) * rng.chisquare(n_per_arm - 1, size=n_simulations)

    se2_c = var_c / n_per_arm
    se2_t = var_t / n_per_arm
    se = np.sqrt(se2_c + se2_t)
    t_stat = (mean_t - mean_c) / se
    df_hat = ((se2_c + se2_t) ** 2) / ((se2_c**2 + se2_t**2) / (n_per_arm - 1))

    if alternative == "two-sided":
        p_vals = 2.0 * stats.t.sf(np.abs(t_stat), df_hat)
    elif alternative == "greater":
        p_vals = stats.t.sf(t_stat, df_hat)
    else:
        p_vals = stats.t.cdf(t_stat, df_hat)

    emp_power = float(np.mean(p_vals < alpha))
    mc_se = float(np.sqrt(emp_power * (1.0 - emp_power) / n_simulations))
    analytical = welch_power(delta, sd_control, sd_treatment, n_per_arm, alpha, alternative)
    return {
        "analytical_power": analytical,
        "empirical_power": emp_power,
        "mc_se": mc_se,
        "abs_diff": abs(emp_power - analytical),
        "n_simulations": float(n_simulations),
    }


# ---------------------------------------------------------------------------
# 2. Continuous Peeking vs. Group Sequential Testing (O'Brien-Fleming / Pocock)
# ---------------------------------------------------------------------------


def obrien_fleming_spending(t: float | np.ndarray, alpha: float = 0.05) -> np.ndarray:
    """Lan-DeMets two-sided O'Brien-Fleming alpha-spending function."""
    t_arr = np.asarray(t, dtype=float)
    z_crit = stats.norm.ppf(1.0 - alpha / 2.0)
    with np.errstate(divide="ignore"):
        spent = np.where(t_arr <= 0.0, 0.0, 2.0 * stats.norm.sf(z_crit / np.sqrt(np.clip(t_arr, 1e-12, 1.0))))
    return np.clip(spent, 0.0, alpha)


def pocock_spending(t: float | np.ndarray, alpha: float = 0.05) -> np.ndarray:
    """Lan-DeMets two-sided Pocock alpha-spending function."""
    t_arr = np.asarray(t, dtype=float)
    spent = np.where(t_arr <= 0.0, 0.0, alpha * np.log1p((np.e - 1.0) * np.clip(t_arr, 0.0, 1.0)))
    return np.clip(spent, 0.0, alpha)


def compute_sequential_boundaries(
    n_looks: int,
    alpha: float = 0.05,
    method: SpendingType = "obrien_fleming",
    information_fractions: list[float] | None = None,
    n_quad_nodes: int = 96,
) -> SequentialBoundary:
    """Compute exact two-sided group sequential z-boundaries via numerical integration.

    Uses Armitage-McPherson-Rowe (1969) recursion on the Brownian motion scale
    W_k = sqrt(t_k) * Z_k with Gauss-Legendre quadrature so total family-wise
    Type I error equals alpha across all K interim looks.
    """
    if n_looks < 1:
        raise ValueError("n_looks must be at least 1.")
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be strictly between 0 and 1.")

    if information_fractions is None:
        t_fracs = [k / n_looks for k in range(1, n_looks + 1)]
    else:
        if len(information_fractions) != n_looks:
            raise ValueError("len(information_fractions) must match n_looks.")
        if any(b <= a for a, b in zip(information_fractions, information_fractions[1:])):
            raise ValueError("information_fractions must be strictly increasing.")
        if information_fractions[0] <= 0.0 or not np.isclose(information_fractions[-1], 1.0):
            raise ValueError("information_fractions must start > 0 and end at 1.0.")
        t_fracs = [float(x) for x in information_fractions]

    if method == "obrien_fleming":
        cum_alpha = obrien_fleming_spending(t_fracs, alpha=alpha)
    elif method == "pocock":
        cum_alpha = pocock_spending(t_fracs, alpha=alpha)
    else:
        raise ValueError(f"Unsupported spending method: {method}")

    inc_alpha = np.diff(np.concatenate(([0.0], cum_alpha)))

    # Standard Gauss-Legendre nodes/weights on [-1, 1]
    gl_nodes, gl_weights = np.polynomial.legendre.leggauss(n_quad_nodes)

    z_bounds: list[float] = []

    # Look 1: closed-form
    if inc_alpha[0] <= 1e-15:
        c1 = 8.0
    else:
        c1 = float(stats.norm.ppf(1.0 - inc_alpha[0] / 2.0))
    z_bounds.append(c1)

    if n_looks == 1:
        return SequentialBoundary(
            method=method,
            n_looks=1,
            alpha=alpha,
            information_fractions=t_fracs,
            cumulative_alpha=[float(cum_alpha[0])],
            incremental_alpha=[float(inc_alpha[0])],
            z_boundaries=z_bounds,
            nominal_p_boundaries=[float(2.0 * stats.norm.sf(c1))],
        )

    # Continuation density f_1(w) on [-b1, b1] where b_k = c_k * sqrt(t_k)
    b_prev = c1 * np.sqrt(t_fracs[0])
    w_prev = b_prev * gl_nodes
    wt_prev = b_prev * gl_weights
    dens_prev = stats.norm.pdf(w_prev, loc=0.0, scale=np.sqrt(t_fracs[0]))

    for k in range(1, n_looks):
        t_k = t_fracs[k]
        dt = t_k - t_fracs[k - 1]
        sqrt_dt = np.sqrt(dt)
        target_inc = float(inc_alpha[k])

        if target_inc <= 1e-15:
            c_k = 8.0
        else:
            def exit_prob(c: float) -> float:
                b_k = c * np.sqrt(t_k)
                p_cross = stats.norm.sf((b_k - w_prev) / sqrt_dt) + stats.norm.cdf((-b_k - w_prev) / sqrt_dt)
                return float(np.sum(wt_prev * dens_prev * p_cross))

            # Bracket root cleanly
            lo, hi = 0.05, 8.5
            if exit_prob(hi) > target_inc:
                c_k = hi
            elif exit_prob(lo) < target_inc:
                c_k = lo
            else:
                c_k = float(optimize.brentq(lambda c: exit_prob(c) - target_inc, lo, hi, xtol=1e-9))

        z_bounds.append(c_k)

        # Propagate continuation density to look k for subsequent looks
        if k < n_looks - 1:
            b_k = c_k * np.sqrt(t_k)
            w_curr = b_k * gl_nodes
            wt_curr = b_k * gl_weights
            # Transition kernel matrix: shape (n_quad_nodes_curr, n_quad_nodes_prev)
            diff = (w_curr[:, None] - w_prev[None, :]) / sqrt_dt
            kernel = np.exp(-0.5 * diff**2) / (np.sqrt(2.0 * np.pi) * sqrt_dt)
            dens_curr = kernel @ (wt_prev * dens_prev)
            w_prev, wt_prev, dens_prev = w_curr, wt_curr, dens_curr

    nominal_p = [float(2.0 * stats.norm.sf(z)) for z in z_bounds]
    return SequentialBoundary(
        method=method,
        n_looks=n_looks,
        alpha=alpha,
        information_fractions=t_fracs,
        cumulative_alpha=[float(x) for x in cum_alpha],
        incremental_alpha=[float(x) for x in inc_alpha],
        z_boundaries=z_bounds,
        nominal_p_boundaries=nominal_p,
    )


def simulate_peeking_vs_sequential(
    n_looks: int = 10,
    n_per_arm_total: int = 2000,
    true_effect: float = 0.0,
    sd: float = 1.0,
    alpha: float = 0.05,
    n_trials: int = 3000,
    seed: int = 42,
) -> SequentialSimulationResult:
    """Simulate continuous naive peeking vs. O'Brien-Fleming & Pocock sequential testing.

    Simulates actual cumulative two-arm normal sample streams split across `n_looks`
    equal batches, computing sequential two-sample z-statistics at every interim look.
    """
    if n_looks < 1:
        raise ValueError("n_looks must be at least 1.")
    if n_per_arm_total < n_looks:
        raise ValueError("n_per_arm_total must be >= n_looks.")

    rng = np.random.default_rng(seed)
    batch_sizes = np.full(n_looks, n_per_arm_total // n_looks, dtype=int)
    batch_sizes[: n_per_arm_total % n_looks] += 1
    cum_n = np.cumsum(batch_sizes)
    info_fracs = (cum_n / cum_n[-1]).tolist()

    obf = compute_sequential_boundaries(n_looks, alpha=alpha, method="obrien_fleming", information_fractions=info_fracs)
    pocock = compute_sequential_boundaries(n_looks, alpha=alpha, method="pocock", information_fractions=info_fracs)
    z_naive = float(stats.norm.ppf(1.0 - alpha / 2.0))

    # Generate sufficient batch sums directly (exact equivalence to summing i.i.d. observations)
    # Control batch sum ~ Normal(0, b * sd^2), Treatment batch sum ~ Normal(b * true_effect, b * sd^2)
    batch_std = np.sqrt(batch_sizes) * sd
    inc_c = rng.normal(loc=0.0, scale=batch_std, size=(n_trials, n_looks))
    inc_t = rng.normal(loc=batch_sizes * true_effect, scale=batch_std, size=(n_trials, n_looks))

    cum_c = np.cumsum(inc_c, axis=1)
    cum_t = np.cumsum(inc_t, axis=1)

    diff_means = (cum_t - cum_c) / cum_n[None, :]
    se_by_look = np.sqrt(2.0 * (sd**2) / cum_n[None, :])
    abs_z = np.abs(diff_means / se_by_look)

    def _eval_rule(bounds: np.ndarray) -> tuple[float, float, list[float]]:
        crossed = abs_z >= bounds[None, :]
        any_crossed = np.any(crossed, axis=1)
        first_look = np.where(any_crossed, np.argmax(crossed, axis=1) + 1, n_looks)
        cum_by_look = np.mean(np.maximum.accumulate(crossed, axis=1), axis=0)
        return float(np.mean(any_crossed)), float(np.mean(first_look)), [float(x) for x in cum_by_look]

    naive_rate, naive_looks, naive_curve = _eval_rule(np.full(n_looks, z_naive))
    obf_rate, obf_looks, obf_curve = _eval_rule(np.asarray(obf.z_boundaries))
    poc_rate, poc_looks, poc_curve = _eval_rule(np.asarray(pocock.z_boundaries))
    fixed_rate = float(np.mean(abs_z[:, -1] >= z_naive))

    return SequentialSimulationResult(
        n_looks=n_looks,
        n_per_arm_total=int(cum_n[-1]),
        n_trials=n_trials,
        alpha=alpha,
        true_effect=true_effect,
        naive_rejection_rate=naive_rate,
        obf_rejection_rate=obf_rate,
        pocock_rejection_rate=poc_rate,
        fixed_horizon_rejection_rate=fixed_rate,
        naive_avg_looks=naive_looks,
        obf_avg_looks=obf_looks,
        pocock_avg_looks=poc_looks,
        naive_cumulative_rejection_by_look=naive_curve,
        obf_cumulative_rejection_by_look=obf_curve,
        pocock_cumulative_rejection_by_look=poc_curve,
    )


# ---------------------------------------------------------------------------
# 3. CUPED (Controlled-experiment Using Pre-Experiment Data)
# ---------------------------------------------------------------------------


def apply_cuped(
    y_control: np.ndarray,
    x_control: np.ndarray,
    y_treatment: np.ndarray,
    x_treatment: np.ndarray,
    alpha: float = 0.05,
) -> CUPEDResult:
    """Apply CUPED variance reduction to an A/B experiment.

    Uses within-group centered pooled covariance to estimate:
        theta = Cov_within(Y, X) / Var_within(X)
    and constructs Y_cuped = Y - theta * (X - mean(X_all)).

    Using within-group centering avoids bias in theta when the treatment effect is large,
    while preserving strict unbiasedness of the ATE estimator and theoretical variance
    reduction factor (1 - rho^2).
    """
    yc = np.asarray(y_control, dtype=float)
    xc = np.asarray(x_control, dtype=float)
    yt = np.asarray(y_treatment, dtype=float)
    xt = np.asarray(x_treatment, dtype=float)

    if yc.shape != xc.shape or yt.shape != xt.shape:
        raise ValueError("Post-experiment Y and pre-experiment X must have identical shapes per arm.")
    if yc.size < 3 or yt.size < 3:
        raise ValueError("Each arm must have at least 3 observations.")

    nc, nt = yc.size, yt.size

    # Raw Welch t-test
    raw_ate = float(np.mean(yt) - np.mean(yc))
    var_yc = float(np.var(yc, ddof=1))
    var_yt = float(np.var(yt, ddof=1))
    raw_se = float(np.sqrt(var_yc / nc + var_yt / nt))
    raw_df = ((var_yc / nc + var_yt / nt) ** 2) / (
        (var_yc / nc) ** 2 / (nc - 1) + (var_yt / nt) ** 2 / (nt - 1)
    )
    t_crit_raw = float(stats.t.ppf(1.0 - alpha / 2.0, raw_df))
    raw_p = float(2.0 * stats.t.sf(abs(raw_ate) / raw_se, raw_df))

    # Within-group pooled theta = Cov_within(Y, X) / Var_within(X)
    xc_c = xc - np.mean(xc)
    yc_c = yc - np.mean(yc)
    xt_c = xt - np.mean(xt)
    yt_c = yt - np.mean(yt)

    cov_xy = float(np.dot(xc_c, yc_c) + np.dot(xt_c, yt_c)) / (nc + nt - 2)
    var_x = float(np.dot(xc_c, xc_c) + np.dot(xt_c, xt_c)) / (nc + nt - 2)
    var_y = float(np.dot(yc_c, yc_c) + np.dot(yt_c, yt_c)) / (nc + nt - 2)

    if var_x <= 1e-18:
        theta = 0.0
        rho = 0.0
    else:
        theta = cov_xy / var_x
        rho = float(np.clip(cov_xy / np.sqrt(max(var_x * var_y, 1e-18)), -1.0, 1.0))

    x_pooled_mean = float(np.mean(np.concatenate([xc, xt])))
    yc_adj = yc - theta * (xc - x_pooled_mean)
    yt_adj = yt - theta * (xt - x_pooled_mean)

    cuped_ate = float(np.mean(yt_adj) - np.mean(yc_adj))
    var_yc_adj = float(np.var(yc_adj, ddof=1))
    var_yt_adj = float(np.var(yt_adj, ddof=1))
    cuped_se = float(np.sqrt(var_yc_adj / nc + var_yt_adj / nt))
    cuped_df = ((var_yc_adj / nc + var_yt_adj / nt) ** 2) / (
        (var_yc_adj / nc) ** 2 / (nc - 1) + (var_yt_adj / nt) ** 2 / (nt - 1)
    )
    t_crit_cuped = float(stats.t.ppf(1.0 - alpha / 2.0, cuped_df))
    cuped_p = float(2.0 * stats.t.sf(abs(cuped_ate) / max(cuped_se, 1e-18), cuped_df))

    emp_var_ratio = float((cuped_se**2) / max(raw_se**2, 1e-18))
    theo_var_ratio = float(1.0 - rho**2)
    var_red_pct = float((1.0 - emp_var_ratio) * 100.0)
    sample_savings_pct = var_red_pct

    return CUPEDResult(
        n_control=nc,
        n_treatment=nt,
        raw_ate=raw_ate,
        raw_se=raw_se,
        raw_ci_low=raw_ate - t_crit_raw * raw_se,
        raw_ci_high=raw_ate + t_crit_raw * raw_se,
        raw_p_value=raw_p,
        cuped_ate=cuped_ate,
        cuped_se=cuped_se,
        cuped_ci_low=cuped_ate - t_crit_cuped * cuped_se,
        cuped_ci_high=cuped_ate + t_crit_cuped * cuped_se,
        cuped_p_value=cuped_p,
        theta=float(theta),
        sample_correlation=rho,
        empirical_variance_ratio=emp_var_ratio,
        theoretical_variance_ratio=theo_var_ratio,
        variance_reduction_pct=var_red_pct,
        equivalent_sample_size_savings_pct=sample_savings_pct,
    )


def simulate_cuped_benchmark(
    correlations: list[float],
    n_per_arm: int = 500,
    true_effect: float = 0.10,
    n_trials: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> list[dict[str, float]]:
    """Monte Carlo benchmark comparing empirical CUPED variance reduction vs. (1 - rho^2).

    Generates bivariate Gaussian (X, Y) pairs across `correlations` and evaluates
    empirical ATE variance, mean bias, statistical power, and equivalent sample savings.
    """
    rng = np.random.default_rng(seed)
    results: list[dict[str, float]] = []

    for rho in correlations:
        if not (-0.999 <= rho <= 0.999):
            raise ValueError("Correlations must lie in [-0.999, 0.999].")

        raw_ates = np.empty(n_trials)
        cuped_ates = np.empty(n_trials)
        raw_rejects = np.empty(n_trials, dtype=bool)
        cuped_rejects = np.empty(n_trials, dtype=bool)
        noise_scale = np.sqrt(1.0 - rho**2)
        t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, 2 * n_per_arm - 2))

        for i in range(n_trials):
            xc = rng.standard_normal(n_per_arm)
            xt = rng.standard_normal(n_per_arm)
            yc = rho * xc + noise_scale * rng.standard_normal(n_per_arm)
            yt = true_effect + rho * xt + noise_scale * rng.standard_normal(n_per_arm)

            res = apply_cuped(yc, xc, yt, xt, alpha=alpha)
            raw_ates[i] = res.raw_ate
            cuped_ates[i] = res.cuped_ate
            raw_rejects[i] = res.raw_p_value < alpha
            cuped_rejects[i] = res.cuped_p_value < alpha

        var_raw = float(np.var(raw_ates, ddof=1))
        var_cuped = float(np.var(cuped_ates, ddof=1))
        emp_var_ratio = var_cuped / var_raw
        theo_var_ratio = 1.0 - rho**2

        results.append(
            {
                "rho": float(rho),
                "theoretical_variance_ratio": float(theo_var_ratio),
                "empirical_variance_ratio": float(emp_var_ratio),
                "abs_ratio_error": float(abs(emp_var_ratio - theo_var_ratio)),
                "theoretical_variance_reduction_pct": float((rho**2) * 100.0),
                "empirical_variance_reduction_pct": float((1.0 - emp_var_ratio) * 100.0),
                "effective_sample_multiplier": float(1.0 / emp_var_ratio),
                "raw_mean_ate": float(np.mean(raw_ates)),
                "cuped_mean_ate": float(np.mean(cuped_ates)),
                "raw_power": float(np.mean(raw_rejects)),
                "cuped_power": float(np.mean(cuped_rejects)),
                "t_crit_ref": t_crit,
            }
        )

    return results


# ---------------------------------------------------------------------------
# 4. Bayesian A/B Inference (Beta-Binomial + Expected Loss)
# ---------------------------------------------------------------------------


def _exact_prob_b_beats_a(a1: float, b1: float, a2: float, b2: float) -> float:
    """Exact numerical integration of P(B > A) for independent Beta posteriors."""
    # P(B > A) = integral_0^1 f_B(p) * F_A(p) dp
    # Focus quadrature around the mass of B for numerical precision on sharp posteriors
    low = float(stats.beta.ppf(1e-10, a2, b2))
    high = float(stats.beta.ppf(1.0 - 1e-10, a2, b2))
    val, _ = integrate.quad(
        lambda p: float(stats.beta.pdf(p, a2, b2) * stats.beta.cdf(p, a1, b1)),
        low,
        high,
        epsabs=1e-10,
        epsrel=1e-10,
        limit=100,
    )
    return float(np.clip(val, 0.0, 1.0))


def analyze_bayesian_ab(
    visitors_a: int,
    conversions_a: int,
    visitors_b: int,
    conversions_b: int,
    prior_alpha: float = 1.0,
    prior_beta: float = 1.0,
    credible_level: float = 0.95,
    loss_threshold: float = 0.001,
    n_mc_samples: int = 50_000,
    seed: int = 42,
) -> BayesianABResult:
    """Bayesian Beta-Binomial A/B test with posterior credible intervals & Expected Loss."""
    if visitors_a < 1 or visitors_b < 1:
        raise ValueError("Visitor counts must be >= 1.")
    if not (0 <= conversions_a <= visitors_a and 0 <= conversions_b <= visitors_b):
        raise ValueError("Conversions must satisfy 0 <= conversions <= visitors.")
    if prior_alpha <= 0 or prior_beta <= 0:
        raise ValueError("Beta prior parameters must be strictly positive.")
    if not (0.0 < credible_level < 1.0):
        raise ValueError("credible_level must lie strictly in (0, 1).")

    post_a_alpha = prior_alpha + conversions_a
    post_a_beta = prior_beta + (visitors_a - conversions_a)
    post_b_alpha = prior_alpha + conversions_b
    post_b_beta = prior_beta + (visitors_b - conversions_b)

    mean_a = post_a_alpha / (post_a_alpha + post_a_beta)
    mean_b = post_b_alpha / (post_b_alpha + post_b_beta)

    tail = (1.0 - credible_level) / 2.0
    ci_a = (
        float(stats.beta.ppf(tail, post_a_alpha, post_a_beta)),
        float(stats.beta.ppf(1.0 - tail, post_a_alpha, post_a_beta)),
    )
    ci_b = (
        float(stats.beta.ppf(tail, post_b_alpha, post_b_beta)),
        float(stats.beta.ppf(1.0 - tail, post_b_alpha, post_b_beta)),
    )

    rng = np.random.default_rng(seed)
    samples_a = rng.beta(post_a_alpha, post_a_beta, size=n_mc_samples)
    samples_b = rng.beta(post_b_alpha, post_b_beta, size=n_mc_samples)

    diff = samples_b - samples_a
    rel_lift = diff / np.maximum(samples_a, 1e-12)

    prob_mc = float(np.mean(samples_b > samples_a))
    prob_exact = _exact_prob_b_beats_a(post_a_alpha, post_a_beta, post_b_alpha, post_b_beta)

    loss_choose_b = float(np.mean(np.maximum(samples_a - samples_b, 0.0)))
    loss_choose_a = float(np.mean(np.maximum(samples_b - samples_a, 0.0)))

    lift_ci = (float(np.quantile(diff, tail)), float(np.quantile(diff, 1.0 - tail)))
    rel_lift_ci = (float(np.quantile(rel_lift, tail)), float(np.quantile(rel_lift, 1.0 - tail)))

    if loss_choose_b < loss_threshold and loss_choose_b <= loss_choose_a:
        decision = "Ship B"
    elif loss_choose_a < loss_threshold and loss_choose_a < loss_choose_b:
        decision = "Keep A"
    else:
        decision = "Continue Testing"

    return BayesianABResult(
        visitors_a=visitors_a,
        conversions_a=conversions_a,
        visitors_b=visitors_b,
        conversions_b=conversions_b,
        prior_alpha=prior_alpha,
        prior_beta=prior_beta,
        post_alpha_a=float(post_a_alpha),
        post_beta_a=float(post_a_beta),
        post_alpha_b=float(post_b_alpha),
        post_beta_b=float(post_b_beta),
        mean_a=float(mean_a),
        mean_b=float(mean_b),
        ci_a=ci_a,
        ci_b=ci_b,
        prob_b_beats_a_mc=prob_mc,
        prob_b_beats_a_exact=prob_exact,
        expected_loss_choosing_b=loss_choose_b,
        expected_loss_choosing_a=loss_choose_a,
        lift_mean=float(mean_b - mean_a),
        lift_ci=lift_ci,
        relative_lift_mean=float(np.mean(rel_lift)),
        relative_lift_ci=rel_lift_ci,
        decision=decision,
        loss_threshold=loss_threshold,
    )


def simulate_bayesian_expected_loss_calibration(
    prior_alpha: float = 10.0,
    prior_beta: float = 190.0,
    n_per_arm: int = 1000,
    n_trials: int = 2000,
    n_posterior_draws: int = 2000,
    loss_thresholds: list[float] | None = None,
    seed: int = 42,
) -> dict:
    """Evaluate Bayesian Expected Loss calibration under a conjugate generative prior.

    Draws true conversion rates (p_A, p_B) from Beta(prior_alpha, prior_beta),
    simulates Binomial observations, computes posterior expected loss of the Bayes-optimal
    choice (arm with higher posterior mean), and compares predicted expected loss against
    actual realized regret max(p_other - p_chosen, 0).
    """
    if loss_thresholds is None:
        loss_thresholds = [0.0005, 0.001, 0.002, 0.005]

    rng = np.random.default_rng(seed)
    true_pa = rng.beta(prior_alpha, prior_beta, size=n_trials)
    true_pb = rng.beta(prior_alpha, prior_beta, size=n_trials)

    conv_a = rng.binomial(n_per_arm, true_pa)
    conv_b = rng.binomial(n_per_arm, true_pb)

    post_aa = prior_alpha + conv_a
    post_ba = prior_beta + (n_per_arm - conv_a)
    post_ab = prior_alpha + conv_b
    post_bb = prior_beta + (n_per_arm - conv_b)

    mean_a = post_aa / (post_aa + post_ba)
    mean_b = post_ab / (post_ab + post_bb)
    choose_b = mean_b >= mean_a

    # Vectorized posterior draws: shape (n_trials, n_posterior_draws)
    draws_a = rng.beta(post_aa[:, None], post_ba[:, None], size=(n_trials, n_posterior_draws))
    draws_b = rng.beta(post_ab[:, None], post_bb[:, None], size=(n_trials, n_posterior_draws))

    loss_b = np.mean(np.maximum(draws_a - draws_b, 0.0), axis=1)
    loss_a = np.mean(np.maximum(draws_b - draws_a, 0.0), axis=1)

    predicted_loss = np.where(choose_b, loss_b, loss_a)
    realized_regret = np.where(
        choose_b,
        np.maximum(true_pa - true_pb, 0.0),
        np.maximum(true_pb - true_pa, 0.0),
    )
    correct_choice = np.where(choose_b, true_pb >= true_pa, true_pa >= true_pb)

    threshold_summary = []
    for eps in loss_thresholds:
        mask = predicted_loss <= eps
        decision_rate = float(np.mean(mask))
        if np.any(mask):
            avg_pred = float(np.mean(predicted_loss[mask]))
            avg_real = float(np.mean(realized_regret[mask]))
            acc = float(np.mean(correct_choice[mask]))
        else:
            avg_pred, avg_real, acc = 0.0, 0.0, 0.0
        threshold_summary.append(
            {
                "loss_threshold": float(eps),
                "decision_rate": decision_rate,
                "mean_predicted_loss": avg_pred,
                "mean_realized_regret": avg_real,
                "regret_below_threshold": bool(avg_real <= eps),
                "decision_accuracy": acc,
            }
        )

    return {
        "prior_alpha": float(prior_alpha),
        "prior_beta": float(prior_beta),
        "n_per_arm": int(n_per_arm),
        "n_trials": int(n_trials),
        "overall_mean_predicted_loss": float(np.mean(predicted_loss)),
        "overall_mean_realized_regret": float(np.mean(realized_regret)),
        "overall_calibration_abs_diff": float(abs(np.mean(predicted_loss) - np.mean(realized_regret))),
        "overall_decision_accuracy": float(np.mean(correct_choice)),
        "by_threshold": threshold_summary,
    }


# ---------------------------------------------------------------------------
# 5. Multiple Testing Corrections (Holm-Bonferroni & Benjamini-Hochberg)
# ---------------------------------------------------------------------------


def _validate_p_values(p_values: list[float] | np.ndarray) -> np.ndarray:
    arr = np.asarray(p_values, dtype=float)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("p_values must be a non-empty 1D sequence.")
    if np.any(np.isnan(arr)) or np.any((arr < 0.0) | (arr > 1.0)):
        raise ValueError("All p_values must lie in [0, 1].")
    return arr


def holm_bonferroni(p_values: list[float] | np.ndarray, alpha: float = 0.05) -> MultipleTestingResult:
    """Holm-Bonferroni step-down procedure controlling Family-Wise Error Rate (FWER)."""
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must lie strictly in (0, 1).")
    p = _validate_p_values(p_values)
    m = p.size
    order = np.argsort(p, kind="mergesort")
    sorted_p = p[order]

    multipliers = np.arange(m, 0, -1, dtype=float)
    adj_sorted = np.minimum(1.0, np.maximum.accumulate(sorted_p * multipliers))

    adjusted = np.empty(m, dtype=float)
    adjusted[order] = adj_sorted
    rejected = adjusted <= alpha

    return MultipleTestingResult(
        method="holm_bonferroni",
        alpha=alpha,
        raw_p_values=[float(x) for x in p],
        adjusted_p_values=[float(x) for x in adjusted],
        rejected=[bool(x) for x in rejected],
        n_rejected=int(np.sum(rejected)),
    )


def benjamini_hochberg(p_values: list[float] | np.ndarray, alpha: float = 0.05) -> MultipleTestingResult:
    """Benjamini-Hochberg step-up procedure controlling False Discovery Rate (FDR)."""
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must lie strictly in (0, 1).")
    p = _validate_p_values(p_values)
    m = p.size
    order = np.argsort(p, kind="mergesort")
    sorted_p = p[order]

    ranks = np.arange(1, m + 1, dtype=float)
    raw_q = sorted_p * (m / ranks)
    adj_sorted = np.minimum(1.0, np.minimum.accumulate(raw_q[::-1])[::-1])

    adjusted = np.empty(m, dtype=float)
    adjusted[order] = adj_sorted
    rejected = adjusted <= alpha

    return MultipleTestingResult(
        method="benjamini_hochberg",
        alpha=alpha,
        raw_p_values=[float(x) for x in p],
        adjusted_p_values=[float(x) for x in adjusted],
        rejected=[bool(x) for x in rejected],
        n_rejected=int(np.sum(rejected)),
    )

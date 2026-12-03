"""Deterministic Monte Carlo benchmark runner and publication figure generator.

Runs reproducible (seed=42) statistical simulations validating:
1. Analytical vs. Monte Carlo power for two-proportion z-test and Welch t-test.
2. Continuous peeking Type I error inflation vs. O'Brien-Fleming & Pocock boundaries.
3. Empirical CUPED variance reduction vs. theoretical (1 - rho^2) and power gain.
4. Bayesian Beta-Binomial Expected Loss calibration and showcase posterior inference.
5. Multiple testing FWER (Holm-Bonferroni) & FDR (Benjamini-Hochberg) control.

Writes exact numerical outputs to `outputs/metrics.json` and 300-DPI figures to
`outputs/figures/`.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from src.ab_engine import (
    analyze_bayesian_ab,
    benjamini_hochberg,
    compute_sequential_boundaries,
    holm_bonferroni,
    proportion_sample_size,
    simulate_bayesian_expected_loss_calibration,
    simulate_cuped_benchmark,
    simulate_peeking_vs_sequential,
    simulate_proportion_power,
    simulate_welch_power,
    welch_sample_size,
)

SEED = 42
ROOT = Path(__file__).resolve().parent.parent
OUTPUTS_DIR = ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"

# Clean colorblind-safe palette
PALETTE = {
    "navy": "#1B365D",
    "teal": "#0D9488",
    "coral": "#DC2626",
    "amber": "#D97706",
    "slate": "#475569",
    "light_gray": "#E2E8F0",
    "bg": "#FFFFFF",
}


def _configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": PALETTE["bg"],
            "axes.facecolor": PALETTE["bg"],
            "axes.edgecolor": "#CBD5E1",
            "axes.grid": True,
            "grid.color": "#E2E8F0",
            "grid.linestyle": "--",
            "grid.alpha": 0.75,
            "font.family": "DejaVu Sans",
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 9.5,
            "legend.frameon": True,
            "legend.facecolor": "#FFFFFF",
            "legend.edgecolor": "#CBD5E1",
        }
    )


def _run_multiple_testing_benchmark(
    n_hypotheses: int = 20,
    n_true_effects: int = 5,
    effect_z: float = 3.2,
    alpha: float = 0.05,
    n_trials: int = 2500,
    seed: int = SEED,
) -> dict[str, float]:
    """Verify Holm-Bonferroni FWER under global null and BH FDR under mixed alternatives."""
    rng = np.random.default_rng(seed)

    # Part A: Global null (all m hypotheses true null)
    z_null = rng.standard_normal(size=(n_trials, n_hypotheses))
    p_null = 2.0 * stats.norm.sf(np.abs(z_null))

    unadj_fwer_hits = 0
    holm_fwer_hits = 0
    bh_null_fwer_hits = 0
    for i in range(n_trials):
        p_row = p_null[i]
        if np.any(p_row <= alpha):
            unadj_fwer_hits += 1
        if holm_bonferroni(p_row, alpha=alpha).n_rejected > 0:
            holm_fwer_hits += 1
        if benjamini_hochberg(p_row, alpha=alpha).n_rejected > 0:
            bh_null_fwer_hits += 1

    # Part B: Mixed scenario (n_true_effects signals + remaining nulls)
    z_mix = rng.standard_normal(size=(n_trials, n_hypotheses))
    z_mix[:, :n_true_effects] += effect_z
    p_mix = 2.0 * stats.norm.sf(np.abs(z_mix))

    unadj_fdp = []
    holm_fdp = []
    bh_fdp = []
    bh_power = []
    holm_power = []

    for i in range(n_trials):
        p_row = p_mix[i]
        unadj_rej = p_row <= alpha
        holm_rej = np.asarray(holm_bonferroni(p_row, alpha=alpha).rejected)
        bh_rej = np.asarray(benjamini_hochberg(p_row, alpha=alpha).rejected)

        for rej, bucket in ((unadj_rej, unadj_fdp), (holm_rej, holm_fdp), (bh_rej, bh_fdp)):
            n_rej = int(np.sum(rej))
            false_pos = int(np.sum(rej[n_true_effects:]))
            bucket.append(false_pos / n_rej if n_rej > 0 else 0.0)

        bh_power.append(float(np.mean(bh_rej[:n_true_effects])))
        holm_power.append(float(np.mean(holm_rej[:n_true_effects])))

    return {
        "n_hypotheses": n_hypotheses,
        "n_true_effects": n_true_effects,
        "alpha": alpha,
        "n_trials": n_trials,
        "global_null_unadjusted_fwer": round(unadj_fwer_hits / n_trials, 4),
        "global_null_holm_fwer": round(holm_fwer_hits / n_trials, 4),
        "global_null_bh_fwer": round(bh_null_fwer_hits / n_trials, 4),
        "mixed_unadjusted_fdr": round(float(np.mean(unadj_fdp)), 4),
        "mixed_bh_fdr": round(float(np.mean(bh_fdp)), 4),
        "mixed_holm_fdr": round(float(np.mean(holm_fdp)), 4),
        "mixed_bh_power": round(float(np.mean(bh_power)), 4),
        "mixed_holm_power": round(float(np.mean(holm_power)), 4),
    }


def _plot_peeking_figure(
    peeking_sweep: list[dict],
    boundary_obf: dict,
    boundary_pocock: dict,
    out_path: Path,
) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.0), dpi=300)

    looks = [row["n_looks"] for row in peeking_sweep]
    naive_fpr = [row["naive_fpr"] * 100.0 for row in peeking_sweep]
    obf_fpr = [row["obf_fpr"] * 100.0 for row in peeking_sweep]
    pocock_fpr = [row["pocock_fpr"] * 100.0 for row in peeking_sweep]

    ax1.plot(looks, naive_fpr, marker="o", lw=2.4, color=PALETTE["coral"], label="Naive Daily Peeking (|Z| >= 1.96)")
    ax1.plot(looks, obf_fpr, marker="s", lw=2.4, color=PALETTE["navy"], label="O'Brien-Fleming Alpha-Spending")
    ax1.plot(looks, pocock_fpr, marker="^", lw=2.2, color=PALETTE["teal"], label="Pocock Alpha-Spending")
    ax1.axhline(5.0, color=PALETTE["slate"], linestyle=":", lw=1.6, label="Nominal alpha = 5.0%")

    ax1.annotate(
        f"Naive FPR: {naive_fpr[-1]:.1f}%\nat K={looks[-1]} looks",
        xy=(looks[-1], naive_fpr[-1]),
        xytext=(looks[-1] - 11.0, naive_fpr[-1] - 9.0),
        arrowprops={"arrowstyle": "->", "color": PALETTE["coral"], "lw": 1.3},
        fontsize=9.2,
        fontweight="bold",
        color=PALETTE["coral"],
        bbox={"boxstyle": "round,pad=0.3", "fc": "#FEF2F2", "ec": PALETTE["coral"], "alpha": 0.95},
    )
    ax1.annotate(
        f"OBF FPR: {obf_fpr[-1]:.2f}%",
        xy=(looks[-1], obf_fpr[-1]),
        xytext=(looks[-1] - 11.5, obf_fpr[-1] + 5.2),
        arrowprops={"arrowstyle": "->", "color": PALETTE["navy"], "lw": 1.3},
        fontsize=9.2,
        fontweight="bold",
        color=PALETTE["navy"],
        bbox={"boxstyle": "round,pad=0.3", "fc": "#EFF6FF", "ec": PALETTE["navy"], "alpha": 0.95},
    )

    ax1.set_title("Type I Error Under Null: Naive Peeking vs. Sequential Testing")
    ax1.set_xlabel("Number of Interim Looks (K)")
    ax1.set_ylabel("Family-Wise False Positive Rate (%)")
    ax1.set_ylim(0, max(naive_fpr) + 6)
    ax1.legend(loc="upper left")

    # Right panel: Z-boundaries across K=10 looks
    k_axis = list(range(1, boundary_obf["n_looks"] + 1))
    ax2.plot(
        k_axis,
        boundary_obf["z_boundaries"],
        marker="s",
        lw=2.4,
        color=PALETTE["navy"],
        label="O'Brien-Fleming Boundary",
    )
    ax2.plot(
        k_axis,
        boundary_pocock["z_boundaries"],
        marker="^",
        lw=2.2,
        color=PALETTE["teal"],
        label="Pocock Boundary",
    )
    ax2.axhline(1.96, color=PALETTE["coral"], linestyle="--", lw=1.8, label="Fixed-Horizon / Naive |Z| = 1.96")

    ax2.set_title("Two-Sided Critical Z-Boundaries (K = 10 Looks, alpha = 0.05)")
    ax2.set_xlabel("Interim Look Index (k)")
    ax2.set_ylabel("Critical |Z| Threshold")
    ax2.set_xticks(k_axis)
    ax2.set_ylim(1.5, max(boundary_obf["z_boundaries"]) + 0.6)
    ax2.legend(loc="upper right")

    fig.tight_layout(pad=2.0)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_cuped_figure(cuped_rows: list[dict], out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.0), dpi=300)

    rhos = [r["rho"] for r in cuped_rows]
    emp_ratio = [r["empirical_variance_ratio"] for r in cuped_rows]
    raw_power = [r["raw_power"] * 100.0 for r in cuped_rows]
    cuped_power = [r["cuped_power"] * 100.0 for r in cuped_rows]

    rho_grid = np.linspace(0.0, 0.95, 200)
    ax1.plot(
        rho_grid,
        1.0 - rho_grid**2,
        lw=2.5,
        color=PALETTE["navy"],
        label=r"Theoretical Factor $(1 - \rho^2)$",
    )
    ax1.scatter(
        rhos,
        emp_ratio,
        s=75,
        color=PALETTE["teal"],
        edgecolor="#0F172A",
        zorder=5,
        label="Empirical CUPED Variance Ratio (2,000 MC trials)",
    )
    ann_offsets = {
        0.6: (0.71, 0.78),
        0.75: (0.78, 0.56),
        0.9: (0.64, 0.31),
    }
    for r in cuped_rows:
        if r["rho"] in ann_offsets:
            tx, ty = ann_offsets[r["rho"]]
            ax1.annotate(
                f"rho={r['rho']:.2f}\n-{r['empirical_variance_reduction_pct']:.1f}% var",
                xy=(r["rho"], r["empirical_variance_ratio"]),
                xytext=(tx, ty),
                arrowprops={"arrowstyle": "->", "color": PALETTE["slate"], "lw": 1.1},
                fontsize=8.5,
                bbox={"boxstyle": "round,pad=0.25", "fc": "#F8FAFC", "ec": "#CBD5E1"},
            )

    ax1.set_title(r"CUPED Variance Reduction: Empirical vs. Theoretical $(1 - \rho^2)$")
    ax1.set_xlabel(r"Pre/Post Covariate Correlation ($\rho$)")
    ax1.set_ylabel(r"ATE Variance Ratio $\mathrm{Var}(\hat{\tau}_{\mathrm{CUPED}}) / \mathrm{Var}(\hat{\tau}_{\mathrm{raw}})$")
    ax1.set_xlim(-0.03, 0.98)
    ax1.set_ylim(0.0, 1.08)
    ax1.legend(loc="lower left")

    # Right panel: Statistical Power comparison (Raw vs CUPED)
    x_pos = np.arange(len(rhos))
    width = 0.36
    ax2.bar(x_pos - width / 2, raw_power, width=width, color=PALETTE["slate"], alpha=0.75, label="Raw Welch t-Test Power")
    ax2.bar(x_pos + width / 2, cuped_power, width=width, color=PALETTE["teal"], label="CUPED-Adjusted Power")
    ax2.axhline(80.0, color=PALETTE["amber"], linestyle="--", lw=1.6, label="80% Target Power")

    ax2.set_title("Statistical Power Gain from CUPED (n = 500/arm, delta = 0.10)")
    ax2.set_xlabel(r"Pre/Post Covariate Correlation ($\rho$)")
    ax2.set_ylabel("Empirical Power (%)")
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([f"{r:.2f}" for r in rhos])
    ax2.set_ylim(0, 108)
    ax2.legend(loc="upper left")

    fig.tight_layout(pad=2.0)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_bayesian_figure(showcase: dict, calibration: dict, out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.0), dpi=300)

    # Left panel: Conjugate Beta posterior densities
    a_a, b_a = showcase["post_alpha_a"], showcase["post_beta_a"]
    a_b, b_b = showcase["post_alpha_b"], showcase["post_beta_b"]
    low = min(stats.beta.ppf(0.0005, a_a, b_a), stats.beta.ppf(0.0005, a_b, b_b))
    high = max(stats.beta.ppf(0.9995, a_a, b_a), stats.beta.ppf(0.9995, a_b, b_b))
    grid = np.linspace(low, high, 400)

    pdf_a = stats.beta.pdf(grid, a_a, b_a)
    pdf_b = stats.beta.pdf(grid, a_b, b_b)

    ax1.plot(grid * 100.0, pdf_a, lw=2.3, color=PALETTE["slate"], label=f"Control A (mean {showcase['mean_a']*100:.2f}%)")
    ax1.fill_between(grid * 100.0, pdf_a, alpha=0.22, color=PALETTE["slate"])
    ax1.plot(grid * 100.0, pdf_b, lw=2.3, color=PALETTE["teal"], label=f"Variant B (mean {showcase['mean_b']*100:.2f}%)")
    ax1.fill_between(grid * 100.0, pdf_b, alpha=0.26, color=PALETTE["teal"])

    info_box = (
        f"P(B > A) = {showcase['prob_b_beats_a_exact']*100:.2f}%\n"
        f"E[Loss | Choose B] = {showcase['expected_loss_choosing_b']*100:.4f} pp\n"
        f"E[Loss | Choose A] = {showcase['expected_loss_choosing_a']*100:.4f} pp\n"
        f"Decision (eps=0.10 pp): {showcase['decision']}"
    )
    ax1.text(
        0.03,
        0.95,
        info_box,
        transform=ax1.transAxes,
        va="top",
        ha="left",
        fontsize=8.8,
        bbox={"boxstyle": "round,pad=0.45", "fc": "#F8FAFC", "ec": PALETTE["navy"], "alpha": 0.95},
    )
    ax1.set_title("Beta-Binomial Conjugate Posteriors (5,000 visitors/arm)")
    ax1.set_xlabel("Conversion Rate (%)")
    ax1.set_ylabel("Posterior Density")
    ax1.set_ylim(0, max(float(np.max(pdf_a)), float(np.max(pdf_b))) * 1.34)
    ax1.legend(loc="upper right")

    # Right panel: Expected Loss calibration across stopping thresholds
    rows = calibration["by_threshold"]
    labels = [f"eps <= {r['loss_threshold']*100:.2f} pp" for r in rows]
    pred_pp = [r["mean_predicted_loss"] * 100.0 for r in rows]
    real_pp = [r["mean_realized_regret"] * 100.0 for r in rows]
    eps_pp = [r["loss_threshold"] * 100.0 for r in rows]

    x_pos = np.arange(len(rows))
    width = 0.34
    ax2.bar(x_pos - width / 2, pred_pp, width=width, color=PALETTE["navy"], label="Mean Predicted Expected Loss")
    ax2.bar(x_pos + width / 2, real_pp, width=width, color=PALETTE["teal"], label="Mean Realized Regret (Empirical)")
    ax2.plot(x_pos, eps_pp, marker="D", linestyle="--", color=PALETTE["amber"], lw=1.8, label="Stopping Threshold (eps)")

    ax2.set_title(f"Bayesian Expected Loss Calibration ({calibration['n_trials']:,} Conjugate Trials)")
    ax2.set_xlabel("Decision Stopping Threshold (percentage points)")
    ax2.set_ylabel("Loss / Regret (percentage points)")
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(labels)
    ax2.legend(loc="upper left")

    fig.tight_layout(pad=2.0)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def run_all_benchmarks() -> dict:
    """Execute the full deterministic benchmark suite and write metrics & figures."""
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    _configure_matplotlib()

    # 1. Power analysis verification (analytical vs Monte Carlo)
    prop_spec = proportion_sample_size(p_control=0.10, mde=0.015, alpha=0.05, power=0.80)
    prop_mc = simulate_proportion_power(
        p_control=0.10,
        p_treatment=0.115,
        n_per_arm=prop_spec.sample_size_per_arm,
        alpha=0.05,
        n_simulations=5000,
        seed=SEED,
    )

    welch_spec = welch_sample_size(delta=2.5, sd_control=15.0, sd_treatment=18.0, alpha=0.05, power=0.80)
    welch_mc = simulate_welch_power(
        delta=2.5,
        sd_control=15.0,
        sd_treatment=18.0,
        n_per_arm=welch_spec.sample_size_per_arm,
        alpha=0.05,
        n_simulations=5000,
        seed=SEED + 1,
    )

    # 2. Peeking vs. Group Sequential (O'Brien-Fleming & Pocock) under H0
    look_counts = [1, 2, 5, 10, 15, 20, 30]
    peeking_sweep = []
    for idx, k in enumerate(look_counts):
        sim = simulate_peeking_vs_sequential(
            n_looks=k,
            n_per_arm_total=3000,
            true_effect=0.0,
            sd=1.0,
            alpha=0.05,
            n_trials=3000,
            seed=SEED + 10 + idx,
        )
        peeking_sweep.append(
            {
                "n_looks": k,
                "n_trials": sim.n_trials,
                "naive_fpr": round(sim.naive_rejection_rate, 4),
                "obf_fpr": round(sim.obf_rejection_rate, 4),
                "pocock_fpr": round(sim.pocock_rejection_rate, 4),
                "fixed_horizon_fpr": round(sim.fixed_horizon_rejection_rate, 4),
            }
        )

    boundary_obf_10 = compute_sequential_boundaries(n_looks=10, alpha=0.05, method="obrien_fleming").to_dict()
    boundary_pocock_10 = compute_sequential_boundaries(n_looks=10, alpha=0.05, method="pocock").to_dict()

    # 3. CUPED variance reduction benchmark
    cuped_rhos = [0.0, 0.2, 0.4, 0.6, 0.75, 0.85, 0.90]
    cuped_rows_raw = simulate_cuped_benchmark(
        correlations=cuped_rhos,
        n_per_arm=500,
        true_effect=0.10,
        n_trials=2000,
        alpha=0.05,
        seed=SEED + 100,
    )
    cuped_rows = [
        {
            "rho": round(r["rho"], 2),
            "theoretical_variance_ratio": round(r["theoretical_variance_ratio"], 4),
            "empirical_variance_ratio": round(r["empirical_variance_ratio"], 4),
            "abs_ratio_error": round(r["abs_ratio_error"], 4),
            "theoretical_variance_reduction_pct": round(r["theoretical_variance_reduction_pct"], 2),
            "empirical_variance_reduction_pct": round(r["empirical_variance_reduction_pct"], 2),
            "effective_sample_multiplier": round(r["effective_sample_multiplier"], 2),
            "raw_mean_ate": round(r["raw_mean_ate"], 4),
            "cuped_mean_ate": round(r["cuped_mean_ate"], 4),
            "raw_power": round(r["raw_power"], 4),
            "cuped_power": round(r["cuped_power"], 4),
        }
        for r in cuped_rows_raw
    ]

    # 4. Bayesian A/B showcase + Expected Loss calibration
    bayes_showcase = analyze_bayesian_ab(
        visitors_a=5000,
        conversions_a=500,
        visitors_b=5000,
        conversions_b=545,
        prior_alpha=1.0,
        prior_beta=1.0,
        loss_threshold=0.001,
        n_mc_samples=100_000,
        seed=SEED + 200,
    ).to_dict()

    bayes_calibration = simulate_bayesian_expected_loss_calibration(
        prior_alpha=10.0,
        prior_beta=190.0,
        n_per_arm=1000,
        n_trials=2500,
        n_posterior_draws=2000,
        loss_thresholds=[0.0005, 0.001, 0.002, 0.005],
        seed=SEED + 300,
    )

    # 5. Multiple testing FWER & FDR verification
    mt_metrics = _run_multiple_testing_benchmark(seed=SEED + 400)

    # Generate figures
    fig_peeking = FIGURES_DIR / "peeking_fpr_comparison.png"
    fig_cuped = FIGURES_DIR / "cuped_variance_reduction.png"
    fig_bayes = FIGURES_DIR / "bayesian_posterior_expected_loss.png"

    _plot_peeking_figure(peeking_sweep, boundary_obf_10, boundary_pocock_10, fig_peeking)
    _plot_cuped_figure(cuped_rows, fig_cuped)
    _plot_bayesian_figure(bayes_showcase, bayes_calibration, fig_bayes)

    metrics = {
        "seed": SEED,
        "power_analysis": {
            "two_proportion_z_test": {
                "p_control": 0.10,
                "mde": 0.015,
                "alpha": 0.05,
                "target_power": 0.80,
                "sample_size_per_arm": prop_spec.sample_size_per_arm,
                "total_sample_size": prop_spec.total_sample_size,
                "analytical_power": round(prop_spec.achieved_power, 4),
                "mc_empirical_power": round(prop_mc["empirical_power"], 4),
                "mc_abs_diff": round(prop_mc["abs_diff"], 4),
                "n_simulations": int(prop_mc["n_simulations"]),
            },
            "welch_t_test": {
                "delta": 2.5,
                "sd_control": 15.0,
                "sd_treatment": 18.0,
                "alpha": 0.05,
                "target_power": 0.80,
                "sample_size_per_arm": welch_spec.sample_size_per_arm,
                "total_sample_size": welch_spec.total_sample_size,
                "analytical_power": round(welch_spec.achieved_power, 4),
                "mc_empirical_power": round(welch_mc["empirical_power"], 4),
                "mc_abs_diff": round(welch_mc["abs_diff"], 4),
                "n_simulations": int(welch_mc["n_simulations"]),
            },
        },
        "peeking_vs_sequential": {
            "alpha": 0.05,
            "n_per_arm_total": 3000,
            "n_trials_per_k": 3000,
            "sweep_by_looks": peeking_sweep,
            "obf_boundaries_k10": [round(z, 4) for z in boundary_obf_10["z_boundaries"]],
            "pocock_boundaries_k10": [round(z, 4) for z in boundary_pocock_10["z_boundaries"]],
        },
        "cuped_variance_reduction": {
            "n_per_arm": 500,
            "true_effect": 0.10,
            "n_trials_per_rho": 2000,
            "max_abs_ratio_error": round(max(r["abs_ratio_error"] for r in cuped_rows), 4),
            "by_correlation": cuped_rows,
        },
        "bayesian_ab": {
            "showcase_experiment": {
                "visitors_a": bayes_showcase["visitors_a"],
                "conversions_a": bayes_showcase["conversions_a"],
                "visitors_b": bayes_showcase["visitors_b"],
                "conversions_b": bayes_showcase["conversions_b"],
                "mean_a": round(bayes_showcase["mean_a"], 5),
                "mean_b": round(bayes_showcase["mean_b"], 5),
                "prob_b_beats_a_exact": round(bayes_showcase["prob_b_beats_a_exact"], 4),
                "prob_b_beats_a_mc": round(bayes_showcase["prob_b_beats_a_mc"], 4),
                "expected_loss_choosing_b": round(bayes_showcase["expected_loss_choosing_b"], 6),
                "expected_loss_choosing_a": round(bayes_showcase["expected_loss_choosing_a"], 6),
                "lift_ci_95": [round(bayes_showcase["lift_ci"][0], 5), round(bayes_showcase["lift_ci"][1], 5)],
                "decision": bayes_showcase["decision"],
            },
            "expected_loss_calibration": {
                "prior_alpha": bayes_calibration["prior_alpha"],
                "prior_beta": bayes_calibration["prior_beta"],
                "n_per_arm": bayes_calibration["n_per_arm"],
                "n_trials": bayes_calibration["n_trials"],
                "overall_mean_predicted_loss": round(bayes_calibration["overall_mean_predicted_loss"], 6),
                "overall_mean_realized_regret": round(bayes_calibration["overall_mean_realized_regret"], 6),
                "overall_calibration_abs_diff": round(bayes_calibration["overall_calibration_abs_diff"], 6),
                "overall_decision_accuracy": round(bayes_calibration["overall_decision_accuracy"], 4),
                "by_threshold": [
                    {
                        "loss_threshold": r["loss_threshold"],
                        "decision_rate": round(r["decision_rate"], 4),
                        "mean_predicted_loss": round(r["mean_predicted_loss"], 6),
                        "mean_realized_regret": round(r["mean_realized_regret"], 6),
                        "regret_below_threshold": r["regret_below_threshold"],
                        "decision_accuracy": round(r["decision_accuracy"], 4),
                    }
                    for r in bayes_calibration["by_threshold"]
                ],
            },
        },
        "multiple_testing": mt_metrics,
        "figures": [
            "outputs/figures/peeking_fpr_comparison.png",
            "outputs/figures/cuped_variance_reduction.png",
            "outputs/figures/bayesian_posterior_expected_loss.png",
        ],
    }

    metrics_path = OUTPUTS_DIR / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return metrics


if __name__ == "__main__":
    results = run_all_benchmarks()
    print(json.dumps(results, indent=2))

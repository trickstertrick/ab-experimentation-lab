"""Interactive A/B Testing & Experimentation Lab (Streamlit Workbench).

Run locally with:
    streamlit run app.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from scipy import stats

from src.ab_engine import (
    analyze_bayesian_ab,
    apply_cuped,
    benjamini_hochberg,
    compute_sequential_boundaries,
    holm_bonferroni,
    proportion_power,
    proportion_sample_size,
    simulate_peeking_vs_sequential,
    simulate_proportion_power,
    simulate_welch_power,
    welch_power,
    welch_sample_size,
)

st.set_page_config(
    page_title="A/B Testing & Experimentation Lab",
    page_icon="📊",
    layout="wide",
)

METRICS_PATH = Path(__file__).resolve().parent / "outputs" / "metrics.json"


def _load_saved_metrics() -> dict | None:
    if METRICS_PATH.exists():
        return json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    return None


def _render_power_tab() -> None:
    st.subheader("Sample Size & Power Analysis")
    st.markdown(
        "Compute required per-arm sample sizes analytically for binary conversion metrics "
        "(two-proportion z-test) or continuous metrics (Welch t-test), with optional live "
        "Monte Carlo verification."
    )

    col_ctrl, col_out = st.columns([1.05, 1.45], gap="large")
    with col_ctrl:
        test_type = st.radio(
            "Test Family",
            ["Two-Proportion Z-Test (Binary)", "Two-Sample Welch t-Test (Continuous)"],
            horizontal=False,
        )
        alpha = st.slider("Significance Level (alpha)", 0.01, 0.15, 0.05, 0.005)
        target_power = st.slider("Target Power (1 - beta)", 0.60, 0.99, 0.80, 0.01)
        alternative = st.selectbox("Alternative Hypothesis", ["two-sided", "greater", "less"])

        if test_type.startswith("Two-Proportion"):
            p_control = st.number_input("Baseline Conversion Rate (p_A)", 0.005, 0.90, 0.10, 0.005, format="%.4f")
            mde_default = 0.015 if alternative != "less" else -0.015
            mde = st.number_input(
                "Minimum Detectable Effect (absolute p_B - p_A)",
                min_value=-0.50,
                max_value=0.50,
                value=mde_default,
                step=0.0025,
                format="%.4f",
            )
            run_mc = st.checkbox("Run Monte Carlo verification (3,000 trials)", value=False)
            spec = proportion_sample_size(p_control, mde, alpha=alpha, power=target_power, alternative=alternative)
            mc_res = (
                simulate_proportion_power(
                    p_control,
                    p_control + mde,
                    spec.sample_size_per_arm,
                    alpha=alpha,
                    alternative=alternative,
                    n_simulations=3000,
                    seed=42,
                )
                if run_mc
                else None
            )
        else:
            delta_default = 2.5 if alternative != "less" else -2.5
            delta = st.number_input("Minimum Detectable Effect (delta)", -100.0, 100.0, delta_default, 0.5)
            sd_c = st.number_input("Control Std Dev (sigma_A)", 0.1, 200.0, 15.0, 0.5)
            sd_t = st.number_input("Treatment Std Dev (sigma_B)", 0.1, 200.0, 18.0, 0.5)
            run_mc = st.checkbox("Run Monte Carlo verification (3,000 trials)", value=False, key="mc_welch")
            spec = welch_sample_size(delta, sd_c, sd_t, alpha=alpha, power=target_power, alternative=alternative)
            mc_res = (
                simulate_welch_power(
                    delta,
                    sd_c,
                    sd_t,
                    spec.sample_size_per_arm,
                    alpha=alpha,
                    alternative=alternative,
                    n_simulations=3000,
                    seed=42,
                )
                if run_mc
                else None
            )

    with col_out:
        m1, m2, m3 = st.columns(3)
        m1.metric("Sample Size / Arm", f"{spec.sample_size_per_arm:,}")
        m2.metric("Total Traffic Needed", f"{spec.total_sample_size:,}")
        m3.metric("Analytical Power", f"{spec.achieved_power * 100:.2f}%")

        if mc_res is not None:
            st.info(
                f"Monte Carlo Verification ({int(mc_res['n_simulations']):,} trials): "
                f"Empirical Power = **{mc_res['empirical_power'] * 100:.2f}%** "
                f"(SE = {mc_res['mc_se'] * 100:.2f}%, |diff| = {mc_res['abs_diff'] * 100:.2f} pp)"
            )

        n_grid = np.unique(
            np.linspace(max(10, int(spec.sample_size_per_arm * 0.2)), int(spec.sample_size_per_arm * 1.8), 40).astype(
                int
            )
        )
        if test_type.startswith("Two-Proportion"):
            powers = [proportion_power(p_control, p_control + mde, int(n), alpha, alternative) for n in n_grid]
        else:
            powers = [welch_power(delta, sd_c, sd_t, int(n), alpha, alternative) for n in n_grid]

        fig, ax = plt.subplots(figsize=(7.2, 3.8))
        ax.plot(n_grid, np.asarray(powers) * 100.0, color="#1B365D", lw=2.3, label="Analytical Power Curve")
        ax.axhline(target_power * 100.0, color="#D97706", linestyle="--", lw=1.4, label=f"Target {target_power*100:.0f}%")
        ax.axvline(spec.sample_size_per_arm, color="#0D9488", linestyle=":", lw=1.6, label=f"Required n = {spec.sample_size_per_arm:,}")
        ax.set_xlabel("Sample Size per Arm (n)")
        ax.set_ylabel("Statistical Power (%)")
        ax.set_title("Power Curve vs. Per-Arm Sample Size")
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.legend(loc="lower right")
        st.pyplot(fig)
        plt.close(fig)


def _render_peeking_tab() -> None:
    st.subheader("Continuous Peeking / p-Hacking vs. Group Sequential Testing")
    st.markdown(
        "Repeatedly checking a fixed-horizon p-value inflates the false positive rate well above "
        "nominal alpha. **O'Brien-Fleming** and **Pocock** alpha-spending boundaries maintain "
        "exact family-wise Type I error control across all interim looks."
    )

    c1, c2, c3, c4 = st.columns(4)
    n_looks = c1.slider("Interim Looks (K)", 2, 30, 10, 1)
    n_total = c2.number_input("Total Sample / Arm", 200, 50_000, 3000, 200)
    true_effect = c3.number_input("True Effect (0.0 = Null H0)", -1.0, 1.0, 0.0, 0.02, format="%.2f")
    n_trials = c4.slider("Monte Carlo Trials", 500, 4000, 1500, 250)

    obf = compute_sequential_boundaries(n_looks, alpha=0.05, method="obrien_fleming")
    pocock = compute_sequential_boundaries(n_looks, alpha=0.05, method="pocock")
    sim = simulate_peeking_vs_sequential(
        n_looks=n_looks,
        n_per_arm_total=int(n_total),
        true_effect=float(true_effect),
        alpha=0.05,
        n_trials=int(n_trials),
        seed=42,
    )

    label_metric = "False Positive Rate" if abs(true_effect) < 1e-12 else "Rejection Rate (Power)"
    k1, k2, k3, k4 = st.columns(4)
    k1.metric(f"Naive Peeking {label_metric}", f"{sim.naive_rejection_rate * 100:.2f}%")
    k2.metric(f"O'Brien-Fleming {label_metric}", f"{sim.obf_rejection_rate * 100:.2f}%")
    k3.metric(f"Pocock {label_metric}", f"{sim.pocock_rejection_rate * 100:.2f}%")
    k4.metric(f"Fixed Horizon {label_metric}", f"{sim.fixed_horizon_rejection_rate * 100:.2f}%")

    col_left, col_right = st.columns(2)
    looks_x = list(range(1, n_looks + 1))

    with col_left:
        fig, ax = plt.subplots(figsize=(6.2, 3.8))
        ax.plot(looks_x, np.asarray(sim.naive_cumulative_rejection_by_look) * 100.0, marker="o", color="#DC2626", lw=2.2, label="Naive Peeking")
        ax.plot(looks_x, np.asarray(sim.obf_cumulative_rejection_by_look) * 100.0, marker="s", color="#1B365D", lw=2.2, label="O'Brien-Fleming")
        ax.plot(looks_x, np.asarray(sim.pocock_cumulative_rejection_by_look) * 100.0, marker="^", color="#0D9488", lw=2.0, label="Pocock")
        if abs(true_effect) < 1e-12:
            ax.axhline(5.0, color="#475569", linestyle=":", lw=1.5, label="Nominal alpha = 5%")
        ax.set_xlabel("Interim Look Index (k)")
        ax.set_ylabel("Cumulative Rejection Rate (%)")
        ax.set_title("Cumulative Rejection Trajectory Across Looks")
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.legend()
        st.pyplot(fig)
        plt.close(fig)

    with col_right:
        fig, ax = plt.subplots(figsize=(6.2, 3.8))
        ax.plot(looks_x, obf.z_boundaries, marker="s", color="#1B365D", lw=2.2, label="O'Brien-Fleming |Z|")
        ax.plot(looks_x, pocock.z_boundaries, marker="^", color="#0D9488", lw=2.0, label="Pocock |Z|")
        ax.axhline(1.96, color="#DC2626", linestyle="--", lw=1.6, label="Naive |Z| = 1.96")
        ax.set_xlabel("Interim Look Index (k)")
        ax.set_ylabel("Critical |Z| Boundary")
        ax.set_title("Exact Two-Sided Alpha-Spending Boundaries")
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.legend()
        st.pyplot(fig)
        plt.close(fig)

    boundary_df = pd.DataFrame(
        {
            "Look": looks_x,
            "Info Fraction": [round(t, 3) for t in obf.information_fractions],
            "OBF Z-Boundary": [round(z, 4) for z in obf.z_boundaries],
            "OBF Nominal p": [round(p, 6) for p in obf.nominal_p_boundaries],
            "Pocock Z-Boundary": [round(z, 4) for z in pocock.z_boundaries],
            "Pocock Nominal p": [round(p, 6) for p in pocock.nominal_p_boundaries],
        }
    )
    st.dataframe(boundary_df, use_container_width=True, hide_index=True)


def _render_cuped_tab() -> None:
    st.subheader("CUPED Variance Reduction Simulator")
    st.markdown(
        r"CUPED constructs $Y_{\text{cuped}} = Y - \theta (X - \bar{X})$ using pre-experiment "
        r"covariate $X$ with $\theta = \mathrm{Cov}(Y, X) / \mathrm{Var}(X)$, reducing estimator "
        r"variance by the factor $(1 - \rho^2)$ without introducing bias."
    )

    c1, c2, c3, c4 = st.columns(4)
    rho = c1.slider("Pre/Post Correlation (rho)", 0.0, 0.95, 0.75, 0.05)
    n_arm = c2.number_input("Users per Arm", 50, 20_000, 1000, 50)
    true_lift = c3.number_input("True Treatment Effect (delta)", -1.0, 2.0, 0.10, 0.02, format="%.2f")
    seed = c4.number_input("Random Seed", 1, 9999, 42, 1)

    rng = np.random.default_rng(int(seed))
    noise = np.sqrt(1.0 - rho**2)
    xc = rng.standard_normal(int(n_arm))
    xt = rng.standard_normal(int(n_arm))
    yc = rho * xc + noise * rng.standard_normal(int(n_arm))
    yt = float(true_lift) + rho * xt + noise * rng.standard_normal(int(n_arm))

    res = apply_cuped(yc, xc, yt, xt)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Raw ATE (SE)", f"{res.raw_ate:.4f}", f"SE: {res.raw_se:.4f}", delta_color="off")
    m2.metric("CUPED ATE (SE)", f"{res.cuped_ate:.4f}", f"SE: {res.cuped_se:.4f}", delta_color="off")
    m3.metric("Variance Reduction", f"{res.variance_reduction_pct:.1f}%", f"Theory: {(rho**2)*100:.1f}%", delta_color="off")
    m4.metric("Raw vs. CUPED p-value", f"{res.cuped_p_value:.4g}", f"Raw p: {res.raw_p_value:.4g}", delta_color="off")

    col_a, col_b = st.columns(2)
    with col_a:
        fig, ax = plt.subplots(figsize=(6.2, 3.8))
        methods = ["Raw Welch", "CUPED Adjusted"]
        ates = [res.raw_ate, res.cuped_ate]
        errs = [res.raw_ci_high - res.raw_ate, res.cuped_ci_high - res.cuped_ate]
        colors = ["#64748B", "#0D9488"]
        for i, (m, a, e, c) in enumerate(zip(methods, ates, errs, colors)):
            ax.errorbar(a, i, xerr=e, fmt="o", color=c, ecolor=c, elinewidth=3.0, capsize=6, markersize=8)
        ax.axvline(0.0, color="#DC2626", linestyle="--", lw=1.3, label="Null (0)")
        ax.axvline(true_lift, color="#1B365D", linestyle=":", lw=1.6, label=f"True Effect ({true_lift:.2f})")
        ax.set_yticks([0, 1])
        ax.set_yticklabels(methods)
        ax.set_xlabel("Estimated Treatment Effect (95% CI)")
        ax.set_title("95% Confidence Interval Narrowing via CUPED")
        ax.grid(True, axis="x", linestyle="--", alpha=0.5)
        ax.legend()
        st.pyplot(fig)
        plt.close(fig)

    with col_b:
        fig, ax = plt.subplots(figsize=(6.2, 3.8))
        sample_idx = np.arange(min(300, int(n_arm)))
        yc_adj = yc - res.theta * (xc - np.mean(np.concatenate([xc, xt])))
        ax.scatter(xc[sample_idx], yc[sample_idx], alpha=0.4, s=18, color="#64748B", label="Raw Y (Control)")
        ax.scatter(xc[sample_idx], yc_adj[sample_idx], alpha=0.55, s=18, color="#0D9488", label="CUPED Y_adj (Control)")
        ax.set_xlabel("Pre-Experiment Metric (X)")
        ax.set_ylabel("Outcome Metric")
        ax.set_title(f"Covariate Residualization (theta = {res.theta:.3f}, rho = {res.sample_correlation:.3f})")
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.legend()
        st.pyplot(fig)
        plt.close(fig)


def _render_bayesian_tab() -> None:
    st.subheader("Bayesian Beta-Binomial A/B Calculator")
    st.markdown(
        "Compute closed-form conjugate Beta posteriors, exact & Monte Carlo $P(B > A)$, "
        "credible intervals, and the **Expected Loss** decision rule."
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        vis_a = st.number_input("Control A Visitors", 10, 1_000_000, 5000, 100)
        conv_a = st.number_input("Control A Conversions", 0, int(vis_a), min(500, int(vis_a)), 5)
    with c2:
        vis_b = st.number_input("Variant B Visitors", 10, 1_000_000, 5000, 100)
        conv_b = st.number_input("Variant B Conversions", 0, int(vis_b), min(545, int(vis_b)), 5)
    with c3:
        prior_alpha = st.number_input("Prior alpha_0", 0.1, 500.0, 1.0, 0.5)
        prior_beta = st.number_input("Prior beta_0", 0.1, 500.0, 1.0, 0.5)
        loss_eps = st.number_input("Expected Loss Threshold (eps)", 0.0001, 0.05, 0.001, 0.0002, format="%.4f")

    res = analyze_bayesian_ab(
        visitors_a=int(vis_a),
        conversions_a=int(conv_a),
        visitors_b=int(vis_b),
        conversions_b=int(conv_b),
        prior_alpha=float(prior_alpha),
        prior_beta=float(prior_beta),
        loss_threshold=float(loss_eps),
        n_mc_samples=50_000,
        seed=42,
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("P(B > A) Exact", f"{res.prob_b_beats_a_exact * 100:.2f}%", f"MC: {res.prob_b_beats_a_mc * 100:.2f}%", delta_color="off")
    k2.metric("Expected Loss (Choose B)", f"{res.expected_loss_choosing_b * 100:.4f} pp")
    k3.metric("Expected Loss (Choose A)", f"{res.expected_loss_choosing_a * 100:.4f} pp")
    k4.metric("Recommended Action", res.decision)

    low = min(
        stats.beta.ppf(0.0005, res.post_alpha_a, res.post_beta_a),
        stats.beta.ppf(0.0005, res.post_alpha_b, res.post_beta_b),
    )
    high = max(
        stats.beta.ppf(0.9995, res.post_alpha_a, res.post_beta_a),
        stats.beta.ppf(0.9995, res.post_alpha_b, res.post_beta_b),
    )
    grid = np.linspace(low, high, 400)

    fig, ax = plt.subplots(figsize=(8.0, 3.8))
    pdf_a = stats.beta.pdf(grid, res.post_alpha_a, res.post_beta_a)
    pdf_b = stats.beta.pdf(grid, res.post_alpha_b, res.post_beta_b)
    ax.plot(grid * 100.0, pdf_a, color="#475569", lw=2.3, label=f"Control A (mean {res.mean_a*100:.2f}%)")
    ax.fill_between(grid * 100.0, pdf_a, color="#475569", alpha=0.22)
    ax.plot(grid * 100.0, pdf_b, color="#0D9488", lw=2.3, label=f"Variant B (mean {res.mean_b*100:.2f}%)")
    ax.fill_between(grid * 100.0, pdf_b, color="#0D9488", alpha=0.26)
    ax.set_xlabel("Conversion Rate (%)")
    ax.set_ylabel("Posterior Density")
    ax.set_title("Conjugate Beta Posterior Distributions")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend()
    st.pyplot(fig)
    plt.close(fig)

    st.caption(
        f"95% Credible Interval for Absolute Lift (B - A): "
        f"[{res.lift_ci[0]*100:+.3f} pp, {res.lift_ci[1]*100:+.3f} pp] | "
        f"Relative Lift Mean: {res.relative_lift_mean*100:+.2f}%"
    )


def _render_multiple_testing_tab() -> None:
    st.subheader("Multiple Testing Corrections (Holm-Bonferroni & Benjamini-Hochberg)")
    st.markdown(
        "Compare unadjusted rejections against **Holm-Bonferroni** (Family-Wise Error Rate control) "
        "and **Benjamini-Hochberg** (False Discovery Rate control) across multiple metrics or variants."
    )

    default_p = "0.0012, 0.0085, 0.0190, 0.0310, 0.0440, 0.0720, 0.1850, 0.4200, 0.6900, 0.8800"
    p_text = st.text_input("Comma-separated raw p-values", value=default_p)
    alpha = st.slider("Target alpha / FDR level", 0.01, 0.20, 0.05, 0.01, key="mt_alpha")

    try:
        p_vals = [float(x.strip()) for x in p_text.split(",") if x.strip()]
        holm = holm_bonferroni(p_vals, alpha=alpha)
        bh = benjamini_hochberg(p_vals, alpha=alpha)

        df = pd.DataFrame(
            {
                "Metric #": list(range(1, len(p_vals) + 1)),
                "Raw p-value": [round(p, 5) for p in p_vals],
                "Unadjusted Reject": [p <= alpha for p in p_vals],
                "Holm Adj p": [round(p, 5) for p in holm.adjusted_p_values],
                "Holm Reject (FWER)": holm.rejected,
                "BH Adj q": [round(p, 5) for p in bh.adjusted_p_values],
                "BH Reject (FDR)": bh.rejected,
            }
        )
        c1, c2, c3 = st.columns(3)
        c1.metric("Unadjusted Rejections", int(sum(p <= alpha for p in p_vals)))
        c2.metric("Holm-Bonferroni Rejections", holm.n_rejected)
        c3.metric("Benjamini-Hochberg Rejections", bh.n_rejected)
        st.dataframe(df, use_container_width=True, hide_index=True)
    except ValueError as exc:
        st.error(f"Invalid p-values input: {exc}")


def main() -> None:
    st.title("A/B Testing & Statistical Experimentation Lab")
    st.caption(
        "Power Analysis • Continuous Peeking vs. Group Sequential Testing • "
        "CUPED Variance Reduction • Bayesian Beta-Binomial Inference • Multiple Testing"
    )

    saved = _load_saved_metrics()
    if saved is not None:
        with st.sidebar:
            st.header("Verified Benchmark Highlights")
            k30 = saved["peeking_vs_sequential"]["sweep_by_looks"][-1]
            c75 = next(r for r in saved["cuped_variance_reduction"]["by_correlation"] if r["rho"] == 0.75)
            st.metric("Naive Peeking FPR (K=30)", f"{k30['naive_fpr'] * 100:.2f}%")
            st.metric("O'Brien-Fleming FPR (K=30)", f"{k30['obf_fpr'] * 100:.2f}%")
            st.metric("CUPED Variance Reduction (rho=0.75)", f"{c75['empirical_variance_reduction_pct']:.1f}%")
            st.caption(f"Deterministic seed = {saved['seed']} | Source: outputs/metrics.json")

    tabs = st.tabs(
        [
            "Power Calculator",
            "Peeking vs. Sequential",
            "CUPED Simulator",
            "Bayesian A/B",
            "Multiple Testing",
        ]
    )
    with tabs[0]:
        _render_power_tab()
    with tabs[1]:
        _render_peeking_tab()
    with tabs[2]:
        _render_cuped_tab()
    with tabs[3]:
        _render_bayesian_tab()
    with tabs[4]:
        _render_multiple_testing_tab()


if __name__ == "__main__":
    main()

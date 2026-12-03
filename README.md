# Interactive A/B Testing & Experimentation Lab

An end-to-end statistical experimentation engine, reproducible Monte Carlo benchmark suite, and interactive Streamlit workbench built to demonstrate both **rigorous experimental statistics** (power analysis, group sequential testing, CUPED variance reduction, Bayesian decision theory, and multiple testing control) and **disciplined software engineering** (vectorized NumPy/SciPy numerics, deterministic reproducibility, and automated `pytest` verification).

---

## Key Capabilities

1. **Sample Size & Power Analysis (`src/ab_engine.py`)**
   - Closed-form sample size and analytical power for **two-proportion z-tests** (binary conversion rates) and **two-sample Welch t-tests** (continuous metrics via the non-central $t$ distribution).
   - Built-in Monte Carlo power verification using exact binomial draws and Cochran's theorem sufficient statistics.
2. **Continuous Peeking / p-Hacking vs. Group Sequential Testing**
   - Exact two-sided **Lan–DeMets O'Brien–Fleming** and **Pocock** alpha-spending boundaries computed via Armitage–McPherson–Rowe Gauss–Legendre quadrature on the Brownian motion scale ($W_k = \sqrt{t_k} Z_k$).
   - Demonstrates how naive daily peeking inflates family-wise Type I error well beyond nominal $\alpha = 0.05$, while sequential boundaries strictly control it.
3. **CUPED Variance Reduction**
   - Implements Controlled-experiment Using Pre-Experiment Data (Deng et al., WSDM 2013):
     $$Y_{\text{CUPED}} = Y - \hat{\theta}(X - \bar{X}), \qquad \hat{\theta} = \frac{\widehat{\text{Cov}}_{\text{within}}(Y, X)}{\widehat{\text{Var}}_{\text{within}}(X)}$$
   - Empirically verifies the theoretical variance reduction factor $(1 - \rho^2)$, unbiasedness of the ATE estimator, statistical power lift, and equivalent sample size savings.
4. **Bayesian Beta–Binomial A/B Inference**
   - Closed-form conjugate Beta posteriors, exact numerical integration and Monte Carlo $P(B > A)$, 95% credible intervals for conversion rates and lift, and the **Expected Loss** decision rule ($\mathcal{L}(B) = \mathbb{E}[\max(p_A - p_B, 0)]$).
   - Includes a conjugate Expected Loss calibration benchmark comparing predicted posterior loss against realized regret.
5. **Multiple Testing Corrections**
   - Step-down **Holm–Bonferroni** (Family-Wise Error Rate control) and step-up **Benjamini–Hochberg** (False Discovery Rate control) with verified monotonicity and ordering invariants ($p_i \le q^{\text{BH}}_i \le \tilde{p}^{\text{Holm}}_i \le \min(1, m p_i)$).
6. **Interactive Streamlit Workbench (`app.py`)**
   - Five-tab interactive lab: Power Calculator, Peeking vs. Sequential Lab, CUPED Simulator, Bayesian A/B Calculator, and Multiple Testing Comparator.

---

## Verified Benchmark Results (`seed = 42`)

All numbers below are reproduced deterministically by `py -3 -m src.run_benchmarks` and stored verbatim in [`outputs/metrics.json`](outputs/metrics.json).

### 1. Analytical vs. Monte Carlo Power Verification (5,000 trials each, $\alpha = 0.05$, target power = $0.80$)

| Test Family | Specification | Sample Size / Arm | Total Traffic | Analytical Power | MC Empirical Power | Abs Diff |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Two-Proportion Z-Test | $p_A = 0.10$, $\text{MDE} = +0.015$ | 6,693 | 13,386 | 0.8000 | 0.7928 | 0.0072 |
| Two-Sample Welch t-Test | $\delta = 2.5$, $\sigma_A = 15.0$, $\sigma_B = 18.0$ | 691 | 1,382 | 0.8003 | 0.7984 | 0.0019 |

### 2. Continuous Peeking vs. Group Sequential Testing Under $H_0$ (3,000 trials/K, $\alpha = 0.05$)

| Interim Looks ($K$) | Naive Peeking FPR | O'Brien–Fleming FPR | Pocock FPR | Fixed-Horizon FPR |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 4.40% | 4.40% | 4.40% | 4.40% |
| 2 | 8.13% | 4.57% | 5.10% | 4.67% |
| 5 | 14.50% | 5.27% | 5.00% | 5.13% |
| 10 | 19.23% | 5.47% | 5.83% | 5.07% |
| 15 | 22.87% | 5.73% | 5.60% | 5.90% |
| 20 | 24.87% | 4.97% | 4.80% | 4.70% |
| 30 | 28.03% | 5.53% | 5.17% | 5.43% |

![Naive Peeking vs. Group Sequential Testing](outputs/figures/peeking_fpr_comparison.png)

### 3. CUPED Variance Reduction vs. Theoretical $(1 - \rho^2)$ (2,000 trials/$\rho$, $n = 500$/arm, $\delta = 0.10$)

Max absolute error between empirical and theoretical variance ratio across all 7 correlations: **0.0089**.

| Covariate Correlation ($\rho$) | Theoretical Ratio $(1 - \rho^2)$ | Empirical Ratio | Empirical Variance Reduction | Effective Sample Multiplier | Raw Welch Power | CUPED Power |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.00 | 1.0000 | 0.9991 | 0.09% | 1.00x | 33.15% | 33.20% |
| 0.20 | 0.9600 | 0.9591 | 4.09% | 1.04x | 35.70% | 35.80% |
| 0.40 | 0.8400 | 0.8472 | 15.28% | 1.18x | 37.20% | 40.90% |
| 0.60 | 0.6400 | 0.6449 | 35.51% | 1.55x | 35.90% | 49.95% |
| 0.75 | 0.4375 | 0.4376 | 56.24% | 2.28x | 35.55% | 66.60% |
| 0.85 | 0.2775 | 0.2864 | 71.36% | 3.49x | 36.65% | 84.30% |
| 0.90 | 0.1900 | 0.1941 | 80.59% | 5.15x | 34.75% | 94.05% |

![CUPED Variance Reduction and Power Gain](outputs/figures/cuped_variance_reduction.png)

### 4. Bayesian Beta–Binomial Showcase & Expected Loss Calibration

- **Showcase Experiment** (Control A: 500 / 5,000 vs. Variant B: 545 / 5,000, $\text{Beta}(1, 1)$ prior, $\varepsilon = 0.001$):
  - Posterior Means: $\mu_A = 0.10016$, $\mu_B = 0.10916$
  - Exact $P(B > A)$ = **92.93%** (Monte Carlo: **92.99%**)
  - Expected Loss (Choose B) = **0.000189** vs. Expected Loss (Choose A) = **0.009168** $\rightarrow$ Decision: **Ship B**
- **Expected Loss Calibration** (2,500 conjugate trials, $\text{Beta}(10, 190)$ prior, $n = 1{,}000$/arm):
  - Overall Mean Predicted Loss: **0.000747** vs. Overall Mean Realized Regret: **0.000708** (abs diff: **0.000039**)
  - Overall Decision Accuracy: **86.96%** (rising to **96.95%** when stopping at $\varepsilon \le 0.0005$), with empirical regret strictly below $\varepsilon$ at every threshold (`0.0005`, `0.001`, `0.002`, `0.005`).

![Bayesian Posteriors and Expected Loss Calibration](outputs/figures/bayesian_posterior_expected_loss.png)

### 5. Multiple Testing Control ($m = 20$ hypotheses, 2,500 trials, $\alpha = 0.05$)

- **Global Null FWER**: Unadjusted **63.24%** $\rightarrow$ Holm–Bonferroni **4.44%** (BH under global null: 4.52%).
- **Mixed Regime (5 true effects, 15 nulls)**: Unadjusted FDR **13.02%** $\rightarrow$ Benjamini–Hochberg FDR **3.71%** (power **72.92%**) vs. Holm–Bonferroni FDR **1.19%** (power **58.21%**).

---

## Project Structure

```text
ab-experimentation-lab/
├── app.py                     # 5-tab interactive Streamlit experimentation workbench
├── requirements.txt           # Minimal scientific Python dependencies
├── src/
│   ├── __init__.py
│   ├── ab_engine.py           # Core statistical inference & simulation engine
│   └── run_benchmarks.py      # Deterministic (seed=42) benchmark runner & figure generator
├── tests/
│   └── test_ab_engine.py      # Automated pytest verification suite
└── outputs/
    ├── metrics.json           # Exact benchmark metrics
    └── figures/
        ├── peeking_fpr_comparison.png
        ├── cuped_variance_reduction.png
        └── bayesian_posterior_expected_loss.png
```

---

## Quickstart

```bash
# Install dependencies
pip install -r requirements.txt

# Run deterministic Monte Carlo benchmarks and regenerate figures
python -m src.run_benchmarks

# Run the automated statistical verification suite
pytest -v

# Launch the interactive Streamlit Experimentation Lab
streamlit run app.py
```

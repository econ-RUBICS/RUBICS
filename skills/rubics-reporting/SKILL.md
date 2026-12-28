---
name: rubics-reporting
description: Turn RUBICS v2 Monte Carlo and Distributional Cost-Benefit Analysis simulation outputs and two-level sensitivity results into decision-ready executive summaries, business-case appendices, and risk-mitigation briefs. Use whenever asked to summarize, interpret, present, or write a report from RUBICS simulation results or sensitivity CSVs.
---

# rubics-reporting

Transform RUBICS v2 simulation outputs and two-level sensitivity tables into clear, decision-ready Cost-Benefit Analysis briefings for executives, policy makers, or investment committees.

## When to Use

- Writing an executive summary, business-case appendix, or decision memo from a RUBICS `.json` / `.xlsx` run
- Interpreting NPV distributions (Mean, P10/P50/P90, probability of viability) and BCR metrics for non-technical stakeholders
- Translating Line-Item and Model-Input sensitivity results into concrete risk-mitigation or data-collection priorities
- Explaining distributional equity impacts (Unweighted vs. Weighted NPV across stakeholders and regions)

## Workflow

### Step 1: Extract Core Quantitative Metrics

Run a short Python extraction script from `rubics_v2/` so every figure in the report is grounded directly in the simulation output:

```python
import numpy as np
from rubics.io_settings import load_json
from rubics.simulation import run_simulation
from rubics.results import ResultsOptions, compute_results_table, compute_scenario_npv
from rubics.sensitivity import compute_line_item_sensitivity, compute_input_sensitivity

cfg = load_json("path/to/model.json")
sim_run = run_simulation(cfg)

net_mode = "Yes" if len(sim_run.scenario_indices) > 1 else "No"
opts = ResultsOptions(net_of_scenario_0=net_mode, use_weights="Unweighted")
summary_df, table_text, *_ = compute_results_table(sim_run, opts)

for scn in sim_run.scenario_indices:
    if net_mode == "Yes" and scn == 0:
        continue
    npv = compute_scenario_npv(sim_run, scn, opts)
    p10, p50, p90 = np.percentile(npv, [10, 50, 90])
    prob_pos = 100.0 * float(np.mean(npv > 0.0))
    print(f"Scenario {scn} | Mean={np.mean(npv):,.2f} | P10={p10:,.2f} | P50={p50:,.2f} | P90={p90:,.2f} | P(NPV>0)={prob_pos:.1f}%")

    li_sens = compute_line_item_sensitivity(sim_run, scn, opts)
    in_sens = compute_input_sensitivity(sim_run, scn, opts)
    print("Top Line Items:\n", li_sens.table.head(5).to_string(index=False))
    print(f"Top Model Inputs (R^2={in_sens.r_squared}):\n", in_sens.table.head(5).to_string(index=False))
```

If `cfg.distribution_analysis.has_data()` is `True`, repeat with `use_weights="Weighted"` to capture the equity-weighted comparison.

### Step 2: Structure the Decision Brief

Organize the report into six concise sections:

1. **Executive Recommendation**: Open with a clear 2-3 sentence verdict naming the preferred option, Expected NPV, `P(NPV > 0)`, BCR, and whether the case is robust or conditional on managing a specific risk.
2. **Scenario Comparison Table**: Present a compact table across scenarios with Mean NPV, P10 / P50 / P90 NPV, `P(NPV > 0)`, BCR, and (if active) Distributionally Weighted NPV. State the base country, real price year, appraisal horizon (`n_periods`), discounting method, and whether figures are incremental (`Net of Scenario 0`) or absolute right below the table.
3. **Risk & Uncertainty Profile**: Explain what the distribution shape means in plain language:
   - Compare Mean vs. Median (P50) to highlight skewness (e.g., right-skewed capex overruns or rare catastrophic events pulling Mean below Median).
   - Quantify downside risk using P10 and `P(NPV > 0)`, noting what conditions produce negative-NPV outcomes.
4. **Key Value & Risk Drivers (Two-Level Sensitivity)**:
   - **Where uncertainty lands (Line Items)**: Cite the top 3-5 Benefit/Cost lines by exact Variance Share (%) and Conditional-Mean Swing ($).
   - **What drives it (Model Inputs)**: Cite the top 3-5 upstream drivers by Conditional-Mean Swing ($) and Spearman Rank (plus SRC when `R^2 >= 0.70`).
   - **Actionable next steps**: Map the top 2-3 drivers into concrete risk-mitigation measures (contracting, staging, insurance) or targeted research priorities (where narrowing uncertainty most improves decision confidence).
5. **Distributional & Equity Impacts** (include only when `distribution_analysis_settings` is active): Compare Unweighted vs. Weighted NPV, state the weighting basis (simple weights or isoelastic income parameter), and identify which stakeholder groups or geographic zones bear net costs versus net benefits.
6. **Key Assumptions & Limitations**: Bullet the modeling horizon, discount rate, simulation count and seed, major data sources, and any material unmonetized impacts.

### Step 3: Export Publication-Ready Charts (Optional)

When preparing a standalone document, deck, or appendix, render charts directly from the existing `SimulationRun` at 300+ DPI:

- NPV Histogram + CDF: `rubics.results.render_histo_cdf(ax_hist, ax_cdf, npv_vals, scenario)`
- Tornado Chart: `rubics.sensitivity.render_tornado_chart(ax, sens_result, metric="Conditional Mean ($)")`
- Nonlinearity / Event Scatter Plot: `rubics.sensitivity.render_scatter_plot(ax, in_sens, top_input_label)`

## Gotchas

- Always state explicitly whether NPV and BCR are **Incremental (Net of Scenario 0)** or **Absolute**; mixing the two creates misleading comparisons.
- Never report Expected (Mean) NPV alone - always pair it with P10, P50, P90, and `P(NPV > 0)` so asymmetric downside risk is visible.
- When Model-Input regression `R^2 < 0.70`, do not quote linear SRC dollar-per-SD figures as exact marginal effects; lead with Conditional-Mean ($) swings and Spearman Rank instead.
- If incremental costs in `Net of Scenario 0` mode are near zero or negative (cost-saving projects), BCR can become unstable or undefined - treat NPV and `P(NPV > 0)` as the primary decision metrics and explain why.

---
name: rubics-audit
description: Audit and peer-review RUBICS v2 (.json or .xlsx) Monte Carlo and Distributional Cost-Benefit Analysis models for economic, probabilistic, and structural flaws beyond basic syntax validation. Use whenever asked to review, QA, sanity-check, debug, or peer-review a RUBICS CBA settings file or its simulation assumptions.
---

# rubics-audit

Perform a structured economic, statistical, and structural peer review of an existing RUBICS v2 (or v1-compatible) `.json` or `.xlsx` Cost-Benefit Analysis model.

## When to Use

- Peer-reviewing or QA-checking a RUBICS `.json` or `.xlsx` model before publishing results or presenting a business case
- Diagnosing unexpected NPV, BCR, variance, or sensitivity results in a RUBICS simulation
- Checking whether probability distributions, temporal correlation (`PDF_rand_each_t`), base-case counterfactuals, and distributional weights are economically sound

## Audit Workflow

### Step 1: Run Automated Technical & Statistical Diagnostics

Load the file and run a quick Python diagnostic script from `rubics_v2/` to gather objective facts before reviewing assumptions:

```python
from rubics.io_settings import load_json, load_xlsx
from rubics.validation import validate_config
from rubics.distributions import pdf_mean_test
from rubics.simulation import run_simulation
from rubics.results import ResultsOptions, compute_results_table
from rubics.sensitivity import compute_line_item_sensitivity, compute_input_sensitivity

cfg = load_json("path/to/model.json")  # or load_xlsx(...)
errors = validate_config(cfg)
print("Validation errors:", errors)

# Check analytical means of all active PDFs
def audit_pdf(label, pdf):
    if pdf.is_active():
        m = pdf_mean_test(pdf)
        print(f"PDF | {label} | {pdf.pdf_type} | mean={m} | rand_each_t={pdf.rand_each_t}")

audit_pdf("Discount Rate", cfg.discount_rate.pdf)
for p in cfg.parameters:
    audit_pdf(f"Param:{p.id}", p.pdf)
for g in cfg.reference_prices.groups:
    audit_pdf(f"PriceGrp:{g.id}", g.pdf)
    for l in g.lines:
        audit_pdf(f"Price:{l.id}", l.pdf)
for s in cfg.scenarios:
    for g in s.groups:
        audit_pdf(f"Scn{s.scenario_index}/QtyGrp:{g.id}", g.pdf)
        for l in g.lines:
            audit_pdf(f"Scn{s.scenario_index}/Qty:{g.id}/{l.id}", l.pdf)
```

If `validate_config(cfg)` returns errors, report them as **Critical** blockers before running the simulation.

### Step 2: Audit Probabilistic & Statistical Integrity

Check every active `MC_PDF` for four common modeling errors:

- **Unintended mean drift (`pdf_mean_test`)**: Because RUBICS PDFs are multipliers, asymmetric distributions (Triangular, PERT, Log-normal, Log-logistic, Exponential) often have a mean different from `1.0`. Flag any multiplier PDF with `|mean - 1.0| > 0.05` unless it is explicitly justified (e.g., documented optimism bias or a raw-value distribution applied to a base value of `1.0`).
- **Temporal correlation (`PDF_rand_each_t`)**: `false` draws once per simulation and holds that multiplier constant across all periods (perfect inter-temporal correlation); `true` draws independently every period (variance averages out over time). Flag mismatches:
  - Capital costs, permanent demand shifts, or structural parameter uncertainty should usually be `false`.
  - Annual weather/yield shocks, recurring spot-price volatility, or independent annual maintenance noise should usually be `true`.
- **Stacked group + line PDFs**: RUBICS combines group and line multipliers additively via `(line_pdf + group_pdf - 1.0)`. If both the group and its child line have wide PDFs, their combined tail can cross below `0.0` (flipping a cost into a benefit). Flag any line where both parent group and child line have active PDFs.
- **Monte Carlo sample size**: Flag `n_simulations < 2000` when the user relies on extreme percentiles (`P5`, `P95`) or rare event models, since tail estimates will be noisy.

### Step 3: Audit Economic & CBA Soundness

Inspect the model's economic structure:

- **Scenario 0 counterfactual & Net-of-Scenario-0 alignment**: Confirm `scenario_0` represents a credible Base Case ("Do Nothing" / Business as Usual). Check whether `group_id`, `line_id`, and `group_value_type` match between `scenario_0` and `scenario_1+`; mismatched names break line-by-line `Net of Scenario 0` subtraction.
- **Sign conventions**: Costs and Benefits must be entered as positive quantities (RUBICS subtracts `Costs` from `Benefits`). Flag negative quantity expressions unless explicitly modeling a salvage credit or disbenefit.
- **Real vs. nominal consistency**: RUBICS CPI-adjusts `reference_prices` to the base `country` and `year`. Flag any quantity/parameter expression that also compounds general inflation when using a real discount rate (double-counting inflation).
- **Transfers & double-counting**: Watch for taxes, subsidies, tolls, or land-value capitalization counted as both a resource benefit and a stakeholder transfer. Flag transfers unless the model intentionally uses `distribution_analysis_settings` to evaluate equity impacts.
- **Horizon & discounting**: Check that `max_period + 1` matches the asset's economic life, check for missing residual/salvage value if asset life exceeds the horizon, and note whether Constant vs. Stepped/Gamma discounting fits the project's time horizon (30+ year horizons often warrant declining rates).

### Step 4: Audit Event Model & Distributional Weights

- **Event model**: Verify mutually exclusive outcomes cover the full probability space (e.g., an event with a single 10% "Storm" outcome and no "No Storm" complement will normalize `0.10 / 0.10 = 100%` probability!). Check `periods_without_repeat`, `max_repeats`, and `"<<<"` inheritance in `scenario_1+`.
- **Distributional analysis**: If `distribution_analysis_settings` is populated, check that every quantity line assigns a valid `stakeholder_group` and `geographic_zone` (untagged lines silently fall back to weight `1.0`). Check that `income_weighting_parameter` (elasticity) is reasonable (typically `0.5` to `1.5` in public economics) and compare Unweighted vs. Weighted NPV.

### Step 5: Run Sensitivity Sanity Checks

If the model passes validation, run `run_simulation(cfg)` and inspect `compute_line_item_sensitivity` and `compute_input_sensitivity` for the main project scenario:

- **Sign sanity**: Confirm Benefits correlate positively with NPV and Costs correlate negatively (unexpected sign flips often reveal a sign error or miswired reference price).
- **Concentration risk**: Flag if a single unverified or rough-guess input drives more than 70% of NPV variance; recommend targeted data collection or narrower elicitation for that input.
- **Nonlinearity check**: If Model-Input regression `r_squared < 0.70`, note that interactions, compounding, or discrete events are driving nonlinearity and rely on Spearman Rank, Conditional Mean, and Scatter Plots.

## Reporting Format

Deliver findings grouped into three severity tiers, citing exact IDs and scenario numbers:

1. **Critical** (breaks math, produces biased/wrong NPV, e.g., single-outcome event normalizing to 100%, sign errors, validation failures).
2. **Warning** (materially distorts uncertainty or comparability, e.g., unintended PDF mean drift, wrong `PDF_rand_each_t`, broken Scenario 0 alignment, untagged distributional lines).
3. **Advisory** (best-practice refinements, e.g., sample size, horizon/residual value, top sensitivity drivers to research further).

For every finding, state: (1) where it occurs, (2) why it matters, and (3) the concrete fix.

## Gotchas

- Never assume a non-unit PDF mean is an error without checking the base value: if a parameter's base expression is `"1.0"` and its PDF is `Uniform(10, 20)`, the author is intentionally using the PDF as a raw value rather than a multiplier.
- A single-outcome event in RUBICS normalizes its own weight to `1.0` (100% probability every period) because outcome weights are normalized across outcomes of that event; always verify a complementary "No Event" outcome exists when probability < 100%.

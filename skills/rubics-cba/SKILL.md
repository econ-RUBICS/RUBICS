---
name: rubics-cba
description: Build, validate, and run Monte Carlo and Distributional Cost-Benefit Analysis (CBA) settings files (.json) for RUBICS v2 (Random Uncertainty Benefit / Cost Simulator). Use whenever asked to design a probabilistic CBA model, convert project assumptions into a RUBICS settings file, or run headless RUBICS simulations and sensitivity analyses.
---

# rubics-cba

Use this skill to construct valid, runnable `.json` settings files for **RUBICS v2** (backward-compatible with RUBICS v1.0.0) and run headless simulations or sensitivity analyses.

## When to Use

- Building a new Monte Carlo or distributional Cost-Benefit Analysis in RUBICS
- Translating project assumptions, spreadsheets, or business cases into a RUBICS `.json` settings file
- Running headless RUBICS simulations, validating a model, or running two-level NPV sensitivity analysis

## 1. Professional Integrity & Economic Rigor

A CBA is only as credible as the honesty and rigor behind its assumptions. Apply these three standards to every model you build:

1. **Neutrality and objectivity (no preconceived outcomes).** Never construct, tune, or frame a CBA to justify a predetermined conclusion. Maintain a professionally neutral stance when selecting base values, probability distributions, discount rates, and counterfactuals, and avoid any temptation to favor one option over another.
2. **Full transparency in `comments` and user disclosure.** Use the `comments` field on discount rates, functions, parameters, reference prices, and quantity lines to record data sources, derivation logic, and assumptions in enough detail for an independent third-party reviewer to understand and verify every choice. Whenever you infer or assume a value that the user did not explicitly specify in order to complete a required field, you must explicitly list and disclose those assumed values to the user when delivering the file.
3. **Economic CBA best practice and competing assumptions.** Ground all assumptions and interpretations of user-provided data in established economic CBA theory and best practice (opportunity cost, credible "Do Nothing" counterfactuals, real vs. nominal consistency, no double-counting of transfers, and appropriate treatment of uncertainty and discounting). Whenever plausible competing assumptions exist (such as alternative discount rates, demand elasticities, or attribution rules), flag them both in the relevant `comments` field inside the settings file and directly in your response to the user.

## 2. Core Modeling Rules

Keep these five RUBICS rules in mind before writing a `.json` file:

1. **PDFs are multipliers (usually centered around `1.0`), not raw values.**
   RUBICS multiplies the base expression, price, or quantity by the sampled PDF value:
   - Parameter: `base_value * param_pdf`
   - Price: `(line_pdf + group_pdf - 1.0) * real_adjusted_price`
   - Quantity: `(line_pdf + group_pdf - 1.0) * quantity_expression`
   - Set `MC_PDF: "None"` for deterministic items. To sample directly from a raw distribution (e.g., Uniform 80 to 120), set the base value/expression to `"1.0"` and put the raw bounds in the PDF, or keep the base value at `100` and use a multiplier PDF centered at `1.0` (e.g., Uniform `0.8` to `1.2`).
2. **`country` is a full economy name; `currency` is an ISO-3 code.**
   In `reference_prices`, use `"country": "Australia"` (or `"United States"`, `"United Kingdom"`, etc., matching `data/econ_codes.csv`), while each `price_line_N` uses `"currency": "AUS"` (or `"USA"`, `"GBR"`, etc.).
3. **Period ranges are 0-indexed and inclusive (`"start,end"`).**
   - `"0,0"` = Year 0 only (e.g., upfront capital cost).
   - `"1,19"` = Years 1 through 19 inclusive (20-year horizon = periods `0` to `19`).
   - `"..."` = from the previous range's end through the final simulation period.
   - Total `n_periods` is automatically inferred as `max_referenced_period + 1`.
   - Every `period_range` list must have the exact same length as its paired `value`, `quantity`, or `outcome_weight` list.
4. **Scenario 0 is the Base Case ("Do Nothing" / counterfactual).**
   For `Net of Scenario 0` comparisons to match line items across scenarios, keep the same `group_id` (`ID`), `line_id` (`ID`), and `group_value_type` (`"Costs"` or `"Benefits"`) in `scenario_0` and `scenario_1+`.
5. **Safe expression syntax.**
   Expressions in `parameters` and `quantity_scenarios` can reference `t` (period index `0..T`), any defined parameter `ID`, any custom function `ID(x)`, arithmetic (`+`, `-`, `*`, `/`, `**`), and NumPy-backed math functions: `min`, `max`, `abs`, `fabs`, `ceil`, `floor`, `trunc`, `exp`, `expm1`, `log`, `pow`, `sqrt`, `clip`, `pi`, `e`. Avoid circular parameter references.

## 3. Top-Level JSON Schema

A RUBICS `.json` settings file has 8 top-level keys (1-indexed for groups, lines, parameters, functions, and events; 0-indexed for scenarios):

```json
{
  "monte_carlo_settings": {
    "seed": 42,
    "n_simulations": 5000
  },
  "discount_rate_settings": { ... },
  "distribution_analysis_settings": { ... },
  "functions": { ... },
  "parameters": { ... },
  "reference_prices": { ... },
  "event_model": { ... },
  "quantity_scenarios": { ... }
}
```

### 3.1 `discount_rate_settings`

Supported `discounting_method` values (rates are in percentage points, e.g. `7.0` for 7%):

- **`"Constant"`**: `{"discounting_method": "Constant", "discount_rate": 7.0, "MC_PDF": "None", "comments": "..."}`
- **`"Stepped"`**: `{"discounting_method": "Stepped", "dr_step_range": ["0,29", "30,49"], "dr_step_rates": [7.0, 4.0], "dr_step_thereafter": 3.0, "MC_PDF": "None", "comments": "..."}`
- **`"Gamma time declining"`**: `{"discounting_method": "Gamma time declining", "discount_rate": 7.0, "discount_rate_sigma": 2.0, "MC_PDF": "None", "comments": "..."}`

### 3.2 `distribution_analysis_settings` (Optional)

Leave `{}` if unweighted, or specify either:

- **Simple weight matrix** (`simple_weight_matrix`): 2D table where row 0 is `["", "<Geo1>", "<Geo2>", ...]` and subsequent rows are `["<Stakeholder>", w1, w2, ...]`.
- **Isoelastic income-derived weights** (`subgroup_average_income`): same 2D table format with average subgroup incomes, plus `"population_average_income"` (float) and `"income_weighting_parameter"` (elasticity >= 0).

### 3.3 `functions` (Optional)

1D interpolated lookup curves (`function_1`, `function_2`, ...):

```json
{
  "function_1": {
    "ID": "demand_curve",
    "x_values": [0, 5, 10, 20],
    "y_values": [100, 140, 175, 200],
    "interpolation_method": "Linear",
    "smoothing_parameter": 0.0,
    "comments": "Source and rationale for lookup curve"
  }
}
```

Valid `interpolation_method` values: `"Nearest"`, `"Previous"`, `"Next"`, `"Linear"`, `"Cubic spline"`, `"Akima"`, `"Smoothed cubic spline"`. For spline/Akima methods, `x_values` must be strictly increasing.

### 3.4 `parameters` (Optional)

Reusable stochastic or time-varying variables (`parameter_1`, `parameter_2`, ...):

```json
{
  "parameter_1": {
    "ID": "growth_rate",
    "period_range": ["0,19"],
    "value": ["0.02"],
    "MC_PDF": "PERT",
    "PDF_min": 0.5,
    "PDF_mode": 1.0,
    "PDF_max": 1.5,
    "PDF_rand_each_t": false,
    "comments": "Source, assumption rationale, and any competing views"
  }
}
```

### 3.5 `reference_prices`

Unit prices automatically CPI-adjusted and currency-converted to the base `country` and `year`:

```json
{
  "country": "Australia",
  "year": 2024,
  "currency_conversion_range": "5 years",
  "currency_conversion_measure": "Median",
  "price_group_1": {
    "ID": "Capital & Operating",
    "MC_PDF": "None",
    "price_line_1": {
      "ID": "Capex Unit",
      "units": "$ / unit",
      "nominal_value": 1000000,
      "currency": "AUS",
      "value_year": 2024,
      "adjustment_factor": 1.0,
      "MC_PDF": "Triangular",
      "PDF_min": 0.85,
      "PDF_mode": 1.0,
      "PDF_max": 1.30,
      "PDF_rand_each_t": false,
      "comments": "Source, basis of unit price, and rationale for PDF bounds"
    }
  }
}
```

- `currency_conversion_range`: `"1 year"`, `"2 years"`, `"5 years"`, `"10 years"`, `"20 years"`, or `"All dates"`.
- `currency_conversion_measure`: `"Median"` or `"Mean"`.

### 3.6 `event_model` (Optional)

Discrete probabilistic events (`event_1`, ...) with mutually exclusive outcomes (`outcome_1`, ...) whose weights normalize to probabilities per period. Use `"<<<"` in `scenario_1+` to inherit from `scenario_0`. List upstream `outcome_id` strings in `event_depends` (or `[]` if independent).

### 3.7 `quantity_scenarios`

Required (`scenario_0` = Base Case; `scenario_1`, `scenario_2`, ... = Project alternatives). Inside each scenario, define `quantity_group_1` (`ID`, `group_value_type`: `"Costs"` or `"Benefits"`, `MC_PDF`) and `quantity_line_1` (`ID`, `value` matching a Reference Price ID, `stakeholder_group`, `geographic_zone`, `period_range`, `quantity`, `MC_PDF`, `outcome_dependency` = `"None"` or an event `outcome_id`, `comments`).

## 4. Probability Distribution (`MC_PDF`) Reference

All PDFs accept `"PDF_rand_each_t": false` (one draw per simulation) or `true` (independent draw per period). Any numeric parameter may also be a string referencing a Parameter ID.

| `MC_PDF` | Required Keys | Constraints |
| :--- | :--- | :--- |
| `"None"` | (none) | Deterministic multiplier = `1.0` |
| `"Uniform"` | `PDF_min`, `PDF_max` | `min < max` |
| `"Bounded normal-like"` | `PDF_min`, `PDF_max` | `min < max` (Beta(5,5) scaled to `[min, max]`) |
| `"Triangular"` | `PDF_min`, `PDF_mode`, `PDF_max` | `min <= mode <= max`, `min < max` |
| `"PERT"` | `PDF_min`, `PDF_mode`, `PDF_max` | `min <= mode <= max`, `min < max` |
| `"Folded normal"` | `PDF_mean`, `PDF_stdev` | `stdev > 0` |
| `"Truncated normal"` | `PDF_min`, `PDF_max`, `PDF_mean`, `PDF_stdev` | `min < max`, `stdev > 0` |
| `"Exponential"` | `PDF_lambda` | `lambda > 0` |
| `"Log-logistic"` | `PDF_shape`, `PDF_median` | `shape > 0`, `median > 0` |
| `"Log-normal"` | `PDF_mean`, `PDF_stdev` | `stdev > 0` (natural-log mean and stdev) |
| `"Custom Kinked PDF"` | `PDF_Xs`, `PDF_Ys` | Lists of >= 2 points; `PDF_Ys >= 0` |

## 5. Workflow: Build, Validate, and Run

1. Draft the `.json` file using `n_simulations: 5000` (or `10000+` for final runs) and an explicit `seed`, documenting sources, assumptions, and competing views in `comments` fields throughout.
2. Validate and run headlessly from `rubics_v2/`:

   ```bash
   python run_rubics.py --run path/to/model.json --net-base
   ```

   Add `--weighted` if `distribution_analysis_settings` is populated, `--measure P50` (or `P5`..`P95`, `Average`), or `--export-csv results.csv`.
3. For programmatic validation and two-level NPV sensitivity analysis in Python:

   ```python
   from rubics.io_settings import load_json
   from rubics.validation import validate_config
   from rubics.simulation import run_simulation
   from rubics.results import ResultsOptions, compute_results_table
   from rubics.sensitivity import compute_line_item_sensitivity, compute_input_sensitivity

   cfg = load_json("path/to/model.json")
   errors = validate_config(cfg)
   assert not errors, errors

   sim_run = run_simulation(cfg)
   opts = ResultsOptions(net_of_scenario_0="Yes")
   summary_df, table_text, *_ = compute_results_table(sim_run, opts)
   line_sens = compute_line_item_sensitivity(sim_run, scenario=1, options=opts)
   input_sens = compute_input_sensitivity(sim_run, scenario=1, options=opts)
   ```

## 6. Pre-Delivery Sanity Check

Before running final results or handing a generated `.json` file to the user, verify these six high-risk items:

1. **Zero validation errors**: Confirm `validate_config(cfg)` returns `[]` (no missing IDs, broken references, invalid period ranges, or circular dependencies).
2. **PDF mean drift (`pdf_mean_test`)**: Check every active multiplier PDF with `rubics.distributions.pdf_mean_test(pdf)`. Confirm any deviation from `1.0` (e.g., `|mean - 1.0| > 0.05`) is intentional (such as optimism bias or a raw-value distribution applied to a base value of `1.0`).
3. **Temporal correlation (`PDF_rand_each_t`)**: Confirm persistent uncertainties (capex, permanent demand shifts) use `false` and independent annual shocks (weather, spot-price noise) use `true`.
4. **Event probability completeness**: Confirm every probabilistic event with probability < 100% includes a complementary "No Event" outcome (a single-outcome event normalizes its weight to 100%).
5. **Sign & Base-Case alignment**: Confirm Costs and Benefits are entered as positive quantities, and that `scenario_0` and `scenario_1+` share matching `group_id`, `line_id`, and `group_value_type` whenever `Net of Scenario 0` is used.
6. **Audit trail & disclosure**: Confirm all key `comments` fields explain data sources and assumptions for third-party review, and explicitly list any LLM-inferred assumptions and plausible competing assumptions in your reply to the user.

For formal peer review or high-stakes business cases, recommend a full economic and probabilistic audit (e.g., via `rubics-audit`) after the initial run.

## Gotchas

- Enter both Costs and Benefits as **positive quantities**; RUBICS subtracts Costs from Benefits when computing NPV.
- Never pass an ISO-3 code (like `"AUS"`) into `reference_prices.country` - it requires the full economy name (e.g., `"Australia"`).
- Always run `validate_config(cfg)` before simulating so missing IDs, broken references, invalid period ranges, or circular dependencies are caught immediately.

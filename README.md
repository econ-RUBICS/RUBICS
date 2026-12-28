# RUBICS v2 — Random Uncertainty Benefit / Cost Simulator

RUBICS v2 is a modular refactor of RUBICS v1.0.0 ("Star") that separates the Monte Carlo Cost-Benefit Analysis engine from the desktop GUI, migrates the UI to open-source **FreeSimpleGUI**, fixes v1 bugs, adds pre-flight model validation, and maintains full backward compatibility with v1 `.json` and `.xlsx` settings files.

## Project Structure

```text
rubics_v2/
├── run_rubics.py                 # Entry point (desktop GUI or headless CLI)
├── RUBICS_v2.spec                # PyInstaller spec for standalone Windows builds
├── requirements.txt
├── pyproject.toml
├── CHANGELOG.md                  # Release notes for v2.0.0
├── LICENSE                       # GNU General Public License v3.0
├── examples/                     # Self-contained sample models (demo_1.json, demo_1_exl.xlsx)
├── data/                         # Bundled macro data & app icon
│   ├── cpi.csv
│   ├── exchr.csv
│   ├── econ_codes.csv
│   └── RUBICS ICON.ico
├── rubics/
│   ├── models.py                 # Typed dataclasses for the full CBA configuration
│   ├── validation.py             # Pre-flight model validation (references, syntax, cycles)
│   ├── io_settings.py            # v1-compatible .json & .xlsx loader and .json exporter
│   ├── macro_data.py             # CPI, exchange rates, country codes, World Bank API
│   ├── distributions.py          # All 10 PDFs, analytical mean test, Custom Kinked PDF
│   ├── expressions.py            # Piecewise period-range evaluator & 1D interpolators
│   ├── discounting.py            # Constant, Stepped, and Gamma time-declining discount factors
│   ├── distribution_analysis.py  # Simple & isoelastic income-derived weight matrices
│   ├── event_model.py            # Probabilistic event-outcome chains, cooldowns & repeat caps
│   ├── simulation.py             # Headless Monte Carlo CBA simulation engine
│   ├── results.py                # NPV/BCR aggregation, point-median percentiles, plots, CSV export
│   ├── sensitivity.py            # Two-level NPV sensitivity analysis (tornado & scatter plots)
│   └── gui/
│       ├── app.py                # Main FreeSimpleGUI 7-tab application (with File -> New & reset)
│       ├── popups.py             # PDF settings, weight matrices, function & quantity plot modals
│       ├── event_builder.py      # Event Model Builder modal
│       └── results_window.py     # Interactive results & sensitivity analysis viewer window
├── skills/
│   ├── rubics-cba/
│   │   └── SKILL.md              # AI Agent Skill for authoring & running RUBICS .json models
│   ├── rubics-audit/
│   │   └── SKILL.md              # AI Agent Skill for auditing & peer-reviewing RUBICS models
│   └── rubics-reporting/
│       └── SKILL.md              # AI Agent Skill for executive CBA & sensitivity reporting
└── tests/
    ├── test_distributions.py
    ├── test_simulation.py
    ├── test_validation.py        # Validation & analytical NPV/BCR parity tests
    └── test_sensitivity.py       # Two-level sensitivity, variance share & plot tests
```

## Setup

```bash
cd rubics_v2
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

`rubics_v2/data/` bundles `cpi.csv`, `exchr.csv`, `econ_codes.csv`, and `RUBICS ICON.ico`, so `rubics_v2` is completely self-contained for GitHub repositories and standalone builds.

## Running

- **Desktop GUI**:
  ```bash
  python run_rubics.py
  ```
- **Headless CLI** (great for batch runs, AI skills, or peer review):
  ```bash
  python run_rubics.py --run examples/demo_1.json --weighted --net-base --sensitivity
  ```
- **Test suite**:
  ```bash
  pytest
  ```

## Building a Standalone Windows Executable

With PyInstaller installed (`pip install pyinstaller`), run:

```bash
pyinstaller RUBICS_v2.spec
```

The spec bundles `data/` and `RUBICS ICON.ico` automatically, and `macro_data.py` resolves bundled data paths via `sys._MEIPASS`.

## Key v1 Bugs Fixed & Improvements in v2

1. Removed the hardcoded `D:/Local Account/.../BUS505/Parameters/{par}.csv` write inside the simulation loop.
2. Fixed JSON export bugs (`extract_pdf_settings` argument order, `simpe_DA` typo, off-by-one event outcome loop, scenario description overwrite, mismatched `functions`/`parameters`/`value`/`smoothing_parameter` keys, and missing `discounting_method` for Stepped/Gamma).
3. Fixed Excel loader key mismatches (`discount_rate_sigma`, `dr_step_thereafter`, `PDF_stdev`, and `NaN` cells in `event_depends`).
4. Fixed Stepped and Gamma discounting crash where `dr_base_array[0][0] = 0` failed on 1D arrays.
5. Fixed `All dates` vs `All Dates` case mismatch in exchange-rate lookups.
6. Fixed `Price/Units` display in Quantity Scenarios to look up the selected Reference Price ID instead of indexing by quantity `[grp, lin]`.
7. Fixed `Custom Kinked PDF` analytical mean, closed-form inverse CDF sampling (faster & exact), and parameterized kink point indexing.
8. Fixed `function_popup` parsing x/y points as floats instead of integers, and fixed `outcome_array_line` to avoid mutating weights in place and to cover the final period in cooldown slices.
9. Migrated GUI from commercial `PySimpleGUI` v5 to open-source `FreeSimpleGUI`.
10. Added `File -> New` and automatic window reset before loading `.json`/`.xlsx` files so smaller files never leave orphan rows behind.
11. Added pre-flight model validation (`rubics/validation.py`) wired into both the CLI and GUI to catch missing IDs, broken references, invalid expressions, and circular event dependencies before running a simulation.
12. Implemented two-level NPV **Sensitivity Analysis** (`rubics/sensitivity.py` and the new `Sensitivity Analysis` tab in the Results window) covering both **Line Items** (exact covariance variance share, standardized impact, Spearman rank, conditional-mean swing) and **Model Inputs** (Spearman rank, standardized regression SRC with $R^2$, mapped $/SD impact, conditional-mean swing), with interactive Tornado Charts, Scatter Plots, and CSV export.
13. Added an AI Agent Skill (`skills/rubics-cba/SKILL.md`) documenting the exact `.json` schema, PDF multiplier semantics, expression syntax, validation rules, and CLI/Python workflow so LLMs can author and run valid RUBICS models.

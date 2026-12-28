# Changelog

All notable changes to RUBICS (Random Uncertainty Benefit / Cost Simulator) are documented in this file.

## [2.0.0] - 2026-12-26

### Architecture & UI
- Refactored the monolithic 3,942-line `RUBICS.py` script into a clean, modular Python package (`rubics/` core engine separated from `rubics/gui/`).
- Migrated the desktop GUI from commercial `PySimpleGUI` v5 to open-source **FreeSimpleGUI**.
- Maintained full backward compatibility with v1.0.0 `.json` and `.xlsx` settings files.
- Added headless CLI mode (`python run_rubics.py --run <file>`) supporting `--measure`, `--weighted`, `--net-base`, `--sensitivity`, `--export-sensitivity-dir`, `--export-csv`, and `--export-json`.
- Made `rubics_v2/` fully self-contained with bundled `data/` (`cpi.csv`, `exchr.csv`, `econ_codes.csv`, `RUBICS ICON.ico`), `examples/` (`demo_1.json`, `demo_1_exl.xlsx`), `pyproject.toml`, `LICENSE` (GPLv3), and `RUBICS_v2.spec` (PyInstaller support with `sys._MEIPASS` resolution).

### New Features
- **Two-Level NPV Sensitivity Analysis** (`rubics/sensitivity.py` and the new **Sensitivity Analysis** tab in the Results window), informed by Frey & Patil (2002):
  - **Level 1 — Line Items**: Exact covariance-based Variance Share (%) summing to 100%, Standardized Impact (SD/SD), Spearman Rank correlation, and Conditional-Mean NPV Swing ($).
  - **Level 2 — Model Inputs**: Automatically extracts all uncertain upstream drivers (effective annual discount rate, parameters, reference prices, quantity multipliers, and event outcome counts) and computes Spearman Rank, SVD-backed Standardized Regression Coefficients (SRC) with model $R^2$ and Mapped $/SD impact, and Conditional-Mean Swing ($).
  - Interactive **Tornado Charts**, **Scatter Plot** drill-down (with linear trendline and Spearman $\rho$), high-DPI graph export, and CSV export.
- **Pre-Flight Model Validation** (`rubics/validation.py`): Checks simulation bounds, duplicate/missing IDs, broken price/event/stakeholder/location references, period-range syntax, PDF parameter constraints, and circular parameter dependencies in both CLI and GUI before running.
- **Clean `File -> New` & Auto-Reset on Load**: Rebuilds the GUI cleanly when starting a new model or loading `.json`/`.xlsx` files so smaller models never leave orphan rows behind.
- **AI Agent Skills** (`skills/`): Added `rubics-cba` (with Professional Integrity & Economic Rigor standards and Pre-Delivery Sanity Check), `rubics-audit` (economic & probabilistic peer review), and `rubics-reporting` (executive decision briefs).
- **Automated Test Suite** (`tests/`): 22 unit, analytical parity, validation, sensitivity, and end-to-end tests runnable via `pytest`.

### Bug Fixes from v1.0.0
- Removed hardcoded `D:/Local Account/.../BUS505/Parameters/{par}.csv` file write inside the simulation loop.
- Fixed JSON export bugs (`extract_pdf_settings` argument order, `simpe_DA` typo, off-by-one event outcome loop, scenario description overwrite, mismatched `functions`/`parameters`/`value`/`smoothing_parameter` keys, and missing `discounting_method` for Stepped/Gamma).
- Fixed Excel loader key mismatches (`discount_rate_sigma`, `dr_step_thereafter`, `PDF_stdev`, and `NaN` cells in `event_depends`).
- Fixed Stepped and Gamma discounting crash where `dr_base_array[0][0] = 0` failed on 1D arrays.
- Fixed `All dates` vs `All Dates` case mismatch in exchange-rate lookups.
- Fixed `Price/Units` display in Quantity Scenarios to look up the selected Reference Price ID rather than indexing by quantity `[grp, lin]`.
- Fixed `Custom Kinked PDF` analytical mean, closed-form inverse CDF sampling, and parameterized kink point indexing.
- Fixed `function_popup` parsing x/y coordinates as floats instead of integers, and fixed `outcome_array_line` in-place weight mutation and final-period cooldown slicing.
- Fixed pandas 3.x deprecation warning by removing `inplace=True` in `DataFrame.sort_index`.

## [1.0.0 "Star"] - 2024-06-09
- Legacy single-file release (`RUBICS.py`).

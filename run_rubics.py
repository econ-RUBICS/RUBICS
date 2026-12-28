"""Entry point for RUBICS v2 (GUI or headless CLI mode)."""

from __future__ import annotations

import argparse
from pathlib import Path

from rubics.io_settings import load_json, load_xlsx, save_json
from rubics.macro_data import MacroDataStore
from rubics.results import ResultsOptions, compute_results_table, export_simulations_csv
from rubics.sensitivity import (
    compute_input_sensitivity,
    compute_line_item_sensitivity,
    export_sensitivity_csv,
    format_sensitivity_table,
)
from rubics.simulation import run_simulation
from rubics.validation import validate_config


def main() -> None:
    parser = argparse.ArgumentParser(
        description="RUBICS v2 — Random Uncertainty Benefit / Cost Simulator"
    )
    parser.add_argument(
        "--run",
        type=str,
        default=None,
        help="Run a .json or .xlsx settings file headlessly and print the CBA summary table.",
    )
    parser.add_argument(
        "--measure",
        type=str,
        default="Average",
        help="Summary measure for headless mode (Average, P5..P95). Default: Average.",
    )
    parser.add_argument(
        "--weighted",
        action="store_true",
        help="Apply distributional weights in headless mode.",
    )
    parser.add_argument(
        "--net-base",
        action="store_true",
        help="Show scenarios 1+ net of Scenario 0 in headless mode.",
    )
    parser.add_argument(
        "--sensitivity",
        action="store_true",
        help="Print two-level NPV sensitivity tables (Line Items & Model Inputs) in headless mode.",
    )
    parser.add_argument(
        "--export-sensitivity-dir",
        type=str,
        default=None,
        help="Optional directory to export sensitivity CSVs (implies --sensitivity).",
    )
    parser.add_argument(
        "--export-csv",
        type=str,
        default=None,
        help="Optional CSV path to export full simulation data in headless mode.",
    )
    parser.add_argument(
        "--export-json",
        type=str,
        default=None,
        help="Optional JSON path to save normalized settings in headless mode.",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=None,
        help="Optional folder containing cpi.csv, exchr.csv, and econ_codes.csv.",
    )
    args = parser.parse_args()

    if args.run:
        in_path = Path(args.run)
        cfg = load_xlsx(in_path) if in_path.suffix.lower() == ".xlsx" else load_json(in_path)
        errors = validate_config(cfg)
        if errors:
            print("Configuration validation failed:")
            for err in errors:
                print(f"  - {err}")
            raise SystemExit(1)
        macro = MacroDataStore(args.data_dir)
        sim_run = run_simulation(cfg, macro)
        opts = ResultsOptions(
            measure=args.measure,
            use_weights="Weighted" if args.weighted else "Unweighted",
            net_of_scenario_0="Yes" if args.net_base else "No",
        )
        _, table_text, _, _, _ = compute_results_table(sim_run, opts)
        print(table_text)

        if args.sensitivity or args.export_sensitivity_dir:
            out_dir = Path(args.export_sensitivity_dir) if args.export_sensitivity_dir else None
            if out_dir is not None:
                out_dir.mkdir(parents=True, exist_ok=True)

            target_scns = [
                s for s in sim_run.scenario_indices
                if not (args.net_base and len(sim_run.scenario_indices) > 1 and s == 0)
            ]
            for scn in target_scns:
                li_res = compute_line_item_sensitivity(sim_run, scn, opts)
                in_res = compute_input_sensitivity(sim_run, scn, opts)
                print("\n" + "=" * 78)
                print(format_sensitivity_table(li_res))
                print("\n" + "-" * 78)
                print(format_sensitivity_table(in_res))
                if out_dir is not None:
                    export_sensitivity_csv(li_res, out_dir / f"sensitivity_scn{scn}_line_items.csv")
                    export_sensitivity_csv(in_res, out_dir / f"sensitivity_scn{scn}_model_inputs.csv")
            if out_dir is not None:
                print(f"\nExported sensitivity CSVs to {out_dir}")

        if args.export_csv:
            export_simulations_csv(sim_run, args.export_csv)
            print(f"\nExported simulations to {args.export_csv}")
        if args.export_json:
            save_json(cfg, args.export_json)
            print(f"Saved settings JSON to {args.export_json}")
    else:
        from rubics.gui.app import RubicsApp

        app = RubicsApp(data_dir=args.data_dir)
        app.run()


if __name__ == "__main__":
    main()

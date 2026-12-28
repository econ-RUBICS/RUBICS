"""CBA results aggregation, point-median percentiles, histogram/CDF plotting, and CSV export."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .simulation import SimulationRun


MEASURE_PERCENTILES: dict[str, int] = {
    "P5": 5,
    "P10": 10,
    "P20": 20,
    "P30": 30,
    "P40": 40,
    "P50": 50,
    "P60": 60,
    "P70": 70,
    "P80": 80,
    "P90": 90,
    "P95": 95,
}


@dataclass
class ResultsOptions:
    measure: str = "Average"
    use_weights: str = "Unweighted"  # "Unweighted" or "Weighted"
    net_of_scenario_0: str = "No"  # "No" or "Yes"
    distribution_segments: list[tuple[str, str]] | None = None  # None means All
    bcr_denominator: str = "All"


def _prepare_filtered_table(sim_run: SimulationRun, options: ResultsOptions) -> pd.DataFrame:
    df = sim_run.quantity_stream_table[
        [
            "scenario",
            "group_id",
            "line_id",
            "type",
            "value",
            "stakeholder",
            "geography",
            "weight",
            "discounted_total_value",
        ]
    ].copy()

    if options.distribution_segments is not None:
        seg_set = set(options.distribution_segments)
        mask = [
            (stk, geo) in seg_set for stk, geo in zip(df["stakeholder"], df["geography"])
        ]
        df = df.loc[mask].copy()

    # Add zero-value sentinel rows per scenario so Costs & Benefits always exist in pivots
    null_rows = []
    for scn in sim_run.scenario_indices:
        null_rows.append(
            {
                "scenario": scn,
                "group_id": "",
                "line_id": "",
                "type": "Costs",
                "value": "",
                "stakeholder": "",
                "geography": "",
                "weight": 1.0,
                "discounted_total_value": np.zeros(sim_run.n_simulations, dtype=float),
            }
        )
        null_rows.append(
            {
                "scenario": scn,
                "group_id": "",
                "line_id": "",
                "type": "Benefits",
                "value": "",
                "stakeholder": "",
                "geography": "",
                "weight": 1.0,
                "discounted_total_value": np.zeros(sim_run.n_simulations, dtype=float),
            }
        )
    df = pd.concat([df, pd.DataFrame.from_records(null_rows)], ignore_index=True)

    if options.net_of_scenario_0 == "Yes":
        scn0 = df.loc[df["scenario"] == 0, ["group_id", "line_id", "type", "discounted_total_value"]].rename(
            columns={"discounted_total_value": "discounted_total_value_0"}
        )
        df = pd.merge(df, scn0, how="left", on=["group_id", "line_id", "type"])
        df["discounted_total_value"] = [
            cur - base if isinstance(base, np.ndarray) else cur
            for cur, base in zip(df["discounted_total_value"], df["discounted_total_value_0"])
        ]

    if options.use_weights == "Weighted":
        df["discounted_total_value"] = [
            arr * float(w) for arr, w in zip(df["discounted_total_value"], df["weight"])
        ]

    return df


def compute_results_table(
    sim_run: SimulationRun,
    options: ResultsOptions | None = None,
) -> tuple[pd.DataFrame, str, int, int, bool]:
    """Compute the summary CBA table and formatted text display.

    Returns:
        (pivot_df, formatted_text, height_lines, width_chars, bcr_fell_back)
    """
    opts = options or ResultsOptions()
    df = _prepare_filtered_table(sim_run, opts)
    fallback_bcr = False

    if opts.measure == "Average":
        df["calc_total"] = [float(np.mean(x)) for x in df["discounted_total_value"]]
    else:
        # Sort each scenario's simulations by total NPV, then take a +/-1% window median
        raw_orders: dict[int, np.ndarray] = {}
        for scn in sim_run.scenario_indices:
            ben = df.loc[(df["scenario"] == scn) & (df["type"] == "Benefits"), "discounted_total_value"]
            cst = df.loc[(df["scenario"] == scn) & (df["type"] == "Costs"), "discounted_total_value"]
            ben_sum = np.sum(ben.tolist(), axis=0) if len(ben) else np.zeros(sim_run.n_simulations)
            cst_sum = np.sum(cst.tolist(), axis=0) if len(cst) else np.zeros(sim_run.n_simulations)
            raw_orders[scn] = np.argsort(ben_sum - cst_sum)

        pct = MEASURE_PERCENTILES[opts.measure]
        lo = max(0, int(np.around((sim_run.n_simulations / 100.0) * (pct - 1), 0)))
        hi = min(sim_run.n_simulations, int(np.around((sim_run.n_simulations / 100.0) * (pct + 1), 0)))
        if hi <= lo:
            hi = min(sim_run.n_simulations, lo + 1)

        df["calc_total"] = [
            float(np.median(arr[raw_orders[scn]][lo:hi]))
            for arr, scn in zip(df["discounted_total_value"], df["scenario"])
        ]

    # Separate positive/negative costs and benefits for Total Costs / Total Benefits
    costs_df = df.loc[
        ((df["type"] == "Costs") & (df["calc_total"] >= 0))
        | ((df["type"] == "Benefits") & (df["calc_total"] < 0))
    ].copy()
    costs_df["calc_total"] = costs_df["calc_total"].abs()
    costs_pivot = pd.pivot_table(
        costs_df, values="calc_total", columns=["scenario"], index=["group_id", "line_id"], aggfunc="sum"
    )

    benefits_df = df.loc[
        ((df["type"] == "Benefits") & (df["calc_total"] >= 0))
        | ((df["type"] == "Costs") & (df["calc_total"] < 0))
    ].copy()
    benefits_df["calc_total"] = benefits_df["calc_total"].abs()
    benefits_pivot = pd.pivot_table(
        benefits_df, values="calc_total", columns=["scenario"], index=["group_id", "line_id"], aggfunc="sum"
    )

    npv_pivot = pd.pivot_table(df, values="calc_total", columns=["scenario"], index=["type"], aggfunc="sum")
    if "Costs" in npv_pivot.index:
        npv_pivot.loc["Costs"] = npv_pivot.loc["Costs"] * -1.0

    summary = pd.pivot_table(
        df, values="calc_total", columns=["scenario"], index=["type", "group_id", "line_id"], aggfunc="sum"
    )
    summary = summary.sort_index(level=0, ascending=False)

    # Drop sentinel blank rows from display while preserving totals
    non_blank_mask = ~((summary.index.get_level_values(1) == "") & (summary.index.get_level_values(2) == ""))
    if non_blank_mask.any():
        summary = summary.loc[non_blank_mask]

    cols = list(summary.columns)
    tot_costs = costs_pivot.reindex(columns=cols, fill_value=0.0).sum().values
    tot_benefits = benefits_pivot.reindex(columns=cols, fill_value=0.0).sum().values
    tot_npv = npv_pivot.reindex(columns=cols, fill_value=0.0).sum().values

    summary.loc[("TOTAL COSTS", "", ""), :] = tot_costs
    summary.loc[("TOTAL BENEFITS", "", ""), :] = tot_benefits
    summary.loc[("NPV", "", ""), :] = tot_npv

    with np.errstate(divide="ignore", invalid="ignore"):
        if opts.bcr_denominator == "All":
            summary.loc[("BCR", "", ""), :] = np.where(tot_costs != 0, tot_benefits / tot_costs, np.nan)
        else:
            try:
                denom_vals = summary.loc[("Costs", opts.bcr_denominator)].sum().values
                summary.loc[("BCR*", "", ""), :] = np.where(
                    denom_vals != 0, (tot_npv + denom_vals) / denom_vals, np.nan
                )
            except KeyError:
                summary.loc[("BCR", "", ""), :] = np.where(tot_costs != 0, tot_benefits / tot_costs, np.nan)
                fallback_bcr = True

    lines = summary.round(3).to_string().split("\n")
    ml_width = max(len(line) for line in lines)
    ml_height = len(lines)

    n_benefits = int((summary.index.get_level_values(0) == "Benefits").sum())
    blank_line = " " * ml_width
    dash_line = "_" * ml_width
    dot_line = "." * ml_width

    lines.insert(ml_height - 2, dot_line)
    lines.insert(ml_height - 4, dash_line)
    lines.insert(ml_height - 4, blank_line)
    if ml_height - 4 - n_benefits >= 0:
        lines.insert(ml_height - 4 - n_benefits, blank_line)
    lines.insert(2, dash_line)
    lines.insert(1, dot_line)

    if opts.bcr_denominator != "All" and not fallback_bcr:
        lines.append(f"*BCR denominator is {opts.bcr_denominator}")

    return summary, "\n".join(lines), len(lines) + 1, ml_width, fallback_bcr


def compute_scenario_npv(
    sim_run: SimulationRun,
    scenario: int,
    options: ResultsOptions | None = None,
) -> np.ndarray:
    """Return a 1D array of length n_simulations with NPV values for a single scenario."""
    opts = options or ResultsOptions()
    df = _prepare_filtered_table(sim_run, opts)
    scn_df = df.loc[df["scenario"] == scenario]
    ben = scn_df.loc[scn_df["type"] == "Benefits", "discounted_total_value"].tolist()
    cst = scn_df.loc[scn_df["type"] == "Costs", "discounted_total_value"].tolist()
    ben_sum = np.sum(ben, axis=0) if ben else np.zeros(sim_run.n_simulations, dtype=float)
    cst_sum = np.sum(cst, axis=0) if cst else np.zeros(sim_run.n_simulations, dtype=float)
    return ben_sum - cst_sum


def render_histo_cdf(ax_hist, ax_cdf, npv_values: np.ndarray, scenario: int) -> None:
    """Plot NPV histogram and CDF onto a pair of twin Matplotlib axes."""
    ax_hist.cla()
    ax_cdf.cla()
    ax_hist.set_title(f"Histogram and CDF - Scenario {scenario}")
    ax_hist.set_ylabel("Histogram Counts")
    ax_cdf.set_ylabel("CDF Density")
    ax_hist.set_xlabel("Net Benefits (NPV)")

    ax_hist.hist(npv_values, bins="auto", histtype="stepfilled", label="Histogram Counts", color="coral")
    ax_cdf.hist(
        npv_values,
        bins="auto",
        density=True,
        cumulative=True,
        histtype="step",
        label="CDF Density",
        color="saddlebrown",
    )


def export_simulations_csv(sim_run: SimulationRun, filepath: str | Path) -> None:
    """Explode per-simulation columns and write all simulation data to CSV."""
    df = sim_run.quantity_stream_table.copy()
    df["sim_n"] = [np.arange(0, sim_run.n_simulations, 1) for _ in range(len(df))]
    explode_cols = [
        "line_monte_carlo_sims",
        "group_monte_carlo_sims",
        "monte_carlo_streams",
        "outcome_monte_carlo_sims",
        "combined_stream_quantity_events",
        "monte_carlo_values",
        "nominal_quantity_value_stream",
        "discounted_quantity_value_stream",
        "nominal_total_value",
        "discounted_total_value",
        "sim_n",
    ]
    existing = [c for c in explode_cols if c in df.columns]
    df.explode(column=existing).to_csv(filepath, index=False)

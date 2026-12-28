"""Core headless Monte Carlo Cost-Benefit Analysis simulation engine."""

from __future__ import annotations

import datetime as dt
import re
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd

from .discounting import build_discount_factor_array
from .distribution_analysis import build_weight_dataframe
from .distributions import sample_pdf
from .event_model import run_event_model
from .expressions import (
    build_interpolator,
    evaluate_expression_stream,
    extract_parameter_dependencies,
)
from .macro_data import MacroDataStore
from .models import CBAConfig


PERCENTILE_POINTS = [5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 95]


@dataclass
class SimulationRun:
    """Immutable container for the output of a single RUBICS simulation run."""

    config: CBAConfig
    n_simulations: int
    n_periods: int
    quantity_stream_table: pd.DataFrame
    parameter_arrays: dict[str, np.ndarray]
    discount_factors: np.ndarray
    price_table: pd.DataFrame = field(default_factory=pd.DataFrame)
    event_outcome_table: pd.DataFrame = field(default_factory=pd.DataFrame)
    timestamp: dt.datetime = field(default_factory=dt.datetime.now)

    @property
    def scenario_indices(self) -> list[int]:
        return [s.scenario_index for s in self.config.scenarios]


def infer_n_periods(config: CBAConfig) -> int:
    """Determine total simulation periods (max referenced period index + 1)."""
    max_period = 0
    all_ranges: list[str] = []

    for par in config.parameters:
        all_ranges.extend(par.period_ranges)
    for scn in config.scenarios:
        for grp in scn.groups:
            for lin in grp.lines:
                all_ranges.extend(lin.period_ranges)

    for pr in all_ranges:
        for tok in re.split(r",|\n|\s+", str(pr).strip()):
            if tok.isdigit():
                max_period = max(max_period, int(tok))

    return max_period + 1


def _resolve_parameters(
    config: CBAConfig,
    n_simulations: int,
    n_periods: int,
    rng: np.random.Generator,
    function_dict: dict[str, Callable],
) -> dict[str, np.ndarray]:
    """Evaluate all user parameters in topological dependency order."""
    one_map = np.ones((n_simulations, n_periods), dtype=float)
    param_arrays: dict[str, np.ndarray] = {
        "t": np.linspace(0, n_periods - 1, num=n_periods) * one_map
    }
    if not config.parameters:
        return param_arrays

    function_names = set(function_dict.keys())
    pending = {p.id: p for p in config.parameters if p.id}
    known_ids = set(pending.keys()) | {"t"}

    while pending:
        progressed = False
        for p_id in list(pending.keys()):
            param = pending[p_id]
            deps = extract_parameter_dependencies(param.values, function_names)
            unknown = deps - known_ids
            if unknown:
                raise KeyError(
                    f"Parameter '{p_id}' references unknown identifier(s): {sorted(unknown)}"
                )
            if not all(d in param_arrays for d in deps):
                continue

            base_arr = evaluate_expression_stream(
                n_simulations=n_simulations,
                n_periods=n_periods,
                period_ranges=param.period_ranges,
                expressions=param.values,
                parameter_arrays=param_arrays,
                function_dict=function_dict,
            )
            mc_arr = sample_pdf(param.pdf, n_simulations, n_periods, rng, param_arrays)
            param_arrays[p_id] = base_arr * mc_arr
            del pending[p_id]
            progressed = True

        if not progressed:
            raise ValueError(
                f"Circular parameter dependency detected among: {sorted(pending.keys())}"
            )

    return param_arrays


def _build_reference_prices(
    config: CBAConfig,
    macro_data: MacroDataStore,
    n_simulations: int,
    n_periods: int,
    rng: np.random.Generator,
    param_arrays: dict[str, np.ndarray],
    function_dict: dict[str, Callable],
) -> pd.DataFrame:
    """Compute real adjusted prices and apply group + line Monte Carlo multipliers."""
    rp = config.reference_prices
    records: list[dict[str, object]] = []
    full_range = [f"0,{n_periods - 1}"]

    for g_idx, grp in enumerate(rp.groups, start=1):
        group_mc = sample_pdf(grp.pdf, n_simulations, n_periods, rng, param_arrays)
        for l_idx, lin in enumerate(grp.lines, start=1):
            _, _, rav = macro_data.compute_real_adjusted_price(
                nominal_value=lin.nominal_value,
                line_currency=lin.currency,
                value_year=lin.value_year,
                adjustment_factor=lin.adjustment_factor,
                base_country=rp.country,
                base_year=rp.year,
                currency_range=rp.currency_conversion_range,
                currency_measure=rp.currency_conversion_measure,
            )
            rav_arr = evaluate_expression_stream(
                n_simulations=n_simulations,
                n_periods=n_periods,
                period_ranges=full_range,
                expressions=[str(rav)],
                parameter_arrays=param_arrays,
                function_dict=function_dict,
            )
            line_mc = sample_pdf(lin.pdf, n_simulations, n_periods, rng, param_arrays)
            mc_values = (line_mc + group_mc - 1.0) * rav_arr

            records.append(
                {
                    "group": g_idx,
                    "line": l_idx,
                    "value": lin.id,
                    "real_adj_value": rav_arr,
                    "line_monte_carlo_sims": line_mc,
                    "group_monte_carlo_sims": group_mc,
                    "monte_carlo_values": mc_values,
                }
            )

    if not records:
        return pd.DataFrame(columns=["value", "monte_carlo_values"])
    return pd.DataFrame.from_records(records)


def run_simulation(
    config: CBAConfig,
    macro_data: MacroDataStore | None = None,
) -> SimulationRun:
    """Execute the full Monte Carlo CBA simulation for a CBAConfig."""
    store = macro_data or MacroDataStore()
    rng = np.random.default_rng(int(config.monte_carlo.seed))
    n_simulations = int(config.monte_carlo.n_simulations)
    n_periods = infer_n_periods(config)

    # 1. Custom 1D interpolated functions
    function_dict: dict[str, Callable] = {
        f.id: build_interpolator(f) for f in config.functions if f.id
    }

    # 2. Parameters (topologically sorted)
    param_arrays = _resolve_parameters(config, n_simulations, n_periods, rng, function_dict)

    # 3. Discount factor array: shape (n_simulations, n_periods)
    dr_array = build_discount_factor_array(
        config.discount_rate, n_simulations, n_periods, rng, param_arrays
    )

    # 4. Reference prices
    price_df = _build_reference_prices(
        config, store, n_simulations, n_periods, rng, param_arrays, function_dict
    )

    # 5. Event outcomes
    scenario_indices = [s.scenario_index for s in config.scenarios]
    event_outcome_df = run_event_model(
        events=config.events,
        scenario_indices=scenario_indices,
        n_simulations=n_simulations,
        n_periods=n_periods,
        rng=rng,
        parameter_arrays=param_arrays,
        function_dict=function_dict,
    )

    # 6. Quantity scenarios
    q_records: list[dict[str, object]] = []
    for scn in config.scenarios:
        for g_idx, grp in enumerate(scn.groups, start=1):
            group_mc = sample_pdf(grp.pdf, n_simulations, n_periods, rng, param_arrays)
            for l_idx, lin in enumerate(grp.lines, start=1):
                q_stream = evaluate_expression_stream(
                    n_simulations=n_simulations,
                    n_periods=n_periods,
                    period_ranges=lin.period_ranges,
                    expressions=lin.quantities,
                    parameter_arrays=param_arrays,
                    function_dict=function_dict,
                )
                line_mc = sample_pdf(lin.pdf, n_simulations, n_periods, rng, param_arrays)
                mc_streams = (line_mc + group_mc - 1.0) * q_stream

                q_records.append(
                    {
                        "scenario": scn.scenario_index,
                        "group": g_idx,
                        "group_id": grp.id,
                        "type": grp.group_value_type,
                        "line": l_idx,
                        "line_id": lin.id,
                        "value": lin.value,
                        "stakeholder": lin.stakeholder_group,
                        "geography": lin.geographic_zone,
                        "quantity_stream": q_stream,
                        "line_monte_carlo_sims": line_mc,
                        "group_monte_carlo_sims": group_mc,
                        "monte_carlo_streams": mc_streams,
                        "outcome_id": lin.outcome_dependency or "None",
                    }
                )

    q_df = pd.DataFrame.from_records(q_records)

    # Merge event outcomes
    q_df = pd.merge(
        q_df,
        event_outcome_df[["outcome_id", "scenario", "outcome_monte_carlo_sims"]],
        how="left",
        on=["outcome_id", "scenario"],
    )
    default_mask = np.full((n_simulations, n_periods), True, dtype=bool)
    q_df["outcome_monte_carlo_sims"] = q_df["outcome_monte_carlo_sims"].apply(
        lambda x: x if isinstance(x, np.ndarray) else default_mask
    )

    # Combine quantity streams with event masks and prices
    q_df["combined_stream_quantity_events"] = [
        stream * mask
        for stream, mask in zip(q_df["monte_carlo_streams"], q_df["outcome_monte_carlo_sims"])
    ]

    q_df = pd.merge(q_df, price_df[["value", "monte_carlo_values"]], how="left", on="value")
    zero_arr = np.zeros((n_simulations, n_periods), dtype=float)
    q_df["monte_carlo_values"] = q_df["monte_carlo_values"].apply(
        lambda x: x if isinstance(x, np.ndarray) else zero_arr
    )

    q_df["nominal_quantity_value_stream"] = [
        q_ev * p_val
        for q_ev, p_val in zip(q_df["combined_stream_quantity_events"], q_df["monte_carlo_values"])
    ]
    q_df["discounted_quantity_value_stream"] = [
        nom * dr_array for nom in q_df["nominal_quantity_value_stream"]
    ]

    q_df["nominal_total_value"] = [
        np.sum(arr, axis=1) for arr in q_df["nominal_quantity_value_stream"]
    ]
    q_df["discounted_total_value"] = [
        np.sum(arr, axis=1) for arr in q_df["discounted_quantity_value_stream"]
    ]
    q_df["nominal_total_value_mean"] = [
        float(np.mean(arr)) for arr in q_df["nominal_total_value"]
    ]
    q_df["discounted_total_value_mean"] = [
        float(np.mean(arr)) for arr in q_df["discounted_total_value"]
    ]

    percs = [
        np.percentile(arr, PERCENTILE_POINTS, method="linear")
        for arr in q_df["discounted_total_value"]
    ]
    q_df["discounted_total_value_perc"] = percs
    for idx, p_num in enumerate(PERCENTILE_POINTS):
        q_df[f"discounted_total_value_P{p_num}"] = [p[idx] for p in percs]

    # Attach distributional weights
    da_df = build_weight_dataframe(config.distribution_analysis)
    q_df = pd.merge(q_df, da_df, how="left", on=["stakeholder", "geography"])
    q_df["weight"] = q_df["weight"].fillna(1.0)

    return SimulationRun(
        config=config,
        n_simulations=n_simulations,
        n_periods=n_periods,
        quantity_stream_table=q_df,
        parameter_arrays=param_arrays,
        discount_factors=dr_array,
        price_table=price_df,
        event_outcome_table=event_outcome_df,
    )

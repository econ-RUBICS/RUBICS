"""Probabilistic event-outcome simulation engine with dependencies, cooldowns, and repeat limits."""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
from scipy.stats import uniform

from .expressions import evaluate_expression_stream
from .models import ModelEvent, OutcomeScenarioSettings


def _simulate_single_line(
    rand_row: np.ndarray,
    weights_2d: np.ndarray,
    noreps: np.ndarray,
    maxreps: np.ndarray,
) -> np.ndarray:
    """Resolve mutually exclusive outcome indices (1..K, or 0 if inactive) across periods for 1 simulation."""
    n_periods = rand_row.shape[0]
    iter_weights = weights_2d.copy()
    chosen = np.zeros(n_periods, dtype=np.int32)
    counts = np.zeros(iter_weights.shape[0], dtype=np.int32)

    for period in range(n_periods):
        x = rand_row[period]
        if x == 0.0:
            continue
        col_weights = iter_weights[:, period]
        total_w = float(np.sum(col_weights))
        if total_w <= 0.0:
            continue

        cum_probs = np.cumsum(col_weights / total_w)
        # Find first outcome whose cumulative probability exceeds x
        out_ind = int(np.searchsorted(cum_probs, x, side="right"))
        if out_ind >= len(col_weights):
            out_ind = len(col_weights) - 1

        chosen[period] = out_ind + 1
        counts[out_ind] += 1

        # Apply cooldown periods without repetition
        if noreps[out_ind] > 0:
            filter_start = period + 1
            filter_end = min(filter_start + int(noreps[out_ind]), n_periods)
            if filter_start < n_periods:
                iter_weights[out_ind, filter_start:filter_end] = 0.0

        # Apply maximum repetition cap
        if maxreps[out_ind] > 0 and counts[out_ind] >= int(maxreps[out_ind]):
            if period + 1 < n_periods:
                iter_weights[out_ind, period + 1 : n_periods] = 0.0

    return chosen


def simulate_event_outcomes(
    weights: np.ndarray,
    noreps: np.ndarray,
    maxreps: np.ndarray,
    monte_carlo_sims: np.ndarray,
    depends_mask: np.ndarray,
) -> dict[int, np.ndarray]:
    """Run outcome selection across all simulations for a single event & scenario.

    Args:
        weights: shape (n_outcomes, n_simulations, n_periods)
        noreps: shape (n_outcomes,) integer cooldown periods
        maxreps: shape (n_outcomes,) integer max repeats (-1 for unlimited)
        monte_carlo_sims: shape (n_simulations, n_periods) uniform [0, 1) draws
        depends_mask: shape (n_simulations, n_periods) boolean/int mask
    """
    n_outcomes, n_simulations, n_periods = weights.shape
    masked_draws = monte_carlo_sims * depends_mask
    outcome_map = np.zeros((n_simulations, n_periods), dtype=np.int32)

    for s in range(n_simulations):
        outcome_map[s, :] = _simulate_single_line(
            masked_draws[s, :],
            weights[:, s, :],
            noreps,
            maxreps,
        )

    return {out_idx: (outcome_map == out_idx) for out_idx in range(1, n_outcomes + 1)}


def _resolve_scenario_setting(
    scenarios: dict[int, OutcomeScenarioSettings],
    scn_idx: int,
) -> OutcomeScenarioSettings:
    """Resolve '<<<' shorthand inheritance from Scenario 0."""
    base = scenarios.get(0, OutcomeScenarioSettings())
    curr = scenarios.get(scn_idx, base)

    def _inherit_list(val: list[str], fallback: list[str]) -> list[str]:
        if not val or val == ["<<<"]:
            return list(fallback)
        return list(val)

    def _inherit_scalar(val: int | str, fallback: int | str) -> int | str:
        if str(val).strip() == "<<<":
            return fallback
        return val

    return OutcomeScenarioSettings(
        period_ranges=_inherit_list(curr.period_ranges, base.period_ranges),
        outcome_weights=_inherit_list(curr.outcome_weights, base.outcome_weights),
        periods_without_repeat=_inherit_scalar(curr.periods_without_repeat, base.periods_without_repeat),
        max_repeats=_inherit_scalar(curr.max_repeats, base.max_repeats),
    )


def _parse_int_or_neg1(val: int | str) -> int:
    s = str(val).strip()
    if s in ("", "None", "none", "nan"):
        return -1
    return int(float(s))


def run_event_model(
    events: list[ModelEvent],
    scenario_indices: list[int],
    n_simulations: int,
    n_periods: int,
    rng: np.random.Generator,
    parameter_arrays: dict[str, np.ndarray],
    function_dict: dict[str, Callable],
) -> pd.DataFrame:
    """Resolve all events in topological dependency order and return an outcome mask DataFrame."""
    records: list[dict[str, object]] = []
    for scn in scenario_indices:
        records.append(
            {
                "event_id": "None",
                "outcome_id": "None",
                "scenario": scn,
                "outcome_monte_carlo_sims": np.full((n_simulations, n_periods), True, dtype=bool),
            }
        )

    if not events:
        return pd.DataFrame.from_records(records)

    remaining = list(events)
    resolved_outcomes: set[str] = {"None"}
    outcome_lookup: dict[tuple[str, int], np.ndarray] = {}

    while remaining:
        progressed = False
        for ev in list(remaining):
            deps = [d for d in ev.depends_on if d and d != "None"]
            if not all(d in resolved_outcomes for d in deps):
                continue

            # Shared uniform draws across scenarios for variance reduction (Common Random Numbers)
            event_draws = uniform.rvs(size=(n_simulations, n_periods), random_state=rng)

            for scn in scenario_indices:
                if not deps:
                    depends_mask = np.ones((n_simulations, n_periods), dtype=bool)
                else:
                    depends_mask = np.ones((n_simulations, n_periods), dtype=bool)
                    for d in deps:
                        depends_mask = depends_mask & outcome_lookup[(d, scn)]

                out_weights_list = []
                out_noreps_list = []
                out_maxreps_list = []

                for outcome in ev.outcomes:
                    scn_cfg = _resolve_scenario_setting(outcome.scenarios, scn)
                    w_arr = evaluate_expression_stream(
                        n_simulations=n_simulations,
                        n_periods=n_periods,
                        period_ranges=scn_cfg.period_ranges,
                        expressions=scn_cfg.outcome_weights,
                        parameter_arrays=parameter_arrays,
                        function_dict=function_dict,
                    )
                    out_weights_list.append(w_arr)
                    out_noreps_list.append(max(0, _parse_int_or_neg1(scn_cfg.periods_without_repeat)))
                    out_maxreps_list.append(_parse_int_or_neg1(scn_cfg.max_repeats))

                weights_3d = np.stack(out_weights_list, axis=0)
                noreps_arr = np.array(out_noreps_list, dtype=np.int32)
                maxreps_arr = np.array(out_maxreps_list, dtype=np.int32)

                sim_dict = simulate_event_outcomes(
                    weights=weights_3d,
                    noreps=noreps_arr,
                    maxreps=maxreps_arr,
                    monte_carlo_sims=event_draws,
                    depends_mask=depends_mask,
                )

                for out_idx, outcome in enumerate(ev.outcomes, start=1):
                    mask_arr = sim_dict[out_idx]
                    outcome_lookup[(outcome.id, scn)] = mask_arr
                    records.append(
                        {
                            "event_id": ev.id,
                            "outcome_id": outcome.id,
                            "scenario": scn,
                            "outcome_monte_carlo_sims": mask_arr,
                        }
                    )

            for outcome in ev.outcomes:
                resolved_outcomes.add(outcome.id)
            remaining.remove(ev)
            progressed = True

        if not progressed:
            unresolved = [e.id for e in remaining]
            raise ValueError(
                f"Circular or missing event dependencies detected for events: {unresolved}"
            )

    return pd.DataFrame.from_records(records)

"""End-to-end tests for discounting, event model, JSON/XLSX I/O, and full CBA simulations."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from rubics.discounting import build_discount_factor_array, compute_base_discount_rates
from rubics.event_model import simulate_event_outcomes
from rubics.io_settings import config_from_dict, config_to_dict, load_json, load_xlsx, save_json
from rubics.macro_data import MacroDataStore
from rubics.models import DiscountRateSettings
from rubics.results import ResultsOptions, compute_results_table, compute_scenario_npv
from rubics.simulation import run_simulation


EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"


def test_discounting_methods() -> None:
    rng = np.random.default_rng(1)

    # Constant 7%
    const_cfg = DiscountRateSettings(method="Constant", discount_rate=7.0)
    rates = compute_base_discount_rates(const_cfg, 5)
    assert rates[0] == 0.0
    assert np.allclose(rates[1:], 0.07)
    df = build_discount_factor_array(const_cfg, 10, 5, rng)
    assert df.shape == (10, 5)
    assert np.isclose(df[0, 0], 1.0)
    assert np.isclose(df[0, 1], 1.0 / 1.07)

    # Stepped (previously crashed in v1 due to 1D dr_base_array[0][0] = 0)
    step_cfg = DiscountRateSettings(
        method="Stepped",
        step_ranges=["0,2", "3,4"],
        step_rates=[7.0, 5.0],
        step_thereafter=3.0,
    )
    step_rates = compute_base_discount_rates(step_cfg, 7)
    assert step_rates[0] == 0.0
    assert np.allclose(step_rates[1:3], 0.07)
    assert np.allclose(step_rates[3:5], 0.05)
    assert np.allclose(step_rates[5:7], 0.03)

    # Gamma time declining (previously crashed in v1 for same reason)
    gamma_cfg = DiscountRateSettings(method="Gamma time declining", discount_rate=7.0, discount_rate_sigma=2.0)
    gamma_rates = compute_base_discount_rates(gamma_cfg, 10)
    assert gamma_rates[0] == 0.0
    assert gamma_rates[1] > gamma_rates[9] > 0.0


def test_event_cooldown_and_max_repeats() -> None:
    # 2 outcomes: outcome 1 has weight 1.0, outcome 2 has weight 0.0 initially,
    # so outcome 1 triggers whenever allowed.
    n_sims, n_periods = 3, 10
    weights = np.zeros((2, n_sims, n_periods), dtype=float)
    weights[0, :, :] = 1.0
    weights[1, :, :] = 1e-9  # fallback when outcome 1 is on cooldown

    noreps = np.array([2, 0], dtype=np.int32)
    maxreps = np.array([2, -1], dtype=np.int32)
    draws = np.full((n_sims, n_periods), 0.5, dtype=float)
    mask = np.ones((n_sims, n_periods), dtype=bool)

    orig_weights = weights.copy()
    out_dict = simulate_event_outcomes(weights, noreps, maxreps, draws, mask)

    # Original weights must not be mutated
    assert np.array_equal(weights, orig_weights)
    # Outcome 1 fires at t=0, cools down t=1,2, fires at t=3, then hits maxreps=2 -> never fires again
    for s in range(n_sims):
        fired_periods = np.where(out_dict[1][s])[0].tolist()
        assert fired_periods == [0, 3]


@pytest.mark.skipif(not (EXAMPLES_DIR / "demo_1.json").exists(), reason="demo_1.json not present")
def test_demo_1_json_simulation_and_roundtrip(tmp_path: Path) -> None:
    cfg = load_json(EXAMPLES_DIR / "demo_1.json")
    macro = MacroDataStore()
    sim_run = run_simulation(cfg, macro)

    assert sim_run.n_simulations == 500
    assert sim_run.n_periods == 50
    assert len(sim_run.scenario_indices) >= 2

    # Summary table works for Average, P50, Weighted, and Net of Scenario 0
    for opts in [
        ResultsOptions(measure="Average", use_weights="Unweighted", net_of_scenario_0="No"),
        ResultsOptions(measure="P50", use_weights="Weighted", net_of_scenario_0="Yes"),
    ]:
        summary_df, table_txt, h, w, _ = compute_results_table(sim_run, opts)
        assert ("NPV", "", "") in summary_df.index
        assert ("BCR", "", "") in summary_df.index
        assert len(table_txt) > 0 and h > 0 and w > 0

    npv0 = compute_scenario_npv(sim_run, 0)
    assert npv0.shape == (500,)

    # JSON round-trip preserves reproducibility identically
    out_json = tmp_path / "roundtrip.json"
    save_json(cfg, out_json)
    cfg2 = load_json(out_json)
    assert config_to_dict(cfg) == config_to_dict(cfg2)
    sim_run2 = run_simulation(cfg2, macro)
    npv0_again = compute_scenario_npv(sim_run2, 0)
    assert np.allclose(npv0, npv0_again)


@pytest.mark.skipif(not (EXAMPLES_DIR / "demo_1_exl.xlsx").exists(), reason="demo_1_exl.xlsx not present")
def test_demo_1_xlsx_load_and_run() -> None:
    cfg = load_xlsx(EXAMPLES_DIR / "demo_1_exl.xlsx")
    macro = MacroDataStore()
    sim_run = run_simulation(cfg, macro)
    assert sim_run.n_simulations > 0
    assert sim_run.n_periods > 0

"""Unit and integration tests for two-level Monte Carlo sensitivity analysis."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib.figure import Figure
import numpy as np
import pytest

from rubics.io_settings import load_json
from rubics.macro_data import MacroDataStore
from rubics.models import (
    CBAConfig,
    DiscountRateSettings,
    MonteCarloSettings,
    PDFConfig,
    Parameter,
    PriceGroup,
    PriceLine,
    QuantityGroup,
    QuantityLine,
    QuantityScenario,
    ReferencePriceSettings,
)
from rubics.results import ResultsOptions
from rubics.sensitivity import (
    compute_input_sensitivity,
    compute_line_item_sensitivity,
    export_sensitivity_csv,
    format_sensitivity_table,
    render_scatter_plot,
    render_tornado_chart,
)
from rubics.simulation import run_simulation


EXAMPLES_DIR = Path(__file__).resolve().parents[1] / "examples"


def _make_stochastic_cfg(n_sims: int = 1000) -> CBAConfig:
    """Two-line model where Benefit has much larger uncertainty than Cost, plus a shared parameter."""
    return CBAConfig(
        monte_carlo=MonteCarloSettings(n_simulations=n_sims, seed=123),
        discount_rate=DiscountRateSettings(
            method="Constant",
            discount_rate=5.0,
            pdf=PDFConfig(pdf_type="None"),
        ),
        parameters=[
            Parameter(
                id="shared_scale",
                period_ranges=["0,2"],
                values=["1.0"],
                pdf=PDFConfig(pdf_type="Uniform", pdf_min=0.8, pdf_max=1.2),
            ),
        ],
        reference_prices=ReferencePriceSettings(
            country="Australia",
            year=2023,
            groups=[
                PriceGroup(
                    id="Prices",
                    lines=[
                        PriceLine(
                            id="P_ben",
                            nominal_value=100.0,
                            currency="AUS",
                            value_year=2023,
                            pdf=PDFConfig(
                                pdf_type="Truncated normal",
                                pdf_mean=1.0,
                                pdf_stdev=0.25,
                                pdf_min=0.1,
                                pdf_max=1.9,
                            ),
                        ),
                        PriceLine(
                            id="P_cost",
                            nominal_value=40.0,
                            currency="AUS",
                            value_year=2023,
                            pdf=PDFConfig(
                                pdf_type="Truncated normal",
                                pdf_mean=1.0,
                                pdf_stdev=0.05,
                                pdf_min=0.5,
                                pdf_max=1.5,
                            ),
                        ),
                    ],
                )
            ],
        ),
        scenarios=[
            QuantityScenario(
                scenario_index=0,
                groups=[
                    QuantityGroup(
                        id="BenefitsGrp",
                        group_value_type="Benefits",
                        lines=[
                            QuantityLine(
                                id="BigBenefit",
                                value="P_ben",
                                period_ranges=["0,2"],
                                quantities=["10 * shared_scale"],
                            )
                        ],
                    ),
                    QuantityGroup(
                        id="CostsGrp",
                        group_value_type="Costs",
                        lines=[
                            QuantityLine(
                                id="SmallCost",
                                value="P_cost",
                                period_ranges=["0,2"],
                                quantities=["10 * shared_scale"],
                            )
                        ],
                    ),
                ],
            )
        ],
    )


def test_line_item_variance_shares_sum_to_100() -> None:
    """Exact covariance variance shares must sum to 100% even with a shared parameter."""
    cfg = _make_stochastic_cfg(n_sims=1200)
    sim_run = run_simulation(cfg, MacroDataStore())

    res = compute_line_item_sensitivity(sim_run, scenario=0)
    assert len(res.table) == 2
    assert res.table["Variance Share (%)"].sum() == pytest.approx(100.0, abs=1e-6)

    # BigBenefit should dominate NPV variance and have positive Spearman rank correlation
    top_row = res.table.iloc[0]
    assert "BigBenefit" in top_row["Item"]
    assert top_row["Variance Share (%)"] > 80.0
    assert top_row["Spearman Rank"] > 0.7
    assert top_row["Conditional Swing ($)"] > 0.0


def test_model_input_sensitivity_ranks_and_r_squared() -> None:
    """Model-input sensitivity should identify P_ben as top driver and achieve high R^2."""
    cfg = _make_stochastic_cfg(n_sims=1200)
    sim_run = run_simulation(cfg, MacroDataStore())

    res = compute_input_sensitivity(sim_run, scenario=0)
    assert len(res.table) == 3  # shared_scale, P_ben, P_cost
    assert res.r_squared is not None and res.r_squared > 0.90

    # P_ben should be the #1 driver with positive SRC and positive Spearman rank
    top_row = res.table.iloc[0]
    assert top_row["Input"] == "Price: P_ben"
    assert top_row["Spearman Rank"] > 0.7
    assert top_row["Standardized Regression (SRC)"] > 0.7

    # P_cost should negatively affect NPV
    cost_row = res.table.loc[res.table["Input"] == "Price: P_cost"].iloc[0]
    assert cost_row["Standardized Regression (SRC)"] < 0.0
    assert cost_row["Conditional Swing ($)"] < 0.0


def test_deterministic_scenario_handled_cleanly() -> None:
    """Zero-variance scenarios should return an empty table with an informative note."""
    cfg = CBAConfig(
        monte_carlo=MonteCarloSettings(n_simulations=50, seed=1),
        discount_rate=DiscountRateSettings(method="Constant", discount_rate=5.0),
        reference_prices=ReferencePriceSettings(
            country="Australia",
            year=2023,
            groups=[PriceGroup(id="P", lines=[PriceLine(id="P1", nominal_value=10.0, currency="AUS", value_year=2023)])],
        ),
        scenarios=[
            QuantityScenario(
                scenario_index=0,
                groups=[
                    QuantityGroup(
                        id="B",
                        group_value_type="Benefits",
                        lines=[QuantityLine(id="L1", value="P1", period_ranges=["0,1"], quantities=["5"])],
                    )
                ],
            )
        ],
    )
    sim_run = run_simulation(cfg, MacroDataStore())
    li_res = compute_line_item_sensitivity(sim_run, scenario=0)
    in_res = compute_input_sensitivity(sim_run, scenario=0)
    assert li_res.table.empty
    assert in_res.table.empty
    assert "zero variance" in li_res.note.lower()


def test_tornado_scatter_and_csv_export(tmp_path: Path) -> None:
    """Tornado chart, scatter plot, text formatter, and CSV export should all run cleanly."""
    cfg = _make_stochastic_cfg(n_sims=300)
    sim_run = run_simulation(cfg, MacroDataStore())
    res = compute_input_sensitivity(sim_run, scenario=0)

    text = format_sensitivity_table(res)
    assert "Frey" in text
    assert "Price: P_ben" in text

    fig = Figure()
    ax = fig.add_subplot()
    render_tornado_chart(ax, res, metric="Conditional Mean ($)")
    render_tornado_chart(ax, res, metric="Spearman Rank")
    render_tornado_chart(ax, res, metric="Standardized Regression (SRC)")
    render_scatter_plot(ax, res, item_label="Price: P_ben")

    csv_path = export_sensitivity_csv(res, tmp_path / "sens.csv")
    assert csv_path.exists()
    assert "Price: P_ben" in csv_path.read_text(encoding="utf-8")


@pytest.mark.skipif(not (EXAMPLES_DIR / "demo_1.json").exists(), reason="demo_1.json not present")
def test_demo_1_sensitivity_integration() -> None:
    """Both sensitivity levels should run cleanly on demo_1.json (including Net of Scn 0)."""
    cfg = load_json(EXAMPLES_DIR / "demo_1.json")
    sim_run = run_simulation(cfg, MacroDataStore())

    li_res = compute_line_item_sensitivity(sim_run, scenario=1, options=ResultsOptions(net_of_scenario_0="Yes"))
    in_res = compute_input_sensitivity(sim_run, scenario=1, options=ResultsOptions(net_of_scenario_0="Yes"))

    assert not li_res.table.empty
    assert li_res.table["Variance Share (%)"].sum() == pytest.approx(100.0, abs=1e-5)
    assert not in_res.table.empty
    assert in_res.r_squared is not None

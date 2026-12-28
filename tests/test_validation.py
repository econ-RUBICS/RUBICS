"""Unit tests for pre-flight validation and exact analytical NPV/BCR parity."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from rubics.macro_data import MacroDataStore
from rubics.models import (
    CBAConfig,
    DiscountRateSettings,
    DistributionAnalysisSettings,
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
from rubics.results import ResultsOptions, compute_results_table
from rubics.simulation import run_simulation
from rubics.validation import validate_config


DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def test_validation_catches_common_errors() -> None:
    cfg = CBAConfig(
        monte_carlo=MonteCarloSettings(seed=1, n_simulations=0),
        discount_rate=DiscountRateSettings(
            method="Stepped",
            step_ranges=["5,2"],
            step_rates=[7.0],
        ),
        parameters=[
            Parameter(id="p1", period_ranges=["0,5"], values=["p2 + 1"]),
            Parameter(id="p2", period_ranges=["0,5"], values=["p1 + 1"]),
        ],
        reference_prices=ReferencePriceSettings(
            groups=[
                PriceGroup(
                    id="G1",
                    lines=[
                        PriceLine(
                            id="P1",
                            nominal_value=10.0,
                            pdf=PDFConfig(pdf_type="Uniform", pdf_min=1.5, pdf_max=0.5),
                        )
                    ],
                )
            ]
        ),
        scenarios=[
            QuantityScenario(
                scenario_index=0,
                groups=[
                    QuantityGroup(
                        id="Costs",
                        group_value_type="Costs",
                        lines=[
                            QuantityLine(
                                id="L1",
                                value="NON_EXISTENT_PRICE",
                                period_ranges=["0,3"],
                                quantities=["10"],
                                outcome_dependency="MISSING_OUTCOME",
                            )
                        ],
                    )
                ],
            )
        ],
    )

    errs = validate_config(cfg)
    joined = "\n".join(errs)
    assert "at least 1" in joined
    assert "start (5) is greater than end (2)" in joined
    assert "circular dependency" in joined
    assert "PDF min (1.5) must be less than PDF max (0.5)" in joined
    assert "NON_EXISTENT_PRICE" in joined
    assert "MISSING_OUTCOME" in joined


def test_analytical_npv_bcr_weighted_and_net_base() -> None:
    """Verify exact closed-form NPV, BCR, distributional weights, and Net-of-Scenario-0 math."""
    # 10% constant discount rate over periods 0..2:
    # discount factors = [1.0, 1/1.1, 1/1.1^2]
    # Base Case (Scn 0): Cost = 100 at t=0; Benefit = 0
    # Project   (Scn 1): Cost = 200 at t=0; Benefit = 110 at t=1 and 121 at t=2
    #   -> PV(Benefits) = 110/1.1 + 121/1.21 = 100 + 100 = 200
    #   -> Scn 1 Unweighted: Costs=200, Benefits=200, NPV=0, BCR=1.0
    #   -> Net of Scn 0 Unweighted: Costs=100, Benefits=200, NPV=100, BCR=2.0
    #   -> With Benefit stakeholder weight = 1.5 (Cost weight = 1.0):
    #      Net of Scn 0 Weighted: Costs=100, Benefits=300, NPV=200, BCR=3.0
    cfg = CBAConfig(
        monte_carlo=MonteCarloSettings(seed=42, n_simulations=10),
        discount_rate=DiscountRateSettings(method="Constant", discount_rate=10.0),
        distribution_analysis=DistributionAnalysisSettings(
            mode="simple",
            stakeholders=["Gov", "Households"],
            geographies=["ZoneA"],
            weight_matrix=[[1.0], [1.5]],
        ),
        reference_prices=ReferencePriceSettings(
            country="Australia",
            year=2023,
            groups=[
                PriceGroup(
                    id="Unit",
                    lines=[
                        PriceLine(id="Dollar", units="$", nominal_value=1.0, currency="AUS", value_year=2023)
                    ],
                )
            ],
        ),
        scenarios=[
            QuantityScenario(
                scenario_index=0,
                description="Base",
                groups=[
                    QuantityGroup(
                        id="Capex",
                        group_value_type="Costs",
                        lines=[
                            QuantityLine(
                                id="Build",
                                value="Dollar",
                                stakeholder_group="Gov",
                                geographic_zone="ZoneA",
                                period_ranges=["0,0"],
                                quantities=["100"],
                            )
                        ],
                    ),
                    QuantityGroup(
                        id="Bens",
                        group_value_type="Benefits",
                        lines=[
                            QuantityLine(
                                id="Impact",
                                value="Dollar",
                                stakeholder_group="Households",
                                geographic_zone="ZoneA",
                                period_ranges=["1,2"],
                                quantities=["0"],
                            )
                        ],
                    ),
                ],
            ),
            QuantityScenario(
                scenario_index=1,
                description="Project",
                groups=[
                    QuantityGroup(
                        id="Capex",
                        group_value_type="Costs",
                        lines=[
                            QuantityLine(
                                id="Build",
                                value="Dollar",
                                stakeholder_group="Gov",
                                geographic_zone="ZoneA",
                                period_ranges=["0,0"],
                                quantities=["200"],
                            )
                        ],
                    ),
                    QuantityGroup(
                        id="Bens",
                        group_value_type="Benefits",
                        lines=[
                            QuantityLine(
                                id="Impact",
                                value="Dollar",
                                stakeholder_group="Households",
                                geographic_zone="ZoneA",
                                period_ranges=["1,1", "2,2"],
                                quantities=["110", "121"],
                            )
                        ],
                    ),
                ],
            ),
        ],
    )

    assert validate_config(cfg) == []
    sim_run = run_simulation(cfg, MacroDataStore(DATA_DIR))

    df_raw, _, _, _, _ = compute_results_table(
        sim_run, ResultsOptions(measure="Average", use_weights="Unweighted", net_of_scenario_0="No")
    )
    assert np.isclose(df_raw.loc[("NPV", "", ""), 1], 0.0, atol=1e-6)
    assert np.isclose(df_raw.loc[("BCR", "", ""), 1], 1.0, atol=1e-6)

    df_net, _, _, _, _ = compute_results_table(
        sim_run, ResultsOptions(measure="Average", use_weights="Unweighted", net_of_scenario_0="Yes")
    )
    assert np.isclose(df_net.loc[("NPV", "", ""), 1], 100.0, atol=1e-6)
    assert np.isclose(df_net.loc[("BCR", "", ""), 1], 2.0, atol=1e-6)

    df_w, _, _, _, _ = compute_results_table(
        sim_run, ResultsOptions(measure="Average", use_weights="Weighted", net_of_scenario_0="Yes")
    )
    assert np.isclose(df_w.loc[("NPV", "", ""), 1], 200.0, atol=1e-6)
    assert np.isclose(df_w.loc[("BCR", "", ""), 1], 3.0, atol=1e-6)

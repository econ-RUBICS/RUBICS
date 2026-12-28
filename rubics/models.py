"""Typed data models for RUBICS v2 Cost-Benefit Analysis configurations."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


PDF_TYPES: list[str] = [
    "None",
    "Uniform",
    "Bounded normal-like",
    "Triangular",
    "PERT",
    "Folded normal",
    "Truncated normal",
    "Exponential",
    "Log-logistic",
    "Log-normal",
    "Custom Kinked PDF",
]

INTERPOLATION_METHODS: list[str] = [
    "Nearest",
    "Previous",
    "Next",
    "Linear",
    "Cubic spline",
    "Akima",
    "Smoothed cubic spline",
]

DISCOUNTING_METHODS: list[str] = [
    "Constant",
    "Stepped",
    "Gamma time declining",
]

CURRENCY_RANGES: list[str] = [
    "1 year",
    "2 years",
    "5 years",
    "10 years",
    "20 years",
    "All dates",
]

CURRENCY_MEASURES: list[str] = ["Median", "Mean"]


@dataclass
class PDFConfig:
    """Probability distribution multiplier settings."""

    pdf_type: str = "None"
    pdf_min: float | str | None = None
    pdf_max: float | str | None = None
    pdf_mean: float | str | None = None
    pdf_stdev: float | str | None = None
    pdf_mode: float | str | None = None
    pdf_median: float | str | None = None
    pdf_shape: float | str | None = None
    pdf_scale: float | str | None = None
    pdf_lambda: float | str | None = None
    pdf_xs: list[float | str] | None = None
    pdf_ys: list[float | str] | None = None
    rand_each_t: bool = False

    def is_active(self) -> bool:
        return bool(self.pdf_type) and self.pdf_type != "None"


@dataclass
class MonteCarloSettings:
    seed: int = 42
    n_simulations: int = 50000


@dataclass
class DiscountRateSettings:
    method: str = "Constant"
    discount_rate: float = 0.0
    discount_rate_sigma: float = 0.0
    step_ranges: list[str] = field(default_factory=list)
    step_rates: list[float] = field(default_factory=list)
    step_thereafter: float = 0.0
    pdf: PDFConfig = field(default_factory=PDFConfig)
    comments: str = ""


@dataclass
class DistributionAnalysisSettings:
    mode: str = "simple"  # "simple" or "income"
    stakeholders: list[str] = field(default_factory=list)
    geographies: list[str] = field(default_factory=list)
    weight_matrix: list[list[float]] = field(default_factory=list)  # shape: [len(stakeholders)][len(geographies)]
    population_average_income: float = 1.0
    income_weighting_parameter: float = 0.0
    income_matrix: list[list[float]] = field(default_factory=list)

    def has_data(self) -> bool:
        return bool(self.stakeholders) and bool(self.geographies)


@dataclass
class CustomFunction:
    id: str
    x_values: list[float] = field(default_factory=list)
    y_values: list[float] = field(default_factory=list)
    interpolation_method: str = "Linear"
    smoothing_parameter: float = 0.0
    comments: str = ""


@dataclass
class Parameter:
    id: str
    period_ranges: list[str] = field(default_factory=list)
    values: list[str] = field(default_factory=list)
    pdf: PDFConfig = field(default_factory=PDFConfig)
    comments: str = ""


@dataclass
class PriceLine:
    id: str
    units: str = ""
    nominal_value: float | str = ""
    currency: str = "AUS"
    value_year: int = 2023
    adjustment_factor: float = 1.0
    pdf: PDFConfig = field(default_factory=PDFConfig)
    comments: str = ""


@dataclass
class PriceGroup:
    id: str
    pdf: PDFConfig = field(default_factory=PDFConfig)
    lines: list[PriceLine] = field(default_factory=list)


@dataclass
class ReferencePriceSettings:
    country: str = "Australia"
    year: int = 2023
    currency_conversion_range: str = "5 years"
    currency_conversion_measure: str = "Median"
    groups: list[PriceGroup] = field(default_factory=list)


@dataclass
class OutcomeScenarioSettings:
    period_ranges: list[str] = field(default_factory=lambda: ["..."])
    outcome_weights: list[str] = field(default_factory=lambda: ["1.0"])
    periods_without_repeat: int | str = 0
    max_repeats: int | str = "None"


@dataclass
class EventOutcome:
    id: str
    scenarios: dict[int, OutcomeScenarioSettings] = field(default_factory=dict)


@dataclass
class ModelEvent:
    id: str
    depends_on: list[str] = field(default_factory=list)
    outcomes: list[EventOutcome] = field(default_factory=list)


@dataclass
class QuantityLine:
    id: str
    value: str = ""  # Reference PriceLine ID
    stakeholder_group: str = ""
    geographic_zone: str = ""
    period_ranges: list[str] = field(default_factory=list)
    quantities: list[str] = field(default_factory=list)
    pdf: PDFConfig = field(default_factory=PDFConfig)
    outcome_dependency: str = "None"
    comments: str = ""


@dataclass
class QuantityGroup:
    id: str
    group_value_type: str = "Costs"  # "Costs" or "Benefits"
    pdf: PDFConfig = field(default_factory=PDFConfig)
    lines: list[QuantityLine] = field(default_factory=list)


@dataclass
class QuantityScenario:
    scenario_index: int
    description: str = ""
    groups: list[QuantityGroup] = field(default_factory=list)


@dataclass
class CBAConfig:
    """Complete, GUI-independent specification of a RUBICS CBA model."""

    monte_carlo: MonteCarloSettings = field(default_factory=MonteCarloSettings)
    discount_rate: DiscountRateSettings = field(default_factory=DiscountRateSettings)
    distribution_analysis: DistributionAnalysisSettings = field(
        default_factory=DistributionAnalysisSettings
    )
    functions: list[CustomFunction] = field(default_factory=list)
    parameters: list[Parameter] = field(default_factory=list)
    reference_prices: ReferencePriceSettings = field(default_factory=ReferencePriceSettings)
    events: list[ModelEvent] = field(default_factory=list)
    scenarios: list[QuantityScenario] = field(default_factory=list)

    def metadata_summary(self) -> dict[str, Any]:
        return {
            "n_simulations": self.monte_carlo.n_simulations,
            "seed": self.monte_carlo.seed,
            "n_scenarios": len(self.scenarios),
            "n_price_groups": len(self.reference_prices.groups),
            "n_parameters": len(self.parameters),
            "n_functions": len(self.functions),
            "n_events": len(self.events),
        }

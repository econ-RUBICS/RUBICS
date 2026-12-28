"""Distributional analysis weight matrices (simple and isoelastic income-derived weights)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .models import DistributionAnalysisSettings


def compute_income_weights(
    income_matrix: list[list[float]],
    population_average_income: float,
    income_weighting_parameter: float,
) -> list[list[float]]:
    """Compute distributional weights w_ij = (Y_bar / Y_ij) ** eta."""
    weights: list[list[float]] = []
    pop_inc = float(population_average_income)
    eta = float(income_weighting_parameter)
    for row in income_matrix:
        w_row: list[float] = []
        for val in row:
            try:
                sub_inc = float(val)
                if sub_inc == 0.0:
                    w_row.append(float("nan"))
                else:
                    w_row.append(float(np.around((pop_inc / sub_inc) ** eta, 6)))
            except (ValueError, TypeError, ZeroDivisionError):
                w_row.append(float("nan"))
        weights.append(w_row)
    return weights


def effective_weight_matrix(settings: DistributionAnalysisSettings) -> list[list[float]]:
    """Return the active weight matrix (either direct simple weights or computed income weights)."""
    if settings.mode == "income" and settings.income_matrix:
        return compute_income_weights(
            settings.income_matrix,
            settings.population_average_income,
            settings.income_weighting_parameter,
        )
    if settings.weight_matrix:
        return [[float(v) for v in row] for row in settings.weight_matrix]
    return [[1.0 for _ in settings.geographies] for _ in settings.stakeholders]


def build_weight_dataframe(settings: DistributionAnalysisSettings) -> pd.DataFrame:
    """Return a tidy DataFrame with columns ['stakeholder', 'geography', 'weight'].

    Always includes a blank ('', '', 1.0) row for untagged quantity lines.
    """
    rows: list[dict[str, object]] = [{"stakeholder": "", "geography": "", "weight": 1.0}]
    if settings.has_data():
        w_mat = effective_weight_matrix(settings)
        for i, stk in enumerate(settings.stakeholders):
            for j, geo in enumerate(settings.geographies):
                w_val = w_mat[i][j] if i < len(w_mat) and j < len(w_mat[i]) else 1.0
                rows.append({"stakeholder": stk, "geography": geo, "weight": float(w_val)})
    return pd.DataFrame(rows)


def format_weight_table(settings: DistributionAnalysisSettings) -> str:
    """Return a fixed-width text table of the current weights for GUI display."""
    if not settings.has_data():
        return ""
    w_mat = effective_weight_matrix(settings)
    df = pd.DataFrame(w_mat, columns=settings.geographies)
    df.insert(0, "DA Table", settings.stakeholders)
    return df.round(3).to_string(index=False)

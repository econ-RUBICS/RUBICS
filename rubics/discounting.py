"""Discount rate schedules (Constant, Stepped, Gamma time-declining) and Monte Carlo discount factors."""

from __future__ import annotations

import numpy as np

from .distributions import sample_pdf
from .models import DiscountRateSettings


def compute_base_discount_rates(settings: DiscountRateSettings, n_periods: int) -> np.ndarray:
    """Return a 1D array of length n_periods containing annual discount rates (as decimals).

    Period 0 always has a discount rate of 0.0 (discount factor = 1.0 at t=0).
    """
    rates = np.zeros(n_periods, dtype=float)
    method = settings.method

    if method == "Constant":
        rates[:] = float(settings.discount_rate) / 100.0
    elif method == "Stepped":
        last_end = 0
        for pr_str, rate in zip(settings.step_ranges, settings.step_rates):
            pr = str(pr_str).strip()
            if not pr:
                continue
            start_s, end_s = [p.strip() for p in pr.split(",")]
            start = int(start_s)
            end = min(int(end_s) + 1, n_periods)
            rates[start:end] = float(rate) / 100.0
            last_end = end
        if last_end < n_periods:
            rates[last_end:n_periods] = float(settings.step_thereafter) / 100.0
    elif method == "Gamma time declining":
        mu = float(settings.discount_rate) / 100.0
        sig = float(settings.discount_rate_sigma) / 100.0
        if mu == 0.0:
            rates[:] = 0.0
        else:
            t_vals = np.arange(n_periods, dtype=float)
            rates = mu / (1.0 + ((t_vals - 1.0) * (sig**2)) / mu)
    else:
        raise ValueError(f"Unsupported discounting method: '{method}'")

    if n_periods > 0:
        rates[0] = 0.0
    return rates


def build_discount_factor_array(
    settings: DiscountRateSettings,
    n_simulations: int,
    n_periods: int,
    rng: np.random.Generator,
    parameter_arrays: dict[str, np.ndarray] | None = None,
) -> np.ndarray:
    """Return a (n_simulations, n_periods) array of cumulative discount factors."""
    base_1d = compute_base_discount_rates(settings, n_periods)
    base_2d = np.tile(base_1d, (n_simulations, 1))
    mc_factors = sample_pdf(settings.pdf, n_simulations, n_periods, rng, parameter_arrays)
    return np.cumprod(1.0 / (1.0 + mc_factors * base_2d), axis=1)

"""1D interpolation builders and piecewise period-range expression evaluation."""

from __future__ import annotations

import re
from typing import Callable

import numpy as np
from scipy import interpolate

from .models import CustomFunction


SAFE_MATH_NAMESPACE: dict[str, object] = {
    "np": np,
    "min": np.minimum,
    "max": np.maximum,
    "ceil": np.ceil,
    "fabs": np.fabs,
    "floor": np.floor,
    "trunc": np.trunc,
    "exp": np.exp,
    "expm1": np.expm1,
    "log": np.log,
    "pow": np.power,
    "sqrt": np.sqrt,
    "pi": np.pi,
    "e": np.e,
    "clip": np.clip,
    "inf": np.inf,
    "abs": np.abs,
}

_IDENT_RE = re.compile(r"\b[a-zA-Z_][a-zA-Z0-9_]*\b")


def build_interpolator(func_cfg: CustomFunction) -> Callable[[np.ndarray], np.ndarray]:
    """Build a 1D scipy interpolator from a CustomFunction definition."""
    xs = np.asarray(func_cfg.x_values, dtype=float)
    ys = np.asarray(func_cfg.y_values, dtype=float)
    if xs.size < 2 or xs.size != ys.size:
        raise ValueError(f"Function '{func_cfg.id}' requires at least 2 matching x and y points.")

    method = func_cfg.interpolation_method
    if method == "Nearest":
        return interpolate.interp1d(xs, ys, kind="nearest")
    if method == "Previous":
        return interpolate.interp1d(xs, ys, kind="previous")
    if method == "Next":
        return interpolate.interp1d(xs, ys, kind="next")
    if method == "Linear":
        return interpolate.interp1d(xs, ys, kind="linear")
    if method == "Cubic spline":
        return interpolate.CubicSpline(xs, ys)
    if method == "Akima":
        return interpolate.Akima1DInterpolator(xs, ys)
    if method == "Smoothed cubic spline":
        smoother = float(func_cfg.smoothing_parameter)
        max_sq_resids = interpolate.UnivariateSpline(xs, ys, s=np.inf).get_residual()
        return interpolate.UnivariateSpline(xs, ys, s=smoother * max_sq_resids)

    raise ValueError(f"Unsupported interpolation method: '{method}'")


def extract_parameter_dependencies(
    expressions: list[str],
    function_names: set[str],
) -> set[str]:
    """Identify parameter names referenced in a list of expression strings."""
    deps: set[str] = set()
    for expr in expressions:
        for token in _IDENT_RE.findall(str(expr)):
            if token in SAFE_MATH_NAMESPACE or token in function_names or token == "None":
                continue
            deps.add(token)
    return deps


def evaluate_expression_stream(
    n_simulations: int,
    n_periods: int,
    period_ranges: list[str],
    expressions: list[str],
    parameter_arrays: dict[str, np.ndarray],
    function_dict: dict[str, Callable] | None = None,
) -> np.ndarray:
    """Evaluate piecewise period-range expressions into an (n_simulations, n_periods) array.

    Supports:
    - "start,end" inclusive ranges (e.g. "0,10")
    - "..." or "…" meaning from the previous end through n_periods - 1
    - References to time 't', user parameters, custom functions, and math ops.
    """
    out_array = np.zeros((n_simulations, n_periods), dtype=float)
    funcs = function_dict or {}

    if not period_ranges or not expressions:
        return out_array

    prev_end = 0
    for pr_raw, expr_raw in zip(period_ranges, expressions):
        pr = str(pr_raw).strip()
        expr = str(expr_raw).strip()
        if not pr or not expr:
            continue

        if pr in ("...", "…"):
            start = prev_end
            end = n_periods
        else:
            parts = [p.strip() for p in pr.split(",")]
            start = int(parts[0])
            end = int(parts[1]) + 1
            end = min(end, n_periods)
        prev_end = end

        if start >= n_periods or start >= end:
            continue

        # Build a restricted evaluation environment with sliced parameter arrays
        local_env: dict[str, object] = {}
        local_env.update(SAFE_MATH_NAMESPACE)
        local_env.update(funcs)
        for p_name, p_arr in parameter_arrays.items():
            local_env[p_name] = p_arr[:, start:end]

        result = eval(expr, {"__builtins__": {}}, local_env)  # noqa: S307
        out_array[:, start:end] = result

    return out_array


def preview_quantity_stream(
    period_ranges: list[str],
    expressions: list[str],
    parameter_arrays: dict[str, np.ndarray] | None = None,
    function_dict: dict[str, Callable] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate a deterministic 1-simulation preview stream for plotting in the GUI."""
    nums: list[int] = []
    for pr in period_ranges:
        for tok in re.split(r",|\s+", str(pr).strip()):
            if tok.isdigit():
                nums.append(int(tok))
    n_periods = (max(nums) + 1) if nums else 1

    params: dict[str, np.ndarray] = {"t": np.arange(n_periods, dtype=float).reshape(1, -1)}
    if parameter_arrays:
        for k, v in parameter_arrays.items():
            params[k] = v[:1, :n_periods]

    arr = evaluate_expression_stream(
        n_simulations=1,
        n_periods=n_periods,
        period_ranges=period_ranges,
        expressions=expressions,
        parameter_arrays=params,
        function_dict=function_dict,
    )
    return np.arange(n_periods, dtype=float), arr[0]

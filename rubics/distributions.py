"""Probability distribution functions, analytical mean tests, and Monte Carlo sampling."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import interpolate
from scipy.stats import beta, expon, fisk, foldnorm, lognorm, rv_continuous, triang, truncnorm, uniform

from .models import PDFConfig


class CustomKinkedPDF(rv_continuous):
    """Piecewise-linear custom probability distribution defined by (x, y) control points."""

    def __init__(self, x_points: np.ndarray, y_points: np.ndarray, **kwargs: Any) -> None:
        xs = np.asarray(x_points, dtype=float)
        ys = np.asarray(y_points, dtype=float)
        if xs.size < 2 or xs.size != ys.size:
            raise ValueError("Custom Kinked PDF requires at least 2 matching x and y points.")

        order = np.argsort(xs)
        xs = xs[order]
        ys = ys[order]

        widths = np.diff(xs)
        seg_areas = 0.5 * widths * (ys[:-1] + ys[1:])
        total_area = float(np.sum(seg_areas))
        if total_area <= 0:
            raise ValueError("Custom Kinked PDF must have positive area under the curve.")

        self._xs = xs
        self._ys_norm = ys / total_area
        self._zone_areas = seg_areas / total_area
        self._cum_areas = np.concatenate([[0.0], np.cumsum(self._zone_areas)])
        self._prob_df = interpolate.interp1d(
            x=self._xs,
            y=self._ys_norm,
            bounds_error=False,
            fill_value=0.0,
        )

        # Analytical mean of piecewise-linear PDF over each trapezoid [x_i, x_{i+1}]
        mean_acc = 0.0
        for i in range(len(xs) - 1):
            x0, x1 = xs[i], xs[i + 1]
            y0, y1 = self._ys_norm[i], self._ys_norm[i + 1]
            dx = x1 - x0
            # Integral of x * (y0 + (y1 - y0)*(x - x0)/dx) dx from x0 to x1
            mean_acc += dx * (x0 * (2 * y0 + y1) + x1 * (y0 + 2 * y1)) / 6.0
        self.analytical_mean = float(mean_acc)

        super().__init__(name="custom_kinks", a=float(xs[0]), b=float(xs[-1]), **kwargs)

    def _pdf(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(self._prob_df(x), dtype=float)

    def _cdf(self, x: np.ndarray) -> np.ndarray:
        x_arr = np.asarray(x, dtype=float)
        out = np.zeros_like(x_arr, dtype=float)
        out[x_arr >= self._xs[-1]] = 1.0

        mask = (x_arr > self._xs[0]) & (x_arr < self._xs[-1])
        if np.any(mask):
            xm = x_arr[mask]
            idx = np.searchsorted(self._xs, xm, side="right") - 1
            idx = np.clip(idx, 0, len(self._xs) - 2)
            x0 = self._xs[idx]
            y0 = self._ys_norm[idx]
            yx = self._prob_df(xm)
            out[mask] = self._cum_areas[idx] + 0.5 * (xm - x0) * (y0 + yx)
        return out

    def _ppf(self, q: np.ndarray) -> np.ndarray:
        """Exact closed-form inverse CDF (much faster than numerical root finding)."""
        q_arr = np.asarray(q, dtype=float)
        out = np.empty_like(q_arr, dtype=float)
        out[q_arr <= 0.0] = self._xs[0]
        out[q_arr >= 1.0] = self._xs[-1]

        mask = (q_arr > 0.0) & (q_arr < 1.0)
        if np.any(mask):
            qm = q_arr[mask]
            idx = np.searchsorted(self._cum_areas, qm, side="right") - 1
            idx = np.clip(idx, 0, len(self._xs) - 2)
            rem = qm - self._cum_areas[idx]
            x0 = self._xs[idx]
            x1 = self._xs[idx + 1]
            y0 = self._ys_norm[idx]
            y1 = self._ys_norm[idx + 1]
            slope = (y1 - y0) / (x1 - x0)

            # Solve 0.5 * slope * u^2 + y0 * u - rem = 0 for u = x - x0
            u = np.empty_like(qm)
            flat = np.isclose(slope, 0.0)
            u[flat] = rem[flat] / y0[flat]
            non_flat = ~flat
            disc = np.maximum(y0[non_flat] ** 2 + 2.0 * slope[non_flat] * rem[non_flat], 0.0)
            u[non_flat] = (-y0[non_flat] + np.sqrt(disc)) / slope[non_flat]
            out[mask] = x0 + u
        return out


def pdf_mean_test(pdf: PDFConfig) -> float:
    """Return the rounded analytical mean of a PDFConfig, or np.nan if invalid/parameterized."""
    try:
        t = pdf.pdf_type
        if t in ("Uniform", "Bounded normal-like"):
            return float(np.around((float(pdf.pdf_min) + float(pdf.pdf_max)) / 2.0, 3))
        if t == "Triangular":
            return float(np.around((float(pdf.pdf_min) + float(pdf.pdf_max) + float(pdf.pdf_mode)) / 3.0, 3))
        if t == "PERT":
            return float(
                np.around((float(pdf.pdf_min) + 4.0 * float(pdf.pdf_mode) + float(pdf.pdf_max)) / 6.0, 3)
            )
        if t == "Truncated normal":
            mean_val = truncnorm.stats(a=0, b=np.inf, loc=float(pdf.pdf_mean), scale=float(pdf.pdf_stdev), moments="m")
            return float(np.around(mean_val, 3))
        if t == "Folded normal":
            mu = float(pdf.pdf_mean)
            sig = float(pdf.pdf_stdev)
            mean_val = foldnorm.stats(c=(mu / sig), loc=0, scale=sig, moments="m")
            return float(np.around(mean_val, 3))
        if t == "Exponential":
            mean_val = expon.stats(scale=(1.0 / float(pdf.pdf_lambda)), moments="m")
            return float(np.around(mean_val, 3))
        if t == "Log-logistic":
            mean_val = fisk.stats(c=float(pdf.pdf_shape), scale=float(pdf.pdf_median), moments="m")
            return float(np.around(mean_val, 3))
        if t == "Log-normal":
            mean_val = lognorm.stats(s=float(pdf.pdf_stdev), scale=np.exp(float(pdf.pdf_mean)), moments="m")
            return float(np.around(mean_val, 3))
        if t == "Custom Kinked PDF":
            xs = np.array([float(v) for v in (pdf.pdf_xs or [])])
            ys = np.array([float(v) for v in (pdf.pdf_ys or [])])
            dist = CustomKinkedPDF(xs, ys)
            return float(np.around(dist.analytical_mean, 3))
    except (ValueError, TypeError, ZeroDivisionError, IndexError):
        return float("nan")
    return float("nan")


def _resolve_scalar_or_param(
    raw_value: float | str | None,
    parameter_arrays: dict[str, np.ndarray] | None,
) -> float | np.ndarray:
    """Convert a PDF parameter to float or look up a precomputed parameter array."""
    if raw_value is None:
        return 0.0
    try:
        return float(raw_value)
    except (ValueError, TypeError):
        key = str(raw_value).strip()
        if parameter_arrays and key in parameter_arrays:
            return parameter_arrays[key]
        raise KeyError(f"PDF parameter '{key}' is neither a number nor a defined parameter.")


def sample_pdf(
    pdf: PDFConfig,
    n_simulations: int,
    n_periods: int,
    rng: np.random.Generator,
    parameter_arrays: dict[str, np.ndarray] | None = None,
) -> np.ndarray:
    """Generate a Monte Carlo multiplier array of shape (n_simulations, 1) or (n_simulations, n_periods)."""
    dims = (n_simulations, n_periods) if pdf.rand_each_t else (n_simulations, 1)
    t = pdf.pdf_type

    if not pdf.is_active():
        return np.ones(dims, dtype=float)

    if t == "Uniform":
        lo = _resolve_scalar_or_param(pdf.pdf_min, parameter_arrays)
        hi = _resolve_scalar_or_param(pdf.pdf_max, parameter_arrays)
        return np.asarray(uniform.rvs(loc=lo, scale=hi - lo, size=dims, random_state=rng), dtype=float)

    if t == "Bounded normal-like":
        lo = _resolve_scalar_or_param(pdf.pdf_min, parameter_arrays)
        hi = _resolve_scalar_or_param(pdf.pdf_max, parameter_arrays)
        a = uniform.rvs(loc=lo, scale=hi - lo, size=dims, random_state=rng)
        b = uniform.rvs(loc=lo, scale=hi - lo, size=dims, random_state=rng)
        c = uniform.rvs(loc=lo, scale=hi - lo, size=dims, random_state=rng)
        return np.asarray((a + b + c) / 3.0, dtype=float)

    if t == "Triangular":
        lo = _resolve_scalar_or_param(pdf.pdf_min, parameter_arrays)
        hi = _resolve_scalar_or_param(pdf.pdf_max, parameter_arrays)
        mode = _resolve_scalar_or_param(pdf.pdf_mode, parameter_arrays)
        c = (mode - lo) / (hi - lo)
        return np.asarray(triang.rvs(c=c, loc=lo, scale=hi - lo, size=dims, random_state=rng), dtype=float)

    if t == "PERT":
        lo = _resolve_scalar_or_param(pdf.pdf_min, parameter_arrays)
        hi = _resolve_scalar_or_param(pdf.pdf_max, parameter_arrays)
        mode = _resolve_scalar_or_param(pdf.pdf_mode, parameter_arrays)
        r = hi - lo
        a = 1.0 + 4.0 * (mode - lo) / r
        b = 1.0 + 4.0 * (hi - mode) / r
        return np.asarray(beta.rvs(a=a, b=b, loc=lo, scale=r, size=dims, random_state=rng), dtype=float)

    if t == "Folded normal":
        mu = _resolve_scalar_or_param(pdf.pdf_mean, parameter_arrays)
        sig = _resolve_scalar_or_param(pdf.pdf_stdev, parameter_arrays)
        return np.asarray(foldnorm.rvs(c=mu / sig, loc=0, scale=sig, size=dims, random_state=rng), dtype=float)

    if t == "Truncated normal":
        mu = _resolve_scalar_or_param(pdf.pdf_mean, parameter_arrays)
        sig = _resolve_scalar_or_param(pdf.pdf_stdev, parameter_arrays)
        return np.asarray(
            truncnorm.rvs(a=0, b=np.inf, loc=mu, scale=sig, size=dims, random_state=rng), dtype=float
        )

    if t == "Exponential":
        lam = _resolve_scalar_or_param(pdf.pdf_lambda, parameter_arrays)
        return np.asarray(expon.rvs(scale=1.0 / lam, size=dims, random_state=rng), dtype=float)

    if t == "Log-logistic":
        shape = _resolve_scalar_or_param(pdf.pdf_shape, parameter_arrays)
        med = _resolve_scalar_or_param(pdf.pdf_median, parameter_arrays)
        return np.asarray(fisk.rvs(c=shape, scale=med, size=dims, random_state=rng), dtype=float)

    if t == "Log-normal":
        mu = _resolve_scalar_or_param(pdf.pdf_mean, parameter_arrays)
        sig = _resolve_scalar_or_param(pdf.pdf_stdev, parameter_arrays)
        return np.asarray(lognorm.rvs(s=sig, scale=np.exp(mu), size=dims, random_state=rng), dtype=float)

    if t == "Custom Kinked PDF":
        raw_xs = pdf.pdf_xs or []
        raw_ys = pdf.pdf_ys or []
        try:
            xs = np.array([float(v) for v in raw_xs], dtype=float)
            ys = np.array([float(v) for v in raw_ys], dtype=float)
            dist = CustomKinkedPDF(xs, ys)
            u = rng.uniform(0.0, 1.0, size=dims)
            return np.asarray(dist._ppf(u), dtype=float)
        except ValueError:
            # Parameterized custom kink points across periods
            n_pts = len(raw_xs)
            xs_mat = np.zeros((n_pts, n_periods), dtype=float)
            ys_mat = np.zeros((n_pts, n_periods), dtype=float)
            for idx, (vx, vy) in enumerate(zip(raw_xs, raw_ys)):
                rx = _resolve_scalar_or_param(vx, parameter_arrays)
                ry = _resolve_scalar_or_param(vy, parameter_arrays)
                xs_mat[idx, :] = rx[0, :] if isinstance(rx, np.ndarray) else rx
                ys_mat[idx, :] = ry[0, :] if isinstance(ry, np.ndarray) else ry

            out = np.zeros((n_simulations, n_periods), dtype=float)
            for period in range(n_periods):
                dist = CustomKinkedPDF(xs_mat[:, period], ys_mat[:, period])
                u = rng.uniform(0.0, 1.0, size=n_simulations)
                out[:, period] = dist._ppf(u)
            return out

    raise ValueError(f"Unsupported PDF type: '{t}'")

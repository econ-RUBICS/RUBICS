"""Unit tests for rubics.distributions (all 10 PDFs, mean tests, and CustomKinkedPDF)."""

from __future__ import annotations

import numpy as np
import pytest

from rubics.distributions import CustomKinkedPDF, pdf_mean_test, sample_pdf
from rubics.models import PDFConfig


@pytest.mark.parametrize(
    "pdf,expected_mean",
    [
        (PDFConfig(pdf_type="Uniform", pdf_min=0.8, pdf_max=1.2), 1.0),
        (PDFConfig(pdf_type="Bounded normal-like", pdf_min=0.8, pdf_max=1.2), 1.0),
        (PDFConfig(pdf_type="Triangular", pdf_min=0.7, pdf_mode=1.0, pdf_max=1.3), 1.0),
        (PDFConfig(pdf_type="PERT", pdf_min=0.7, pdf_mode=1.0, pdf_max=1.3), 1.0),
        (PDFConfig(pdf_type="Exponential", pdf_lambda=1.0), 1.0),
        (PDFConfig(pdf_type="Log-logistic", pdf_median=1.0, pdf_shape=50.0), 1.001),
        (PDFConfig(pdf_type="Log-normal", pdf_mean=0.0, pdf_stdev=0.02), 1.0),
        (PDFConfig(pdf_type="Folded normal", pdf_mean=1.0, pdf_stdev=0.02), 1.0),
        (PDFConfig(pdf_type="Truncated normal", pdf_mean=1.0, pdf_stdev=0.02), 1.016),
    ],
)
def test_pdf_mean_test_and_sampling(pdf: PDFConfig, expected_mean: float) -> None:
    rng = np.random.default_rng(12345)
    mean_est = pdf_mean_test(pdf)
    assert np.isclose(mean_est, expected_mean, atol=0.01)

    samples = sample_pdf(pdf, n_simulations=10000, n_periods=5, rng=rng)
    assert samples.shape == (10000, 1)
    assert np.isclose(float(np.mean(samples)), mean_est, atol=0.03)


def test_rand_each_t_shape() -> None:
    rng = np.random.default_rng(42)
    pdf = PDFConfig(pdf_type="Uniform", pdf_min=0.9, pdf_max=1.1, rand_each_t=True)
    samples = sample_pdf(pdf, n_simulations=200, n_periods=12, rng=rng)
    assert samples.shape == (200, 12)
    assert not np.allclose(samples[:, 0], samples[:, 1])


def test_custom_kinked_pdf_symmetric_triangle() -> None:
    xs = np.array([0.8, 1.0, 1.2])
    ys = np.array([0.0, 1.0, 0.0])
    dist = CustomKinkedPDF(xs, ys)
    assert np.isclose(dist.analytical_mean, 1.0, atol=1e-6)
    assert np.isclose(dist._cdf(np.array([1.0]))[0], 0.5, atol=1e-6)
    assert np.isclose(dist._ppf(np.array([0.5]))[0], 1.0, atol=1e-6)

    rng = np.random.default_rng(99)
    pdf = PDFConfig(pdf_type="Custom Kinked PDF", pdf_xs=["0.8", "1.0", "1.2"], pdf_ys=["0.0", "1.0", "0.0"])
    samples = sample_pdf(pdf, n_simulations=10000, n_periods=3, rng=rng)
    assert samples.shape == (10000, 1)
    assert np.isclose(float(np.mean(samples)), 1.0, atol=0.01)
    assert np.all((samples >= 0.8) & (samples <= 1.2))

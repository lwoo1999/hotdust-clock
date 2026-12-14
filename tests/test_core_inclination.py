import numpy as np
import pytest
from scipy.integrate import trapezoid

from hotdust_clock.robustness.inclination import (
    angular_factor,
    central_half_width_dex,
    multiplier_percentile,
)


def test_angular_factor_is_normalised_over_the_sphere():
    mu = np.linspace(0.0, 1.0, 200_001)
    assert trapezoid(angular_factor(mu), mu) == pytest.approx(1.0, rel=1e-9)


def test_percentiles_match_the_frozen_analytic_table():
    # 16/50/84 percentiles of m tabulated in the original analysis.
    table = {
        30: (0.4032, 0.4363, 0.4737),
        45: (0.4212, 0.5049, 0.6170),
        60: (0.4465, 0.6222, 0.9312),
    }
    for theta, expected in table.items():
        got = [multiplier_percentile(theta, p) for p in (0.16, 0.50, 0.84)]
        np.testing.assert_allclose(got, expected, atol=5e-5)


def test_percentiles_match_monte_carlo():
    rng = np.random.default_rng(1)
    mu = rng.uniform(np.cos(np.deg2rad(45.0)), 1.0, 400_000)
    m = 1.0 / angular_factor(mu)
    for p in (0.16, 0.5, 0.84):
        assert np.quantile(m, p) == pytest.approx(
            multiplier_percentile(45.0, p), rel=2e-3
        )


def test_manuscript_half_widths():
    widths = [central_half_width_dex(t, coverage=0.68) for t in (30, 45, 60)]
    assert [round(w, 3) for w in widths[:2]] == [0.035, 0.083]
    assert round(widths[2], 2) == 0.16

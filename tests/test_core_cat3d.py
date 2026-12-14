import numpy as np
import pytest

from hotdust_clock.robustness.cat3d import compare_log_cf


def test_compare_log_cf_synthetic():
    rng = np.random.default_rng(3)
    a = rng.normal(-0.2, 0.2, 5000)
    b = a + 0.04 + rng.normal(0, 0.01, a.size)
    b[:10] += 1.0  # outliers beyond 0.1 dex
    a[-1] = np.nan  # dropped
    s = compare_log_cf(a, b, within_dex=0.1)
    assert s["n"] == a.size - 1
    assert s["median"] == pytest.approx(0.04, abs=2e-3)
    assert s["p16"] < s["median"] < s["p84"]
    assert s["frac_within"] == pytest.approx(1 - 10 / s["n"])
    assert s["spearman_rho"] > 0.98


def test_misaligned_inputs_rejected():
    with pytest.raises(ValueError):
        compare_log_cf([0.0, 1.0], [0.0], within_dex=0.1)

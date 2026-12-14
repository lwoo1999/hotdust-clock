"""CF_k residual is the qsokit regression, stored with its coefficients."""

import numpy as np
import pytest
from qsokit.cf import residual_cf_k
from qsokit.errors import ContractError

from hotdust_clock.sample.cfk import fit_cf_k


def test_residual_matches_qsokit_and_keeps_coefficients():
    rng = np.random.default_rng(1)
    n = 12
    log_l5100 = rng.normal(45.0, 0.2, n)
    z = rng.uniform(0.5, 1.5, n)
    log_mbh = rng.normal(8.5, 0.3, n)
    coef = np.array([-0.3, 0.05, 0.04, 13.0])
    log_cf = (
        coef[0] * log_l5100
        + coef[1] * np.log10(1.0 + z)
        + coef[2] * log_mbh
        + coef[3]
        + rng.normal(0.0, 0.01, n)
    )
    mask = np.ones(n, dtype=bool)
    mask[0] = False
    log_cf = log_cf.copy()
    log_cf[1] = np.nan
    fit = fit_cf_k(log_cf, log_l5100, z, log_mbh, mask=mask)
    finite = mask & np.isfinite(log_cf)
    expected, expected_coef = residual_cf_k(
        log_cf[finite], log_l5100[finite], z[finite], log_mbh[finite]
    )
    np.testing.assert_array_equal(fit.coefficients, expected_coef)
    assert fit.coefficients.shape == (4,)
    np.testing.assert_array_equal(fit.residual[finite], expected)
    assert np.isnan(fit.residual[0])
    assert np.isnan(fit.residual[1])


def test_empty_mask_has_no_coefficients_and_short_mask_raises():
    empty = fit_cf_k(
        np.array([1.0, 2.0]),
        np.array([45.0, 45.0]),
        np.array([1.0, 1.0]),
        np.array([8.0, 8.0]),
        mask=np.zeros(2, dtype=bool),
    )
    assert empty.coefficients is None
    assert np.isnan(empty.residual).all()
    with pytest.raises(ContractError):
        fit_cf_k(
            np.ones(3),
            np.full(3, 45.0),
            np.ones(3),
            np.full(3, 8.0),
            mask=np.ones(3, dtype=bool),
        )

"""Repeat matching, censored fractions, A_V exclusion and paired deltas."""

import numpy as np
from qsokit.sed.censoring import BLEND_UPPER, DETECTION, UPPER_LIMIT, classify

from hotdust_clock.sample.diagnostics import (
    av_exclusion_rate,
    both_pass_delta,
    censored_fraction,
    finite_percentiles,
    one_to_one_match,
    quality_reject_counts,
    repeat_offsets,
    repeat_redshift_ok,
    successful_fit_mask,
)

ARCSEC = 1.0 / 3600.0


def test_one_to_one_radius_and_ambiguity():
    ra_sdss = np.array([0.0, 0.4 * ARCSEC, 10.0])
    dec_sdss = np.zeros(3)
    ra_desi = np.array([0.0, 2.0 * ARCSEC, 10.0, 10.0])
    dec_desi = np.zeros(4)
    match = one_to_one_match(ra_desi, dec_desi, ra_sdss, dec_sdss, radius_arcsec=1.0)
    # DESI 0 sees two SDSS within 1 arcsec. DESI 1 is outside 1 arcsec.
    # DESI 2 and 3 share one SDSS, so neither is unique.
    np.testing.assert_array_equal(match, [-1, -1, -1, -1])
    unique = one_to_one_match(
        np.array([0.5 * ARCSEC]),
        np.array([0.0]),
        np.array([0.0, 10.0]),
        np.array([0.0, 0.0]),
        radius_arcsec=1.0,
    )
    np.testing.assert_array_equal(unique, [0])
    on_radius = one_to_one_match(
        np.array([ARCSEC]),
        np.array([0.0]),
        np.array([0.0]),
        np.array([0.0]),
        radius_arcsec=1.0,
    )
    np.testing.assert_array_equal(on_radius, [0])


def test_redshift_cut_uses_the_sdss_denominator_and_is_strict():
    ok = repeat_redshift_ok(
        np.array([1.02, 1.02]),
        np.array([1.0, 1.0]),
        dz_norm_max=0.01,
    )
    # |0.02| / 2 = 0.01, which is not strictly below 0.01.
    np.testing.assert_array_equal(ok, [False, False])
    below = repeat_redshift_ok(np.array([1.019]), np.array([1.0]), dz_norm_max=0.01)
    assert below[0]
    offsets = repeat_offsets(
        [0.1, -0.2, np.nan],
        [0.0, 0.4, 1.0],
        [1.0, 3.0, 5.0],
        keep=np.array([True, True, False]),
    )
    assert offsets["n"] == 2
    assert offsets["delta_log_cf"]["median"] == 0.2
    summary = finite_percentiles([1.0, 2.0, 3.0, 4.0])
    assert summary["n"] == 4
    assert summary["median"] == 2.5


def test_censored_fraction_sums_both_upper_kinds():
    detected = classify(3.0, 1.0, coverage=True, identifiable=True, nsigma=3.0)
    faint = classify(2.9, 1.0, coverage=True, identifiable=True, nsigma=3.0)
    blend = classify(10.0, 1.0, coverage=True, identifiable=False, nsigma=3.0)
    assert detected == DETECTION
    assert faint == UPPER_LIMIT
    assert blend == BLEND_UPPER
    status = np.array([detected, faint, blend, DETECTION])
    mask = np.array([True, True, True, False])
    rec = censored_fraction(status, mask)
    assert rec["n"] == 3
    assert rec["n_upper_limit"] == 1
    assert rec["n_blend_upper"] == 1
    assert rec["n_censored"] == 2
    assert rec["fraction"] == 2 / 3


def test_av_exclusion_includes_the_boundary():
    av = np.array([0.29, 0.3, 0.4, 0.1])
    eligible = np.array([True, True, True, False])
    rec = av_exclusion_rate(av, eligible, av_max=0.3)
    assert rec["n_eligible"] == 3
    assert rec["n_excluded"] == 2
    assert rec["fraction"] == 2 / 3
    fit_ok = successful_fit_mask(
        [True, True],
        [1.0, np.nan],
        [5.0, 5.0],
        [0.1, 0.1],
        [1.0, 1.0],
    )
    np.testing.assert_array_equal(fit_ok, [True, False])


def test_reject_counts_are_sequential_and_paired_delta_is_y_minus_x():
    counts = quality_reject_counts(
        success=np.array([False, True, True, True]),
        av=np.array([0.1, 0.3, 0.1, 0.1]),
        chi2=np.array([1.0, 1.0, 100.0, 1.0]),
        log_cf=np.array([0.0, 0.0, 0.0, -1.2]),
        survey=np.array(["sdss", "sdss", "sdss", "sdss"]),
        av_max=0.3,
        log_cf_min=-1.2,
        chi2_thresholds={"sdss": 50.0},
    )
    assert counts == {"not_success": 1, "av_ge_max": 1, "chi2_gate": 1, "cf_floor": 1}
    stats = both_pass_delta(
        delta_x=np.array([0.0, 1.0, 5.0]),
        delta_y=np.array([0.021, 1.0, 9.0]),
        pass_x=np.array([True, True, True]),
        pass_y=np.array([True, False, True]),
    )
    assert stats["n"] == 2
    assert stats["n_pass_x_not_y"] == 1
    assert stats["median"] == np.median([0.021, 4.0])

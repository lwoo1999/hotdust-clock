"""Frozen sample numbers. Skips until the derived products are present.

The expectations are the production counts and medians. Floats use
``rtol=1e-12``: the products were computed on Linux with numpy 1.24, and other
platforms differ in the last digits.
W3/W4 fractions have no stored production table; the typeset percent is frozen
and the value must round to it.
"""

from __future__ import annotations

import pytest

from hotdust_clock.config import load_paper_config
from hotdust_clock.sample.derived import DUST_TEMP, load_sources, numbers
from hotdust_clock.sample.table import (
    AV_PHYSICAL,
    CHI2,
    FIR_BIN_MAIN8,
    FIR_BIN_ZMATCH,
    FIR_BIN_ZSPLIT,
    IN_FIR_FINAL,
    IN_OII_FINAL,
    OII_BIN,
    PER_SOURCE_COLUMNS,
    W12_AVAILABLE,
)

# The products were computed on Linux with numpy 1.24; other platforms differ slightly.
_RTOL = 1e-12

_EXACT = {
    "sample.n_oii_preselection": 27609,
    "sample.n_oii_preselection_sdss": 21228,
    "sample.n_oii_preselection_desi": 6381,
    "sample.n_oii_final": 25886,
    "sample.n_oii_final_sdss": 19902,
    "sample.n_oii_final_desi": 5984,
    "sample.n_fir_preselection": 4405,
    "sample.n_fir_preselection_sdss": 2328,
    "sample.n_fir_preselection_desi": 2077,
    "sample.n_fir_final": 3983,
    "sample.n_fir_final_sdss": 2099,
    "sample.n_fir_final_desi": 1884,
    "sample.n_cf_floor_oii": 69,
    "sample.n_cf_floor_oii_sdss": 40,
    "sample.n_cf_floor_oii_desi": 29,
    "sample.n_cf_floor_fir": 39,
    "sample.n_cf_floor_fir_sdss": 4,
    "sample.n_cf_floor_fir_desi": 35,
    "sample.w12_n_oii": 38331,
    "sample.w12_n_both_oii": 38167,
    "sample.w12_n_fir": 240452,
    "sample.w12_n_both_fir": 239472,
    "sample.av_n_eligible_oii": 27501,
    "sample.av_n_excluded_oii": 886,
    "sample.av_n_eligible_fir": 4353,
    "sample.av_n_excluded_fir": 167,
    "sample.chi2_n_sdss": 286736,
    "sample.chi2_n_desi": 382884,
    "sample.n_repeat": 1207,
    "sample.ukidss_n_candidates": 1328,
    "sample.ukidss_n_both_pass": 1251,
}

_FLOATS = {
    "sample.w12_frac_oii": 38167 / 38331,
    "sample.w12_frac_fir": 239472 / 240452,
    "sample.av_frac_oii": 886 / 27501,
    "sample.av_frac_fir": 167 / 4353,
    "sample.chi2_threshold_sdss": 78.34490676894391,
    "sample.chi2_threshold_desi": 421.78076672770914,
    "sample.dust_temp_min": 500.00000000000006,
    "sample.dust_temp_max": 1999.9999999999998,
    "sample.repeat_median_log_l5100": -0.012954049432970294,
    "sample.repeat_median_log_cf": 0.018557684087440407,
    "sample.repeat_median_log_mbh": 0.01456647924248422,
    "sample.ukidss_delta_median": 0.021017905441958362,
    "sample.ukidss_delta_p16": -0.005249512914026866,
    "sample.ukidss_delta_p84": 0.06571351078947174,
}

_PRINTED = {
    "sample.n_oii_preselection": "27,609 (21,228 + 6,381)",
    "sample.n_oii_final": "25,886 (19,902 + 5,984)",
    "sample.n_fir_preselection": "4,405 (2,328 + 2,077)",
    "sample.n_fir_final": "3,983 (2,099 + 1,884)",
    "sample.n_cf_floor_oii": "69 (40 + 29)",
    "sample.n_cf_floor_fir": "39 (4 + 35)",
    "sample.w12_frac_oii": "99.6%",
    "sample.w12_frac_fir": "99.6%",
    "sample.av_frac_oii": "3.2%",
    "sample.av_frac_fir": "3.8%",
    "sample.dust_temp_min": "500",
    "sample.dust_temp_max": "2000",
    "sample.n_repeat": "1,207",
    "sample.ukidss_n_candidates": "1,328",
    "sample.ukidss_n_both_pass": "1,251",
    "sample.ukidss_delta_median": "+0.021",
    "sample.ukidss_delta_p16": "-0.005",
    "sample.ukidss_delta_p84": "+0.066",
}

_OII_COEF = (
    -0.3125942518321751,
    0.05298379074922044,
    0.05499572247044069,
    13.43269822983875,
)
_FIR_COEF = (
    -0.21823791553136399,
    0.06808006195208077,
    0.05150918691512832,
    9.18183462551179,
)


def test_frozen_sample_numbers(derived):
    got = {item.key: item for item in numbers(derived, load_paper_config())}
    for key, expected in _EXACT.items():
        assert got[key].value == expected
    for key, expected in _FLOATS.items():
        assert got[key].value == pytest.approx(expected, rel=_RTOL)
    for key, printed in _PRINTED.items():
        assert got[key].printed == printed
    # W3/W4 censored fractions of the two pre-selection samples (exact counts).
    assert got["sample.w3_frac_oii"].value == 1124 / 27609
    assert got["sample.w4_frac_oii"].value == (13633 + 4146) / 27609
    assert got["sample.w3_frac_fir"].value == 990 / 4405
    assert got["sample.w4_frac_fir"].value == (2960 + 708) / 4405


def test_frozen_sources_and_cfk(derived):
    frame = load_sources(derived)
    assert set(PER_SOURCE_COLUMNS) <= set(frame.columns)
    for name in (AV_PHYSICAL, CHI2, DUST_TEMP, W12_AVAILABLE, OII_BIN, FIR_BIN_MAIN8):
        assert name in frame.columns
    assert int(frame[IN_OII_FINAL].sum()) == 25886
    assert int(frame[IN_FIR_FINAL].sum()) == 3983
    assert int((frame[FIR_BIN_ZMATCH] >= 0).sum()) == 733
    payload = derived.json("sample/cf_k.json")
    assert payload["rebuilt"] is True
    assert payload["oii"]["coefficients"] == pytest.approx(_OII_COEF, rel=_RTOL)
    assert payload["fir"]["coefficients"] == pytest.approx(_FIR_COEF, rel=_RTOL)
    assert FIR_BIN_ZSPLIT in frame.columns

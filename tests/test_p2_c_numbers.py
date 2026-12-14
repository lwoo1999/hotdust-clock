"""Frozen manuscript numbers of the FIR branch.

Every value is recomputed from the derived products by
``hotdust_clock.fir.derived.numbers``; the expected values are the production
ones. Quantities the modified-blackbody refit feeds carry a 1e-8 tolerance
because the fit runs on the node, and the null Monte Carlo a 1e-6 tolerance
because it resamples the fit's draws.
"""

from __future__ import annotations

import importlib

import numpy as np
import pytest

from hotdust_clock.config import load_paper_config

CFG = load_paper_config()

# The manuscript's printed value of each key, for the report and for
# `docs/manuscript_numbers.md`.
PRINTED = {
    "fir.sfr_lowest_cf": "25.7",
    "fir.sfr_highest_cf": None,
    "fir.sfr_decline": "6",
    "fir.lir_suppression": "83%",
    "fir.dust_mass_max_msun": "10^8",
    "fir.zshift_delta": "0.008",
    "fir.eb_sfr_lowest_cf": "31.0",
    "fir.eb_av_lowest_cf": "0.96",
    "fir.av_lowest_cf": "0.83",
    "fir.null_offset_min": "-0.005",
    "fir.null_offset_max": "+0.032",
    "fir.null_frequency_morphology": "0",
    "fir.alternative_factor": "3",
    "fir.alternative_dex": "0.48",
    "fir.band_omission_w12": "7.9%",
    "fir.band_omission_w123": "6.1%",
    "fir.n_zmatch": "733",
    "fir.z_split": "1.63",
}

# (value, rtol). The products were made on Linux/numpy 1.24; recomputing the
# numbers on another platform differs in the last bits, hence rtol = 1e-12.
EXPECTED = {
    "fir.sfr_lowest_cf": (25.729724007768485, 1e-12),
    "fir.sfr_highest_cf": (153.041125226287, 1e-12),
    "fir.sfr_decline": (5.94802824857662, 1e-12),
    "fir.lir_suppression": (0.8318770593869821, 1e-12),
    "fir.log_dust_mass_min": (7.739832005627817, 1e-12),
    "fir.log_dust_mass_max": (8.359036126699113, 1e-12),
    "fir.dust_mass_max_msun": (228578893.83601713, 1e-12),
    "fir.zshift_delta": (-0.007573702730365284, 1e-12),
    "fir.eb_sfr_lowest_cf": (30.969406129212285, 1e-12),
    "fir.eb_av_lowest_cf": (0.9645349214681198, 1e-12),
    "fir.av_lowest_cf": (0.8253973957995868, 1e-12),
    "fir.null_offset_min": (-0.005308365893544886, 1e-12),
    "fir.null_offset_max": (0.03236906866246769, 1e-12),
    "fir.null_frequency_morphology": (0.0, 1e-12),
    "fir.alternative_factor": (3.0, 1e-12),
    "fir.alternative_dex": (0.47712125471966244, 1e-12),
    "fir.alternative_lbol_lbol_change": (-0.467868341366227, 1e-12),
    "fir.alternative_lbol_mbh_change": (-0.0027065859225441358, 1e-12),
    "fir.alternative_mbh_lbol_change": (0.006540328647332672, 1e-12),
    "fir.alternative_mbh_mbh_change": (0.4703203132227127, 1e-12),
    "fir.alternative_both_lbol_change": (0.47818027028044696, 1e-12),
    "fir.alternative_both_mbh_change": (0.4725268478997986, 1e-12),
    "fir.band_omission_w12": (0.07879844356009102, 1e-12),
    "fir.band_omission_w123": (0.061204944263486105, 1e-12),
    "fir.n_zmatch": (733.0, 0),
    "fir.z_split": (1.634905292059714, 1e-12),
}


def _missing_products() -> bool:
    try:
        importlib.import_module("hotdust_clock.oii.derived")
    except ModuleNotFoundError:
        return True
    return False


pytestmark = pytest.mark.skipif(
    _missing_products(),
    reason="the [O II] derived products are not part of this checkout",
)


@pytest.fixture(scope="module")
def computed(derived):
    from hotdust_clock.fir.derived import numbers

    return {number.key: number for number in numbers(derived, CFG)}


def test_every_key_is_covered(computed):
    assert set(computed) == set(EXPECTED)
    for key, number in computed.items():
        assert number.printed == PRINTED.get(key)
        assert number.where


@pytest.mark.parametrize("key", sorted(EXPECTED))
def test_number_matches_the_manuscript(computed, key):
    expected, tolerance = EXPECTED[key]
    value = computed[key].value
    if tolerance == 0:
        assert value == expected
    else:
        np.testing.assert_allclose(value, expected, rtol=tolerance, atol=0)


def test_printed_values_are_the_manuscript_text(computed):
    """The printed strings are the typeset values, not recomputed ones."""
    assert computed["fir.sfr_decline"].printed == "6"
    assert computed["fir.lir_suppression"].printed == "83%"
    assert computed["fir.eb_sfr_lowest_cf"].printed == "31.0"
    assert computed["fir.band_omission_w12"].printed == "7.9%"

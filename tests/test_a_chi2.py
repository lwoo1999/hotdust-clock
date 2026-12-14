"""Chi-squared MAD gate: formula, frozen thresholds, and strict inequality."""

import json
from pathlib import Path

import numpy as np
import pytest
from qsokit.errors import ContractError

from hotdust_clock.config import load_paper_config
from hotdust_clock.sample.chi2 import chi2_mask, estimate_survey_mad

FIXTURE = json.loads(
    (Path(__file__).parent / "fixtures" / "chi2_gate_production.json").read_text()
)


def test_paper_config_records_the_mad_scale():
    cfg = load_paper_config()
    assert cfg.get("sample.chi2_gate_k") == FIXTURE["k"]
    assert cfg.get("sample.chi2_mad_scale") == FIXTURE["mad_scale"]
    assert cfg.get("sample.log_lbol_precut") == 45.5
    assert cfg.get("sample.log_mbh_min") == 0.0
    assert cfg.get("sample.repeat_match_arcsec") == 1.0
    assert cfg.get("sample.repeat_dz_norm_max") == 0.01
    assert cfg.get("sample.w34_detect_nsigma") == 3.0


def test_estimate_matches_the_mad_definition():
    chi2 = 10.0 ** np.array([0.0, 1.0, 2.0, 3.0])
    k = 2.0
    scale = 1.4826
    cut = estimate_survey_mad(chi2, k=k, mad_scale=scale)
    x = np.log10(chi2)
    center = float(np.median(x))
    sigma = scale * float(np.median(np.abs(x - center)))
    assert cut.n == 4
    assert cut.center == center
    assert cut.sigma_mad == sigma
    assert cut.threshold == 10.0 ** (center + k * sigma)


def test_frozen_thresholds_are_the_mad_formula():
    for row in FIXTURE["per_survey"].values():
        got = 10.0 ** (row["center"] + FIXTURE["k"] * row["sigma_mad"])
        np.testing.assert_allclose(got, row["threshold"], rtol=0, atol=0)


def test_mask_is_strict_and_fails_closed():
    chi2 = np.array([10.0, 50.0, np.nan, 49.0])
    survey = np.array(["sdss", "sdss", "sdss", "desi"])
    mask = chi2_mask(chi2, survey, thresholds={"sdss": 50.0, "desi": 50.0})
    np.testing.assert_array_equal(mask, [True, False, False, True])
    with pytest.raises(ContractError):
        chi2_mask(
            chi2,
            np.array(["sdss", "sdss", "other", "desi"]),
            thresholds={"sdss": 50.0, "desi": 50.0},
        )
    with pytest.raises(ContractError):
        estimate_survey_mad(np.array([np.nan, -1.0]), k=2.0, mad_scale=1.4826)

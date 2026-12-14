"""Cutflow counts follow the catalog mask, then the SED mask."""

import numpy as np
import pandas as pd

from hotdust_clock.sample.cutflow import count_by_survey, cutflow, w12_snr_rates


def _row(**overrides):
    row = {
        "source_id": "sdss:1-52000-1",
        "survey": "sdss",
        "z": 1.0,
        "log_lbol": 46.5,
        "log_mbh": 8.0,
        "psfmag_ok": True,
        "flags_computed": True,
        "w12_computed": True,
        "w12_available": True,
        "first_rq": True,
        "vlass_rq": True,
        "in_hatlas": True,
        "log_l3000_positive": True,
        "snr_conti": np.nan,
        "is_sdss_duplicate": False,
        "w1_snr": 10.0,
        "w2_snr": 10.0,
        "success": True,
        "av_physical": 0.1,
        "chi2": 10.0,
        "log_cf": 0.0,
        "specm_coverage_computed": True,
        "specm_available": True,
    }
    row.update(overrides)
    return row


def test_counts_split_by_survey_and_ignore_other_labels():
    survey = np.array(["sdss", "desi", "sdss", "other"])
    mask = np.array([True, True, False, True])
    assert count_by_survey(survey, mask) == {"n": 3, "sdss": 1, "desi": 1}


def test_w12_rates_fail_closed_on_nan():
    rates = w12_snr_rates(
        np.array(["sdss", "sdss", "desi"]),
        np.array([3.0, np.nan, 4.0]),
        np.array([3.0, 3.0, 4.0]),
        np.array([True, True, True]),
        snr_min=3.0,
    )
    assert rates["sdss"]["n"] == 2
    assert rates["sdss"]["n_both_ge"] == 1
    assert rates["combined"]["n_both_ge"] == 2
    assert rates["combined"]["frac_both_ge"] == 2 / 3


def test_cutflow_drops_only_the_covering_factor_floor():
    kept = _row()
    low_cf = _row(source_id="sdss:2-52000-2", log_cf=-1.2)
    quiet = _row(source_id="desi:3", survey="desi", snr_conti=3.0, w1_snr=1.0)
    out = cutflow(
        pd.DataFrame([kept, low_cf, quiet]),
        z_oii=(0.8, 1.3),
        z_fir=(0.36, 2.0),
        lbol_min=46.0,
        log_mbh_min=0.0,
        desi_snr_conti_min=2.0,
        w12_snr_min=3.0,
        apply_desi_duplicate_cut=True,
        av_max=0.3,
        log_cf_min=-1.2,
        chi2_thresholds={"sdss": 50.0, "desi": 80.0},
    )
    assert out["oii_preselection"] == {"n": 2, "sdss": 2, "desi": 0}
    assert out["oii_final_ungated"] == {"n": 2, "sdss": 2, "desi": 0}
    assert out["oii_final"] == {"n": 1, "sdss": 1, "desi": 0}
    assert out["dropped_cf_floor"]["oii"]["source_ids"] == ["sdss:2-52000-2"]
    assert out["fir_final"]["n"] == 1
    assert out["w12_snr"]["oii_lum_z_base"]["sdss"]["n"] == 2

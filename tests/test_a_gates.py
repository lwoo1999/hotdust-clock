"""Boundaries of the catalog mask, the SED mask and the covering-factor floor."""

import numpy as np
import pandas as pd
import pytest
from qsokit.errors import ContractError

from hotdust_clock.sample.gates import (
    cf_floor_mask,
    lum_z_base_mask,
    non_sed_mask,
    sed_quality_mask,
    select_mask,
    w12_snr_mask,
)
from hotdust_clock.sample.table import LOG_CF

_COMMON = dict(
    lbol_min=46.0,
    log_mbh_min=0.0,
    desi_snr_conti_min=2.0,
    w12_snr_min=3.0,
    apply_desi_duplicate_cut=True,
    av_max=0.3,
    log_cf_min=-1.2,
    chi2_thresholds={"sdss": 50.0, "desi": 80.0},
)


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


def _frame(*rows):
    return pd.DataFrame(list(rows))


def test_w12_snr_keeps_the_boundary_and_drops_nan():
    mask = w12_snr_mask([3.0, 2.9, np.nan], [3.0, 3.0, 3.0], snr_min=3.0)
    np.testing.assert_array_equal(mask, [True, False, False])


def test_open_redshift_and_strict_luminosity_and_mass():
    frame = _frame(
        _row(z=0.8),
        _row(source_id="sdss:2-52000-2", z=1.3),
        _row(source_id="sdss:3-52000-3", log_lbol=46.0),
        _row(source_id="sdss:4-52000-4", log_mbh=0.0),
        _row(source_id="sdss:5-52000-5"),
    )
    mask = lum_z_base_mask(
        frame, view="oii", z_lo=0.8, z_hi=1.3, lbol_min=46.0, log_mbh_min=0.0
    )
    np.testing.assert_array_equal(mask, [False, False, False, False, True])


def test_survey_branches_and_duplicate_cut():
    rows = [
        _row(),
        _row(
            source_id="desi:10",
            survey="desi",
            snr_conti=2.0,
            psfmag_ok=False,
        ),
        _row(
            source_id="desi:11",
            survey="desi",
            snr_conti=2.1,
            psfmag_ok=False,
            is_sdss_duplicate=True,
        ),
        _row(source_id="desi:12", survey="desi", snr_conti=3.0, psfmag_ok=False),
        _row(source_id="ext:abc", survey="ext"),
    ]
    frame = _frame(*rows)
    oii = non_sed_mask(
        frame,
        view="oii",
        z_lo=0.8,
        z_hi=1.3,
        lbol_min=46.0,
        log_mbh_min=0.0,
        desi_snr_conti_min=2.0,
        w12_snr_min=3.0,
        apply_desi_duplicate_cut=True,
    )
    np.testing.assert_array_equal(oii, [True, False, False, True, False])
    kept = non_sed_mask(
        frame,
        view="oii",
        z_lo=0.8,
        z_hi=1.3,
        lbol_min=46.0,
        log_mbh_min=0.0,
        desi_snr_conti_min=2.0,
        w12_snr_min=None,
        apply_desi_duplicate_cut=False,
    )
    assert kept[2]
    fir = non_sed_mask(
        frame.assign(in_hatlas=[True, True, True, False, True]),
        view="fir",
        z_lo=0.36,
        z_hi=2.0,
        lbol_min=46.0,
        log_mbh_min=0.0,
        desi_snr_conti_min=2.0,
        w12_snr_min=3.0,
        apply_desi_duplicate_cut=True,
    )
    assert not fir[3]


def test_sed_and_cf_boundaries_are_strict():
    frame = _frame(
        _row(av_physical=0.3),
        _row(source_id="sdss:2-52000-2", chi2=50.0),
        _row(source_id="sdss:3-52000-3", log_cf=-1.2),
        _row(source_id="sdss:4-52000-4", success=False),
        _row(source_id="desi:5", survey="desi", snr_conti=3.0, psfmag_ok=False),
    )
    sed = sed_quality_mask(
        frame, av_max=0.3, chi2_thresholds={"sdss": 50.0, "desi": 80.0}
    )
    np.testing.assert_array_equal(sed, [False, False, True, False, True])
    floor = cf_floor_mask(frame[LOG_CF], log_cf_min=-1.2)
    np.testing.assert_array_equal(floor, [True, True, False, True, True])


def test_final_oii_requires_coverage_and_sed():
    frame = _frame(_row())
    with pytest.raises(ContractError):
        select_mask(
            frame,
            view="oii",
            z_lo=0.8,
            z_hi=1.3,
            apply_sed=False,
            final=True,
            apply_cf_floor=False,
            **_COMMON,
        )
    bare = frame.drop(columns=["specm_coverage_computed", "specm_available"])
    with pytest.raises(ContractError):
        select_mask(
            bare,
            view="oii",
            z_lo=0.8,
            z_hi=1.3,
            apply_sed=True,
            final=True,
            apply_cf_floor=True,
            **_COMMON,
        )
    kept = select_mask(
        frame,
        view="oii",
        z_lo=0.8,
        z_hi=1.3,
        apply_sed=True,
        final=True,
        apply_cf_floor=True,
        **_COMMON,
    )
    assert kept[0]
    dropped = frame.copy()
    dropped["specm_available"] = False
    out = select_mask(
        dropped,
        view="oii",
        z_lo=0.8,
        z_hi=1.3,
        apply_sed=True,
        final=True,
        apply_cf_floor=True,
        **_COMMON,
    )
    assert not out[0]
    fir = select_mask(
        bare,
        view="fir",
        z_lo=0.36,
        z_hi=2.0,
        apply_sed=True,
        final=True,
        apply_cf_floor=True,
        **_COMMON,
    )
    assert fir[0]


def test_uncomputed_flags_fail_closed():
    frame = _frame(_row(flags_computed=False))
    with pytest.raises(ContractError):
        non_sed_mask(
            frame,
            view="oii",
            z_lo=0.8,
            z_hi=1.3,
            lbol_min=46.0,
            log_mbh_min=0.0,
            desi_snr_conti_min=2.0,
            w12_snr_min=3.0,
            apply_desi_duplicate_cut=True,
        )

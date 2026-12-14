import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from astropy.cosmology import Planck18
from astropy.wcs import WCS
from qsokit.fir.estimators import bolometric_flux_from_inverse_lbol, estimate_B
from qsokit.fir.mbb import ALL_BANDS_9, predicted_flux_9band

from hotdust_clock.attenuation import Sequence
from hotdust_clock.config import load_paper_config
from hotdust_clock.fir.bands import (
    BAND_INDEX,
    HATLAS_BANDS,
    BandSample,
    band_sample,
    bin_flux_err,
    bin_member_sample,
)
from hotdust_clock.fir.mbb import fit_campaign, model_curves
from hotdust_clock.fir.sequence import bin_coordinates, log_sfr_ratio, sequence_from_fit
from hotdust_clock.fir.stacking import stack_bin
from hotdust_clock.fir.wise import (
    WiseBand,
    catalog_point,
    read_stamp_audit,
    wise_bands_from_products,
)
from hotdust_clock.fir.zshift import (
    offset_draws,
    offset_interval,
    shift_sequence,
    whole_sample_offset,
)
from hotdust_clock.sample.table import FIR_BIN_MAIN8, LOG_CF, SOURCE_ID

FIXTURES = Path(__file__).parent / "fixtures"
FIR = json.loads((FIXTURES / "c_fir_sequences.json").read_text())
CFG = load_paper_config()


def _lir_rows():
    return FIR["lir"], FIR["lir_err_lo"], FIR["lir_err_hi"]


def _mbb_row(lir, index=0, lo=0.0, hi=0.0):
    from hotdust_clock.fir.mbb import MbbRow

    return MbbRow(
        bin=index,
        n=1,
        td=25.0,
        log_md=8.0,
        log10_a_agn=45.0,
        lir=lir,
        lfir=lir,
        lir_err_lo=lo,
        lir_err_hi=hi,
        chi2=0.0,
        dof=1,
        n_ok=9,
    )


def test_sequence_matches_production():
    rows = [
        _mbb_row(lir, i, lo, hi)
        for i, (lir, lo, hi) in enumerate(zip(*_lir_rows(), strict=True))
    ]
    seq = sequence_from_fit(rows, FIR["log_cf"])
    shifted = shift_sequence(seq, FIR["delta_log_sfr"])
    np.testing.assert_allclose(shifted.sfr, FIR["fir_sfr"], rtol=1e-13)
    np.testing.assert_allclose(seq.log_cf, FIR["log_cf"], rtol=0, atol=0)
    assert round(shifted.sfr[0], 1) == 25.7
    assert round(shifted.sfr[-1], 1) == 153.0
    assert round(10 ** log_sfr_ratio(shifted)) == 6


def test_shift_sequence_scales_everything():
    seq = Sequence(
        log_cf=np.array([0.0, 1.0]),
        sfr=np.array([10.0, 20.0]),
        lo=np.array([1.0, 2.0]),
        hi=np.array([2.0, 4.0]),
    )
    moved = shift_sequence(seq, -0.1)
    assert np.allclose(moved.sfr, seq.sfr * 10**-0.1)
    assert np.allclose(moved.lo, seq.lo * 10**-0.1)
    assert np.allclose(moved.hi, seq.hi * 10**-0.1)
    np.testing.assert_array_equal(moved.log_cf, seq.log_cf)


def test_whole_sample_offset_matches_record():
    delta = whole_sample_offset(
        _mbb_row(FIR["aggregate_lir"]["full"]),
        _mbb_row(FIR["aggregate_lir"]["low_z"]),
    )
    assert np.isclose(delta, FIR["delta_log_sfr"], rtol=0, atol=1e-13)
    assert round(abs(delta), 3) == 0.008


def test_offset_draws_are_reproducible():
    full = np.linspace(1.0, 2.0, 50)
    low = np.linspace(0.9, 1.9, 40)
    a = offset_draws(full, low, n_draws=200, seed=3)
    b = offset_draws(full, low, n_draws=200, seed=3)
    np.testing.assert_array_equal(a, b)
    assert a.size == 40
    p16, p50, p84 = offset_interval(a)
    assert p16 < p50 < p84


def test_band_sample_drops_unusable_rows():
    sample = band_sample(
        ["a", "b", "c"], np.array([1e-47, np.nan, -1.0]), {"a": 1.0, "b": 1.1, "c": 1.2}
    )
    assert sample.z.tolist() == [1.0]
    assert sample.weight.tolist() == [1e-47]


def test_bin_member_sample_uses_inverse_lbol():
    sample = bin_member_sample(
        ["a", "b"], {"a": 1.0, "b": 2.0}, log_lbol=np.array([46.0, 47.0])
    )
    assert np.allclose(sample.weight, [1e-46, 1e-47])
    assert sample.z.tolist() == [1.0, 2.0]


def test_band_flux_err_positions():
    rows = [
        {"bin": "0", "band": "100um", "flux_mJy": "2.0", "err_bootstrap_mJy": "0.2"},
        {"bin": "0", "band": "500um", "flux_mJy": "9.0", "err_bootstrap_mJy": "1.0"},
        {"bin": "1", "band": "100um", "flux_mJy": "5.0", "err_bootstrap_mJy": "0.5"},
    ]
    flux, err = bin_flux_err(rows, 0)
    assert flux[BAND_INDEX["100um"]] == 2.0
    assert flux[BAND_INDEX["500um"]] == 9.0
    assert err[BAND_INDEX["500um"]] == 1.0
    assert np.isnan(flux[BAND_INDEX["160um"]])
    assert np.isnan(flux[BAND_INDEX["W1"]])


def test_bin_coordinates_is_the_member_median():
    frame = pd.DataFrame(
        {
            SOURCE_ID: ["a", "b", "c", "d"],
            LOG_CF: np.array([-0.5, -0.1, 0.3, 0.9]),
            FIR_BIN_MAIN8: np.array([0, 0, 1, -1]),
        }
    )
    coords = bin_coordinates(frame, bin_column=FIR_BIN_MAIN8, n_bins=2)
    assert np.allclose(coords, [-0.3, 0.3])
    assert np.isnan(coords).sum() == 0


def test_catalog_point_is_the_bolometric_median_value():
    flux = np.array([1.0, 2.0, 4.0, 8.0])
    weight = np.array([1e-46, 2e-46, 4e-46, 8e-46])
    z = np.array([1.0, 1.1, 1.2, 1.3])
    value, err = catalog_point(flux, weight, z, n_bootstrap=20, seed=2, cosmo=Planck18)
    w_bol = bolometric_flux_from_inverse_lbol(weight, z, cosmo=Planck18)
    assert value == float(estimate_B(flux, w_bol))
    assert np.isfinite(err)


def _synthetic_inputs(td=30.0, log_md=8.0, log_a=45.0, n_members=25, z=1.0):
    cosmo = CFG.cosmology("cosmology.mbb")
    z_arr = np.full(n_members, z)
    weights = np.full(n_members, 1e-47)
    z_lists = [z_arr] * 9
    w_lists = [weights] * 9
    w_bol = [
        np.full(
            n_members,
            1.0 / (4 * np.pi * (cosmo.luminosity_distance(z).to("m").value) ** 2),
        )
        for _ in range(9)
    ]
    fluxes = predicted_flux_9band(
        td,
        log_md,
        log_a,
        z_lists,
        w_lists,
        estimator="B",
        w_bol_list=w_bol,
        beta_cold=CFG.get("fir.mbb.beta"),
        template_idx=CFG.get("fir.mbb.agn_template"),
        cosmo=cosmo,
    )
    wise = WiseBand(
        flux4=fluxes[:4],
        err4=np.abs(fluxes[:4]) * 0.05,
        z_lists=tuple(z_lists[:4]),
        w_lists=tuple(w_lists[:4]),
        w4_estimator="unwise_stack_B",
        w3_cal=1.0,
        w4_cal=1.0,
    )
    samples = tuple(BandSample(z=z_arr, weight=weights) for _ in HATLAS_BANDS)
    rows = [
        {
            "bin": "0",
            "band": band,
            "flux_mJy": repr(float(value)),
            "err_bootstrap_mJy": repr(float(abs(value) * 0.05)),
            "err_map_mJy": repr(float(abs(value) * 0.05)),
        }
        for band, value in zip(HATLAS_BANDS, fluxes[4:], strict=True)
    ]
    return wise, samples, rows


def test_fit_recovers_a_synthetic_sed():
    wise, samples, rows = _synthetic_inputs()
    fit = fit_campaign(
        rows,
        [wise],
        [samples],
        [25],
        beta=CFG.get("fir.mbb.beta"),
        template_idx=CFG.get("fir.mbb.agn_template"),
        n_mc=0,
        cosmo=CFG.cosmology("cosmology.mbb"),
        seed=CFG.get("fir.mbb.seed"),
        estimator="B",
    )
    row = fit.rows[0]
    assert abs(row.td - 30.0) < 0.05
    assert abs(row.log_md - 8.0) < 0.01
    assert row.chi2 < 1e-6
    assert row.n_ok == 9


def test_fit_masks_removed_bands():
    wise, samples, rows = _synthetic_inputs()
    fit = fit_campaign(
        rows,
        [wise],
        [samples],
        [25],
        beta=CFG.get("fir.mbb.beta"),
        template_idx=CFG.get("fir.mbb.agn_template"),
        n_mc=0,
        cosmo=CFG.cosmology("cosmology.mbb"),
        seed=CFG.get("fir.mbb.seed"),
        estimator="B",
        mask_bands=("W1", "W2"),
    )
    assert fit.rows[0].n_ok == 7


def test_model_curves_split_the_estimator_b_total():
    from hotdust_clock.fir.bands import BandSample
    from hotdust_clock.fir.mbb import MbbRow

    row = MbbRow(0, 3, 30.0, 8.0, 45.0, 1e12, 1e12, 0.0, 0.0, 0.0, 6, 9)
    lam = np.logspace(np.log10(3.0), np.log10(600.0), 30)
    members = BandSample(
        z=np.array([1.0, 1.2, 1.4]), weight=10.0 ** -np.array([46.2, 46.5, 46.9])
    )
    total, cold, nuclear = model_curves(
        row,
        lam,
        members,
        beta=CFG.get("fir.mbb.beta"),
        template_idx=CFG.get("fir.mbb.agn_template"),
        cosmo=CFG.cosmology("cosmology.mbb"),
    )
    assert total.shape == lam.shape
    np.testing.assert_allclose(cold + nuclear, total, rtol=1e-12)
    assert np.all(cold > 0) and np.all(nuclear > 0)


def test_wise_members_follow_the_stamp_audit():
    persource = [
        {
            "flux": np.full((4, 4), 1.0),
            "z": np.full(4, 1.0),
            "weight": np.full(4, 1e-47),
            "source_id": np.array(["a", "b", "c", "d"], dtype=object),
        }
    ]
    table = [
        {
            "bin": 0,
            "flux4": np.array([1.0, 1.0, 2.0, 3.0]),
            "err4": np.array([0.1, 0.1, 0.1, 0.1]),
            "w4_estimator": "unwise_stack_B",
            "w3_cal": 1.0,
            "w4_cal": 1.0,
        }
    ]
    audit = {
        "w3": (
            np.array(["a", "b", "c", "d"], dtype=object),
            np.array(["used", "used", "missing", "missing"], dtype=object),
        ),
        "w4": (
            np.array(["a", "b", "c", "d"], dtype=object),
            np.array(["used", "used", "used", "missing"], dtype=object),
        ),
    }
    band = wise_bands_from_products(table, persource, [audit])[0]
    assert band.z_lists[2].size == 2
    assert band.z_lists[3].size == 3
    assert band.members_verified


def test_stack_bin_measures_a_synthetic_source():
    size = 161
    yy, xx = np.mgrid[0:size, 0:size]
    grid = 1e-3
    grid += np.exp(-((xx - 80) ** 2 + (yy - 80) ** 2) / (2 * 1.5**2))
    grid += 0.5 * np.exp(-((xx - 70) ** 2 + (yy - 70) ** 2) / (2 * 1.5**2))
    wcs = WCS(naxis=2)
    wcs.wcs.crpix = [80, 80]
    wcs.wcs.cdelt = [-3.0 / 3600.0, 3.0 / 3600.0]
    wcs.wcs.crval = [150.0, 2.0]
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    world = wcs.all_pix2world([[80.0, 80.0], [70.0, 70.0]], 0)
    row, used, stacked = stack_bin(
        "100um",
        world[:, 0],
        world[:, 1],
        np.ones(2),
        np.ones(2),
        grid,
        wcs,
        bin_index=0,
        stamp_arcmin=CFG.get("fir.stamp_arcmin"),
        blank_max_frac=CFG.get("fir.stamp_blank_max_frac"),
        estimator="B",
        n_bootstrap=20,
    )
    assert used.size == 2
    assert row.n_used == 2
    assert row.flux_mJy > 0
    assert stacked.shape == (101, 101)  # 5 arcmin at the 100 um pixel scale


def test_stack_bin_needs_the_spire_psf():
    wcs = WCS(naxis=2)
    with pytest.raises(ValueError, match="SPIRE PSF"):
        stack_bin(
            "250um",
            [150.0],
            [2.0],
            [1.0],
            [1.0],
            np.ones((41, 41)),
            wcs,
            bin_index=0,
            stamp_arcmin=5.0,
            blank_max_frac=0.5,
            estimator="B",
            n_bootstrap=2,
        )


def test_read_stamp_audit(tmp_path):
    frame = pd.DataFrame({"source_id": ["a", "b"], "status": ["used", "missing"]})
    path = tmp_path / "w3_members.parquet"
    frame.to_parquet(path)
    ids, status = read_stamp_audit(path)
    assert ids.tolist() == ["a", "b"]
    assert status.tolist() == ["used", "missing"]


def test_all_bands_are_in_the_index():
    assert set(HATLAS_BANDS) | {"W1", "W2", "W3", "W4"} == set(BAND_INDEX)
    assert len(ALL_BANDS_9) == 9

"""Synthetic-grid checks for the three-parameter torus fit."""

from types import SimpleNamespace

import numpy as np
import pytest
from astropy.cosmology import Planck15
from qsokit.sed.linear import BandMeasurement, SourcePhotometry
from qsokit.sed.linear_fit import SourceModelCache
from qsokit.sed.photon import nonir_kernel_map

from hotdust_clock.robustness import cat3d

INCLINATIONS = (0.0, 15.0, 30.0, 45.0, 60.0, 75.0, 90.0)
OFFSETS = (-3.0, -2.0, -1.0, -0.5, 0.0, 0.5, 1.0)


def make_fixture(tmp_path, *, censored):
    grid_dir = tmp_path / "grid"
    grid_dir.mkdir()
    wave = np.geomspace(0.01, 36000, 105)
    for j in range(2):
        incl = np.arange(7)[:, None]
        shapes = (
            (1 + 0.15 * incl)
            * (wave[None, :] ** (0.15 + 0.15 * j))
            * np.exp(-wave[None, :] / 30000)
        )
        filename = (
            f"CAT3D.N{j + 1}_fwd0.3_a-1.0_h0.1_aw-0.5_"
            "thetaw30_thetasig10_Ro500_tau50_DISTRIB1.sed"
        )
        np.savetxt(
            grid_dir / filename,
            np.column_stack([1 / wave, wave, shapes.T]),
            header="synthetic model",
        )
    cache = cat3d.create_grid_cache(
        grid_dir, tmp_path / "cache.npz", inclinations=INCLINATIONS
    )
    grid = cat3d.Grid(
        cache,
        inclinations=INCLINATIONS,
        type1_indices=(0, 1, 2, 3),
        coarse_offsets=OFFSETS,
        av_bound_atol=1e-6,
    )
    kernels = nonir_kernel_map()
    bands = ("sdss_u", "sdss_g", "sdss_r", "sdss_i", "wise_w1", "wise_w2", "wise_w3")
    cache_model = SourceModelCache(
        1.0, tuple(kernels[b] for b in bands), cosmo=Planck15
    )
    params = np.array([45.0, -0.1, 44.0])
    flux = cat3d._nobb_model_fnu_jy(
        cache_model, cat3d.Cat3dTemplate(grid, 0, 0), params
    )
    records = []
    for i, (band, val) in enumerate(zip(bands, flux, strict=True)):
        kind = "upper_limit" if censored and i == len(bands) - 1 else "gaussian"
        records.append(
            BandMeasurement(
                band=band,
                fnu_jy=val,
                sigma_stat_jy=abs(val) * 0.1,
                cal_version="test",
                source="test",
                kind=kind,
                limit_nsigma=3.0 if kind == "upper_limit" else None,
            )
        )
    phot = SourcePhotometry(source_id="sdss:1-2-3", z=1.0, bands=tuple(records))
    derived = cat3d._derived_nobb(params, cat3d.Cat3dTemplate(grid, 0, 0))
    baseline = SimpleNamespace(**derived, chi2=1.0, cens_deviance=0.0, dust_model=0)
    return grid, phot, kernels, baseline, cache


@pytest.mark.parametrize("censored", [False, True])
def test_fit_synthetic(tmp_path, censored):
    grid, phot, kernels, baseline, _ = make_fixture(tmp_path, censored=censored)
    result = cat3d.fit_one_nobb_fitsbase(
        grid,
        phot,
        kernels,
        baseline,
        cosmo=Planck15,
        refine_ns=(2, 4, 8),
        main_n=4,
        coarse_slack=0.5,
    )
    assert result["best"] is not None
    assert result["gate_source"]["all_refined"]
    assert result["gate_source"]["bb_exactly_zero"]
    assert result["gate_source"]["integral_closure"]
    assert result["coarse"]["n_file_times_type1_incl"] == 8
    assert np.isfinite(result["best"]["log_cf_cat3d_nobb"])

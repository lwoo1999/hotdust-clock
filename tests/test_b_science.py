import json
from pathlib import Path

import numpy as np
import pytest
from qsokit.errors import ContractError
from qsokit.sed.linear import BandMeasurement, SourcePhotometry

from hotdust_clock.attenuation import Sequence, av_with_linear_ends
from hotdust_clock.figures.fig2 import av_cf_fit
from hotdust_clock.oii.analysis import (
    bootstrap_composites,
    sfr_at_ratio,
    summarize_chains,
)
from hotdust_clock.oii.spectra import assemble_spectrum
from hotdust_clock.robustness.aperture import enclosed_fraction, missing_fraction
from hotdust_clock.robustness.host_starlight import (
    inject_photometry,
    mapped_reference,
    mass_center,
    mass_to_reference,
    source_normal,
)

FIXTURE = json.loads(
    (Path(__file__).parent / "fixtures/sequences_production.json").read_text()
)


def sequences():
    from qsokit.constants import LSUN_TO_ERGS, SFR_IR_CAL

    o, f = FIXTURE["oii"], FIXTURE["fir_main8"]
    oii = Sequence(*(np.array(o[k]) for k in ("log_cf", "sfr", "lo", "hi")))
    scale = SFR_IR_CAL * LSUN_TO_ERGS * 10 ** f["delta_log_sfr"]
    fir = Sequence(
        np.array(f["log_cf"]),
        *(scale * np.array(f[k]) for k in ("lir", "lir_err_lo", "lir_err_hi")),
    )
    return oii, fir


def test_fit_frozen():
    fit = av_cf_fit(*av_with_linear_ends(*sequences()))
    assert fit["slope"] == pytest.approx(1.78885647116405, abs=1e-12)
    assert fit["slope_se"] == pytest.approx(0.17868781132163944, abs=1e-12)
    assert fit["intercept"] == pytest.approx(2.0795136351834245, abs=1e-12)
    assert fit["intercept_se"] == pytest.approx(0.034606422511329, abs=1e-12)


def test_bootstrap_is_seeded_and_median():
    rng = np.random.default_rng(13)
    spectra = rng.normal(size=(12, 2, 16))
    full, boots, sigma, valid, _, _ = bootstrap_composites(
        spectra, n_bootstrap=50, bin_id=2, seed_offset=17
    )
    np.testing.assert_array_equal(full, np.median(spectra[:, 0], axis=0))
    np.testing.assert_array_equal(
        boots,
        bootstrap_composites(spectra, n_bootstrap=50, bin_id=2, seed_offset=17)[1],
    )
    assert boots.dtype == np.float32 and valid.all() and (sigma > 0).all()


def test_ratio_and_chain_reduction():
    from qsokit.spectra.lines import DEFAULT_P0

    chains = np.tile(DEFAULT_P0, (2, 3, 20, 1))
    result = summarize_chains(chains, [-0.2, 0.1], [1e45, 2e45], [10, 11], r_fid=0.5)
    np.testing.assert_allclose(result["sfr"], [result["sfr"][0], 2 * result["sfr"][0]])
    sfr, sigma = sfr_at_ratio(
        result["flux_oii"],
        result["flux_nevn"],
        result["oii0"],
        result["l3000"],
        ratio=0.5,
        r_fid=0.5,
    )
    np.testing.assert_allclose(sfr, result["sfr"], rtol=1e-15)
    assert (sigma > 0).all()


def test_assembly_missing_and_identity(tmp_path):
    assert (
        assemble_spectrum("sdss:1-2-3", "sdss", spectrum_dir=tmp_path, sdss_rows={})[0]
        is None
    )
    with pytest.raises(ContractError):
        assemble_spectrum("sdss:1-2-3", "desi", spectrum_dir=tmp_path, sdss_rows={})


def test_aperture_and_mass_models():
    d = np.array([1.5, 2.0, 3.0])
    fractions = enclosed_fraction(d, 0.6, n=1.0, seeing=0, order=64)
    missing, dex = missing_fraction(
        d, [1, 2, 3], re_arcsec=0.6, n=1.0, seeing=0, order=64
    )
    assert np.all(np.diff(fractions) > 0)
    assert missing == pytest.approx(1 - np.average(fractions, weights=[1, 2, 3]))
    assert dex == pytest.approx(-np.log10(1 - missing))
    center = mass_center(
        8.9,
        1.16,
        anchor_mass=11.18,
        anchor_mbh=8.9,
        gamma=0.74,
        slope=1.16,
        mass_offset=0,
    )
    assert center == pytest.approx(10.966641572541647)
    assert mass_to_reference(center, 1.16, gamma=0.74, slope=1.16, z_ref=1.16) == center
    assert source_normal("sdss:1-2-3", 0, seed=20261008) == source_normal(
        "sdss:1-2-3", 0, seed=20261008
    )
    result = mapped_reference(
        np.full((4, 3), center),
        [-0.5, 0, 0.5],
        [-0.4, 0.2],
        [30, 100],
        reference_mass=center,
    )
    np.testing.assert_array_equal(result["delta"], [0, 0])


def test_signed_upper_limit():
    band = BandMeasurement(
        band="wise_w4",
        fnu_jy=1,
        sigma_stat_jy=1,
        cal_version="v",
        source="test",
        kind="upper_limit",
        limit_nsigma=3,
    )
    phot = SourcePhotometry(source_id="sdss:1-2-3", z=1, bands=(band,))
    assert inject_photometry(phot, [0]) is phot
    changed = inject_photometry(phot, [-5])
    assert changed.bands[0].limit_nsigma == -2
    assert changed.bands[0].fnu_jy == -4


def test_free_sersic_fit_and_template():
    from hotdust_clock.robustness.aperture import fit_profile
    from hotdust_clock.robustness.host_starlight import template_per_mass

    diameter = np.array([1.5, 2.0, 3.0])
    reference_n, reference_re = 0.45, 0.6
    profile = enclosed_fraction(
        diameter, reference_re, n=reference_n, seeing=0, order=64
    )
    result = fit_profile(
        diameter,
        profile / profile[0],
        np.eye(2),
        scale=1,
        initial=[[0.4, 0.7]],
        bounds=([0.2, 0.1], [4.0, 30.0]),
        seeing=0,
        order=64,
    )
    assert result["n"] == pytest.approx(reference_n, abs=1e-6)
    assert result["re_kpc"] == pytest.approx(reference_re, abs=1e-6)

    class Kernel:
        def mean_fnu(self, wave, fnu):
            return np.mean(fnu)

    wave = np.array([3000.0, 5000.0, 8000.0])
    output = template_per_mass(
        wave / 1e4,
        wave,
        np.ones(3) / wave**2,
        g_kernel=Kernel(),
        r_kernel=Kernel(),
        bell_a=0,
        bell_b=0,
        solar_lnu_r=2,
        c_cm_s=3e10,
    )
    np.testing.assert_allclose(output, 2 * 3e10 / (wave * 1e-8))


def test_source_members_and_failed_bootstrap(monkeypatch):
    from qsokit.spectra.specm import SpecmBundle

    from hotdust_clock.oii import analysis

    rng = np.random.default_rng(5)
    ids = ["sdss:1-2-3", "sdss:1-2-4", "sdss:1-2-5", "sdss:1-2-6"]
    bundle = SpecmBundle(rng.normal(size=(4, 2, 10)), ids)
    selected = analysis.bootstrap_members(
        bundle, ids[:3], n_bootstrap=30, bin_id=1, seed_offset=17
    )
    np.testing.assert_array_equal(selected[0], np.median(bundle.data[:3, 0], axis=0))
    with pytest.raises(ValueError):
        analysis.bootstrap_members(
            bundle, ids[:2] * 2, n_bootstrap=30, bin_id=1, seed_offset=17
        )

    def fail(*args, **kwargs):
        raise ValueError("test failure")

    monkeypatch.setattr(analysis, "fit_composite", fail)
    chains = analysis.fit_bootstraps(
        selected[1][:2],
        selected[2],
        np.zeros(10),
        n_walkers=4,
        n_steps=20,
        discard=10,
        thin=5,
        map_function=map,
    )
    assert chains.shape == (2, 8, 10) and np.isnan(chains).all()


def test_refit_driver_is_source_keyed():
    from hotdust_clock.robustness.host_starlight import (
        perturbed_host_flux,
        refit_sources,
    )

    band = BandMeasurement(
        band="wise_w1", fnu_jy=1, sigma_stat_jy=1, cal_version="v", source="test"
    )
    source = SourcePhotometry(source_id="sdss:1-2-3", z=1, bands=(band,))
    delta = perturbed_host_flux(
        [2], source.source_id, None, seed=42, sigma_dex=0.25, multiplier=1
    )
    np.testing.assert_array_equal(delta, [0])
    results = list(
        refit_sources(
            [source],
            {source.source_id: delta},
            lambda phot: phot.bands[0].fnu_jy,
            map_function=map,
        )
    )
    assert results == [(source.source_id, 1)]
    with pytest.raises(ValueError):
        list(refit_sources([source], {}, lambda phot: phot, map_function=map))


def test_bin_records_match_shared_coordinate():
    import pandas as pd

    from hotdust_clock.oii.members import bin_records
    from hotdust_clock.sample.bins import bin_log_cf_median
    from hotdust_clock.sample.table import LOG_CF, LOG_L3000, OII_BIN, SOURCE_ID

    frame = pd.DataFrame(
        {
            SOURCE_ID: ["sdss:1-2-3", "sdss:1-2-4", "desi:5", "desi:6"],
            OII_BIN: [0, 0, 1, -1],
            LOG_CF: [-0.5, -0.1, 0.2, 0.4],
            LOG_L3000: [44.0, 46.0, 45.0, 45.0],
        }
    )
    records = bin_records(frame, n_bins=2)
    expected = bin_log_cf_median(
        frame[LOG_CF].to_numpy(), frame[OII_BIN].to_numpy(), n_bins=2
    )
    np.testing.assert_array_equal([r["median_log_cf"] for r in records], expected)
    assert records[0]["l3000"] == np.median([1e44, 1e46])
    assert records[1]["source_ids"] == ["desi:5"]


def test_host_mass_bins_reorder_by_source():
    import pandas as pd

    from hotdust_clock.robustness.host_starlight import mass_bin_medians
    from hotdust_clock.sample.table import LOG_CF_K_OII, SOURCE_ID, Z

    t = pd.DataFrame(
        {
            SOURCE_ID: ["sdss:1-2-3", "sdss:1-2-4", "desi:5", "desi:6"],
            Z: [1.0, 1.0, 1.0, 1.0],
            LOG_CF_K_OII: [3.0, 1.0, 4.0, 2.0],
            "host_mass": [11.0, 10.0, 12.0, 10.0],
        }
    )
    values = mass_bin_medians(
        [t, t.iloc[::-1]],
        mass_column="host_mass",
        n_bins=2,
        gamma=0.74,
        slope=1.16,
        z_ref=1.0,
        mass_offset=0.0,
    )
    np.testing.assert_array_equal(values[0], values[1])
    with pytest.raises(ValueError):
        mass_bin_medians(
            [t, t.iloc[:3]],
            mass_column="host_mass",
            n_bins=2,
            gamma=0.74,
            slope=1.16,
            z_ref=1.0,
            mass_offset=0.0,
        )

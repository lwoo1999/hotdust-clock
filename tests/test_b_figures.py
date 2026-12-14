import json
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from qsokit.constants import LSUN_TO_ERGS, SFR_IR_CAL
from qsokit.spectra.composite import WW
from qsokit.spectra.lines import DEFAULT_P0

from hotdust_clock.attenuation import Sequence
from hotdust_clock.figures import fig2, fig3, fig4, fig6, fig10

matplotlib.use("Agg")


def sequences():
    d = json.loads(
        (Path(__file__).parent / "fixtures/sequences_production.json").read_text()
    )
    o, f = d["oii"], d["fir_main8"]
    oii = Sequence(*(np.asarray(o[k]) for k in ("log_cf", "sfr", "lo", "hi")))
    fac = SFR_IR_CAL * LSUN_TO_ERGS * 10 ** f["delta_log_sfr"]
    fir = Sequence(
        np.asarray(f["log_cf"]),
        *(fac * np.asarray(f[k]) for k in ("lir", "lir_err_lo", "lir_err_hi")),
    )
    return oii, fir


def test_fig2_and_fig3_artist_inputs(tmp_path, monkeypatch):
    oii, fir = sequences()
    saved = []
    original = matplotlib.figure.Figure.savefig

    def capture(self, *args, **kwargs):
        saved.append(self)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(matplotlib.figure.Figure, "savefig", capture)
    monkeypatch.setattr(plt, "close", lambda *_: None)
    assert fig2.render_fig2(oii, fir, tmp_path / "fig2.pdf", usetex=False).is_file()
    ax = saved[-1].axes[0]
    np.testing.assert_array_equal(ax.lines[0].get_xdata(), oii.log_cf)
    np.testing.assert_array_equal(ax.lines[0].get_ydata(), oii.sfr)
    assert fig3.render_fig3(
        oii,
        fir,
        tmp_path / "figure.pdf",
        usetex=False,
        log_mstar=10.966641572541647,
        cf_stat="Median",
        ylim_lo=0.6,
    ).is_file()
    ax = saved[-1].axes[0]
    assert ax.get_xlim() == (250, 10)
    points = [line for line in ax.lines if line.get_marker() == "o"]
    np.testing.assert_allclose([p.get_xdata()[0] for p in points], fir.sfr)


def test_fig10_artist_inputs(tmp_path, monkeypatch):
    oii, fir = sequences()
    saved = []
    original = matplotlib.figure.Figure.savefig

    def capture(self, *args, **kwargs):
        saved.append(self)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(matplotlib.figure.Figure, "savefig", capture)
    monkeypatch.setattr(plt, "close", lambda *_: None)
    assert fig10.render_fig10(
        oii,
        fir,
        tmp_path / "figure.pdf",
        usetex=False,
        matched=fir,
        z_low=fir,
        z_high=fir,
        fir_all=fir,
        r_cf=oii.log_cf,
        r_lo=oii.sfr * 0.9,
        r_hi=oii.sfr * 1.1,
        z_split=1.6349,
    ).is_file()
    np.testing.assert_array_equal(saved[0].axes[0].lines[0].get_ydata(), oii.sfr)


def test_fig6_and_ed1_smoke(tmp_path):
    wave = WW
    flux = (
        1
        + 2 * np.exp(-(((wave - 0.3727) / 0.001) ** 2))
        + 1.2 * np.exp(-(((wave - 0.3426) / 0.001) ** 2))
    )
    rec = {
        "wave": wave,
        "flux": flux,
        "err": np.full_like(wave, 0.05),
        "draws": np.tile(DEFAULT_P0, (3, 1)),
    }
    assert fig6.render_fig6(
        {"cf": np.linspace(-0.5, 0.1, 10), "bins": [rec] * 10},
        tmp_path / "fig6.pdf",
        usetex=False,
    ).is_file()
    x = np.geomspace(0.12, 30, 900)
    components = {
        k: np.full_like(x, value * 1e45)
        for k, value in (
            ("total", 3),
            ("disk", 1),
            ("hot", 1),
            ("cool", 1),
            ("host", 0.3),
        )
    }
    phot = {
        "wave": [0.5, 1.5],
        "value": [1e45, 1e45],
        "error": [1e44, 1e44],
        "model": [1e45, 1e45],
        "detected": [True, False],
    }
    assert fig4.render_fig4(
        x, components, phot, tmp_path / "fig4.pdf", usetex=False, ylim_lo=0.04
    ).is_file()


def test_reference_sed_preparation():
    from astropy.cosmology import Planck15
    from qsokit.sed.photon import nonir_kernel_map

    fit = {
        "z": 1.0,
        "disk_amp": 45.0,
        "dust_temp": 1200.0,
        "dust_lbol": 45.0,
        "av_smc": 0.1,
        "cold_dust": 45.0,
        "dust_model": 0,
    }
    phot = [
        {
            "band": "wise_w1",
            "fnu_jy": 1e-4,
            "sigma_stat_jy": 1e-5,
            "cal_frac": 0.03,
            "kind": "gaussian",
        }
    ]
    wave = np.geomspace(0.12, 30, 30)
    curves, points = fig4.prepare_reference_sed(
        wave,
        fit,
        phot,
        lambda w: np.full_like(w, 1e34),
        log_host_mass=10.0,
        kernels=nonir_kernel_map(),
        cosmology=Planck15,
    )
    np.testing.assert_allclose(
        curves["total"], curves["disk"] + curves["hot"] + curves["cool"]
    )
    np.testing.assert_allclose(curves["host"], 1e44)
    assert points["detected"].tolist() == [True] and points["value"][0] > 0

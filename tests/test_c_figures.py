import json
from pathlib import Path

import numpy as np
import pytest

from hotdust_clock.attenuation import Sequence, av_with_linear_ends, garn_best_av
from hotdust_clock.config import load_paper_config
from hotdust_clock.figures.fig7 import render_fig7
from hotdust_clock.figures.fig8 import render_fig8
from hotdust_clock.figures.fig11 import Fig11Data, Track, render_fig11
from hotdust_clock.robustness.energy_balance import compute_eb
from hotdust_clock.robustness.null_mc import joint_regions

FIXTURES = Path(__file__).parent / "fixtures"


def _capture(renderer, *args, **kwargs):
    """Run a renderer and return the figure it saved (it closes it itself)."""
    from matplotlib.figure import Figure

    captured = {}
    original = Figure.savefig

    def savefig(self, *a, **k):
        captured["figure"] = self
        return original(self, *a, **k)

    Figure.savefig = savefig
    try:
        renderer(*args, **kwargs)
    finally:
        Figure.savefig = original
    return captured["figure"]


FIR = json.loads((FIXTURES / "c_fir_sequences.json").read_text())
ALT = json.loads((FIXTURES / "c_alternatives.json").read_text())
CFG = load_paper_config()


def _fir_sequence():
    n = len(FIR["fir_sfr"])
    return Sequence(
        log_cf=np.asarray(FIR["log_cf"]),
        sfr=np.asarray(FIR["fir_sfr"]),
        lo=np.full(n, 1.0),
        hi=np.full(n, 2.0),
    )


def _oii_sequence():
    cf = np.linspace(FIR["log_cf"][0] - 0.04, FIR["log_cf"][-1] + 0.02, 10)
    sfr = np.linspace(9.0, 8.6, 10)
    return Sequence(log_cf=cf, sfr=sfr, lo=np.full(10, 0.3), hi=np.full(10, 0.4))


def _track(x, y, *, errors=True):
    if not errors:
        return Track(x=np.asarray(x), y=np.asarray(y))
    return Track(
        x=np.asarray(x),
        y=np.asarray(y),
        xlo=np.full(len(x), 0.5),
        xhi=np.full(len(x), 0.7),
        ylo=np.full(len(x), 0.05),
        yhi=np.full(len(x), 0.08),
    )


def _fig11_data():
    fir = _fir_sequence()
    oii = _oii_sequence()
    _, av, lo, hi = av_with_linear_ends(oii, fir)
    canonical = Track(x=fir.sfr, y=av, xlo=fir.lo, xhi=fir.hi, ylo=lo, yhi=hi)
    c = CFG.get("attenuation.energy_balance.c_fiducial")
    eb = compute_eb(fir.sfr, 8.0 * np.ones_like(fir.sfr), c=c)
    low = compute_eb(
        fir.sfr,
        8.0 * np.ones_like(fir.sfr),
        c=CFG.get("attenuation.energy_balance.c_low"),
    )
    high = compute_eb(
        fir.sfr,
        8.0 * np.ones_like(fir.sfr),
        c=CFG.get("attenuation.energy_balance.c_high"),
    )
    r_low = compute_eb(fir.sfr, 7.5 * np.ones_like(fir.sfr), c=c)
    r_high = compute_eb(fir.sfr, 8.6 * np.ones_like(fir.sfr), c=c)
    rng = np.random.default_rng(4)
    log_sfr = np.log10(fir.sfr)[None, :] + rng.normal(0, 0.03, (80, fir.sfr.size))
    null_av = av[None, :] + rng.normal(0, 0.05, (80, fir.sfr.size))
    alternatives = []
    for name, colour in zip(("lbol", "mbh", "both"), ("a", "b", "c"), strict=True):
        del colour
        data = ALT[name]
        fir_alt = Sequence(
            log_cf=np.asarray(data["fir"]["log_cf"]),
            sfr=np.asarray(data["fir"]["sfr"]),
            lo=np.asarray(data["fir"]["lo"]),
            hi=np.asarray(data["fir"]["hi"]),
        )
        oii_alt = Sequence(
            log_cf=np.asarray(data["oii"]["log_cf"]),
            sfr=np.asarray(data["oii"]["sfr"]),
            lo=np.asarray(data["oii"]["lo"]),
            hi=np.asarray(data["oii"]["hi"]),
        )
        _, av_alt, lo_alt, hi_alt = av_with_linear_ends(oii_alt, fir_alt)
        alternatives.append(
            (
                name,
                Track(
                    x=fir_alt.sfr,
                    y=av_alt,
                    xlo=fir_alt.lo,
                    xhi=fir_alt.hi,
                    ylo=lo_alt,
                    yhi=hi_alt,
                ),
            )
        )
    return Fig11Data(
        canonical=canonical,
        energy=_track(eb["sfr"], eb["av"], errors=False),
        c_low=_track(low["sfr"], low["av"], errors=False),
        c_high=_track(high["sfr"], high["av"], errors=False),
        r_low=_track(r_low["sfr"], r_low["av"], errors=False),
        r_high=_track(r_high["sfr"], r_high["av"], errors=False),
        null_log_sfr=log_sfr,
        null_av=null_av,
        null_regions=joint_regions(null_av, log_sfr),
        alternatives=tuple(alternatives),
    )


def test_fig7_draws_the_input_images(tmp_path):
    stamps = {}
    for b in range(8):
        for band in ("100um", "160um"):
            stamps[(b, band)] = np.random.default_rng(b).normal(size=(39, 39)) * 1e-3
    path = render_fig7(stamps, FIR["log_cf"], tmp_path / "fig7.pdf", usetex=False)
    assert path.is_file()
    fig = _capture(render_fig7, stamps, FIR["log_cf"], tmp_path / "b.pdf", usetex=False)
    np.testing.assert_allclose(
        fig.axes[0].images[0].get_array(), stamps[(0, "100um")] * 1e3
    )


def test_fig8_plots_against_rest_wavelength(tmp_path):
    n = 8
    lam = np.logspace(np.log10(3.0), np.log10(600.0), 60)
    flux = np.linspace(0.1, 10.0, 9 * n).reshape(n, 9)
    err = flux * 0.2
    total = np.linspace(0.2, 20.0, 60 * n).reshape(n, 60)
    cold = total * 0.7
    nuclear = total * 0.3
    z_med = np.linspace(1.5, 1.7, n)
    args = (flux, err, total, cold, nuclear, lam, z_med, FIR["log_cf"])
    path = render_fig8(*args, tmp_path / "fig8.pdf", usetex=False)
    assert path.is_file()
    fig = _capture(render_fig8, *args, tmp_path / "b.pdf", usetex=False)
    axis = fig.axes[0]
    np.testing.assert_allclose(axis.lines[0].get_xdata(), lam / (1.0 + z_med[0]))
    np.testing.assert_allclose(axis.lines[0].get_ydata(), cold[0])
    np.testing.assert_allclose(axis.lines[2].get_ydata(), total[0])


def test_fig11_places_the_canonical_track_and_reverses_the_axis(tmp_path):
    data = _fig11_data()
    path = render_fig11(data, tmp_path / "fig11.pdf", log_mstar=10.97, usetex=False)
    assert path.is_file()
    fig = _capture(
        render_fig11, data, tmp_path / "b.pdf", log_mstar=10.97, usetex=False
    )
    assert len(fig.axes) == 2
    upper = fig.axes[0]
    np.testing.assert_allclose(
        upper.lines[1].get_xydata(),
        np.column_stack([data.canonical.x, data.canonical.y]),
    )
    lo, hi = upper.get_xlim()
    assert lo > hi
    assert len(upper.collections) >= len(data.null_regions)


def test_fig11_reference_band_uses_the_config_mass(tmp_path):
    data = _fig11_data()
    fig = _capture(
        render_fig11, data, tmp_path / "fig11.pdf", log_mstar=10.97, usetex=False
    )
    axis = fig.axes[0]
    reference_line = axis.lines[0]
    grid = reference_line.get_xdata()
    median, _ = garn_best_av(grid, log_mstar=10.97)
    np.testing.assert_allclose(reference_line.get_ydata(), median, rtol=1e-12)


def test_renderers_require_an_explicit_tex_choice(tmp_path):
    stamps = {(b, "100um"): np.zeros((21, 21)) for b in range(2)}
    with pytest.raises(TypeError):
        render_fig7(stamps, np.zeros(2), tmp_path / "x.pdf")

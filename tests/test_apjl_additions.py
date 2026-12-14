"""Results added in the revision for ApJ Letters: Figure 8 in the rest frame,
Figure 9 (alternative AGN dust SEDs, Appendix A.4) and the attenuation of the
AGN [O II]/[Ne V] ratio. Expected values are the production ones; the Figure 9
fixture agrees with the production figure data to 2e-14.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from hotdust_clock.config import load_paper_config  # noqa: E402
from hotdust_clock.figures import apj  # noqa: E402
from hotdust_clock.robustness import agn_templates, nlr_attenuation  # noqa: E402

FIXTURES = Path(__file__).parent / "fixtures"
CFG = load_paper_config()


def test_delta_k_of_the_three_curves():
    dk = {
        name: nlr_attenuation.delta_k(c) for name, c in nlr_attenuation.CURVES.items()
    }
    assert dk["ccm89"] == pytest.approx(0.0723863478, rel=1e-9)
    assert dk["calzetti00"] == pytest.approx(0.1019714869, rel=1e-6)
    assert dk["smc"] == pytest.approx(0.1434929475, rel=1e-9)
    assert nlr_attenuation.av_for_ratio(1.5, 0.5, dk["ccm89"]) == pytest.approx(
        16.4782887, rel=1e-7
    )


def test_ccm89_rejects_other_branches():
    with pytest.raises(ValueError):
        nlr_attenuation.ccm89(0.2)


def test_select_envelope_needs_every_bin():
    frame = pd_envelope([0, 2])
    with pytest.raises(ValueError):
        agn_templates.select_envelope(frame, bands=7, group="g", cut=9)


def pd_envelope(bins):
    import pandas as pd

    return pd.DataFrame(
        {
            "bin": bins,
            "bands": 7,
            "group": "g",
            "cut": 9,
            "accepted": 10,
            "nominal_min_sfr": 1.0,
            "nominal_max_sfr": 2.0,
        }
    )


def test_figure9_data_is_frozen(derived):
    from hotdust_clock.reproduce import fig9_data

    got = fig9_data(derived)
    want = json.loads((FIXTURES / "fig9_data.json").read_text())
    for key in ("log_cf", "av_lo", "av_hi", "envelope_lo", "envelope_hi"):
        np.testing.assert_allclose(getattr(got, key), want[key], rtol=1e-10)
    for key in ("sfr", "lo", "hi", "av"):
        for name, values in want[key].items():
            np.testing.assert_allclose(getattr(got, key)[name], values, rtol=1e-10)


EXPECTED = {
    "agn_templates.sfr_ratio_fiducial": 5.94802824857662,
    "agn_templates.sfr_ratio_mullaney2011_high": 6.963389139385692,
    "agn_templates.sfr_ratio_symeonidis2016": 11.591071986241502,
    "agn_templates.av_drop_lowest_cf_mullaney2011_high": 0.2483471830665388,
    "agn_templates.av_drop_lowest_cf_symeonidis2016": 0.7086869180306694,
    "nlr_attenuation.delta_k_min": 0.07238634782823827,
    "nlr_attenuation.delta_k_max": 0.1434929474785449,
    "nlr_attenuation.max_oii_sfr_change": 0.039180843141006894,
    "nlr_attenuation.av_for_high_ratio_min": 8.312625517553775,
    "nlr_attenuation.av_for_high_ratio_max": 16.478288690976584,
}


def test_new_numbers_are_frozen(derived):
    from hotdust_clock.reproduce import fig9_data

    got = {n.key: n.value for n in agn_templates.numbers(fig9_data(derived))}
    got.update({n.key: n.value for n in nlr_attenuation.numbers(derived, CFG)})
    assert set(got) == set(EXPECTED)
    for key, value in EXPECTED.items():
        assert got[key] == pytest.approx(value, rel=1e-10), key


def test_figure8_inputs_split_the_total(derived):
    from hotdust_clock.fir.derived import fig8_inputs

    a = fig8_inputs(derived, CFG)
    np.testing.assert_allclose(a["cold"] + a["nuclear"], a["total"], rtol=1e-12)
    assert np.all((a["z_median"] > 1.5) & (a["z_median"] < 1.7))


@pytest.mark.parametrize("name", sorted(apj.LAYOUTS))
def test_print_layouts_keep_the_plotted_values(name):
    fig, axes = plt.subplots(2, 1)
    x = np.linspace(1.0, 2.0, 20)
    for ax in axes:
        ax.plot(x, x**2, label="Accretion disk")
        ax.errorbar(x, x, yerr=0.1, label="Band-integrated model")
        ax.text(0.5, 0.5, r"\textbf{A}")
        ax.legend()
    before = apj.numeric_fingerprint(fig)
    apj.LAYOUTS[name](fig)
    assert apj.numeric_fingerprint(fig) == before
    plt.close(fig)

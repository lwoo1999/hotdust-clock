"""Frozen inputs of Figures 7, 8 and 11.

Values come from the production run.
The sequence and attenuation are recomputed from the fitted products, so they
carry the platform difference of the refit; the photometry is rebuilt from the
per-source and stack tables and is bit-identical.
"""

from __future__ import annotations

import importlib

import numpy as np
import pytest

from hotdust_clock.attenuation import garn_best_av
from hotdust_clock.config import load_paper_config

CFG = load_paper_config()

# relative tolerance of quantities the modified-blackbody fit feeds: the fit
# runs on the node, so a refit elsewhere agrees to ~1e-8, and the 16th-84th
# percentiles of the Monte Carlo draws are the most sensitive of them
FIT_RTOL = 1e-5
# absolute tolerance of a coordinate taken from the per-source covering factors
CF_ATOL = 1e-9

FIR_LOG_CF = np.array(
    [
        -0.572332622358207,
        -0.3854927805990904,
        -0.29272521503409266,
        -0.22855989029158508,
        -0.17147050439001532,
        -0.1204911104853501,
        -0.05330108383787646,
        0.06819027652878873,
    ]
)
FIR_SFR = np.array(
    [
        25.729724007768482,
        46.10180794710188,
        55.99751734745576,
        67.44559956399253,
        83.73667889382207,
        91.45407483824543,
        126.01252476741024,
        153.041125226287,
    ]
)
FIR_LO = np.array(
    [
        4.842967045533719,
        8.463098052061753,
        5.706190075225483,
        4.666117282655524,
        8.399863460949444,
        7.546340927772291,
        11.017384805970604,
        8.371221535396954,
    ]
)
FIR_HI = np.array(
    [
        9.261958428555173,
        10.089493979883274,
        7.639582720353116,
        4.9462680423957766,
        12.216639252079064,
        8.390155414750335,
        24.456712034256366,
        10.152255451232813,
    ]
)
EB_SFR = np.array(
    [
        30.969406129212285,
        49.521439572037096,
        59.06273204725061,
        70.40310781590826,
        86.70163704981246,
        94.43307483645346,
        128.688881797772,
        155.8198451392927,
    ]
)
EB_AV = np.array(
    [
        0.9645349214681198,
        1.4510174202346586,
        1.606065790620845,
        1.7208323320571215,
        1.832510911298022,
        1.876317035037864,
        2.1024962233494384,
        2.1859724938076948,
    ]
)
AV_EFF = np.array(
    [
        0.8253973957995868,
        1.397304851879034,
        1.5660608894227506,
        1.6886168407048905,
        1.8063911025657073,
        1.8522549552917524,
        2.086719982301574,
        2.17246520136758,
    ]
)
FLUX = np.array(
    [
        [
            0.07256448530896199,
            0.10756663045625173,
            0.29718562599370113,
            0.784315221010204,
            1.75447080380977,
            6.1651887538855465,
            2.4439414344318644,
            2.095018027677138,
            1.3945836333501604,
        ],
        [
            0.09427728812675577,
            0.15040614782675968,
            0.437611103431894,
            1.0118124749710522,
            4.724192094675764,
            2.381186754078069,
            4.719780782096061,
            3.61501891389423,
            2.2199907543831108,
        ],
        [
            0.1031456577651004,
            0.17364127089505896,
            0.5056123609083086,
            1.1979480808516965,
            5.2457129148371076,
            4.936810297513423,
            6.030958750205853,
            5.222735533645208,
            3.2310133933976037,
        ],
        [
            0.11349477186579972,
            0.1962737924467011,
            0.6016874099272124,
            1.4254584873068072,
            3.0614985126763745,
            11.332089803517187,
            7.358691197478074,
            6.666422011997478,
            4.438658863480089,
        ],
        [
            0.12518965613029842,
            0.22002072684467122,
            0.6780456312527154,
            1.5897450318897492,
            6.083195004127587,
            10.719853876814168,
            9.016469883429362,
            7.024937764168169,
            4.343103276809089,
        ],
        [
            0.1383905023241936,
            0.24932045853812343,
            0.737416821499573,
            1.7252877830861097,
            6.289029554648869,
            6.933941706487243,
            9.800138930498573,
            8.021981243914633,
            4.8943515900460834,
        ],
        [
            0.13455726242059443,
            0.24992547408815313,
            0.7645816684022184,
            1.7979981390784865,
            10.62391782639778,
            12.698440501287116,
            11.953988456957617,
            9.660369749003616,
            5.192583160587753,
        ],
        [
            0.1382992115311233,
            0.25557154247777014,
            0.7630010137295193,
            1.8127990389484159,
            8.469124680608935,
            14.562847119470819,
            14.364840842663263,
            11.941631696082206,
            6.574999503053658,
        ],
    ]
)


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


def test_fir_sequence_matches_the_production_sequence(derived):
    from hotdust_clock.fir.derived import fir_sequence

    sequence = fir_sequence(derived, "main8", shifted=True)
    np.testing.assert_allclose(sequence.log_cf, FIR_LOG_CF, rtol=0, atol=CF_ATOL)
    np.testing.assert_allclose(sequence.sfr, FIR_SFR, rtol=1e-8)
    np.testing.assert_allclose(sequence.lo, FIR_LO, rtol=FIT_RTOL)
    np.testing.assert_allclose(sequence.hi, FIR_HI, rtol=FIT_RTOL)


def test_unshifted_sequence_is_the_luminosity_conversion(derived):
    from hotdust_clock.fir.derived import fir_sequence

    plain = fir_sequence(derived, "main8", shifted=False)
    delta = derived.json("fir/zshift.json")["delta_log_sfr"]
    np.testing.assert_allclose(plain.sfr * 10.0**delta, FIR_SFR, rtol=1e-8)


def test_zmatched_and_split_sequences(derived):
    from hotdust_clock.fir.derived import fir_sequence

    zmatch = fir_sequence(derived, "zmatch", shifted=False)
    assert zmatch.sfr.size == 4
    np.testing.assert_allclose(
        zmatch.sfr, [61.806, 41.424, 100.866, 137.109], rtol=1e-4
    )
    full = fir_sequence(derived, "z2cf4", shifted=False)
    low = fir_sequence(derived, "zsplit_low", shifted=False)
    high = fir_sequence(derived, "zsplit_high", shifted=False)
    assert full.sfr.size == 8
    np.testing.assert_array_equal(low.sfr, full.sfr[:4])
    np.testing.assert_array_equal(high.sfr, full.sfr[4:])


def test_effective_attenuation_matches_the_figure(derived):
    from hotdust_clock.attenuation import av_with_linear_ends
    from hotdust_clock.fir.derived import fir_sequence
    from hotdust_clock.oii.derived import oii_sequence

    oii = oii_sequence(derived, ratio="fiducial")
    fir = fir_sequence(derived, "main8", shifted=True)
    _, av, _, _ = av_with_linear_ends(oii, fir)
    np.testing.assert_allclose(av, AV_EFF, rtol=1e-8)


def test_energy_balance_matches_the_figure(derived):
    from hotdust_clock.fir.derived import energy_balance, fir_sequence

    fir = fir_sequence(derived, "main8", shifted=True)
    balance = energy_balance(derived, fir, CFG)["fiducial"]
    np.testing.assert_allclose(balance["sfr"], EB_SFR, rtol=1e-8)
    np.testing.assert_allclose(balance["av"], EB_AV, rtol=1e-8)


def test_fig7_inputs_hold_the_stack(derived):
    from hotdust_clock.fir.derived import fig7_inputs

    inputs = fig7_inputs(derived)
    assert len(inputs["stamps"]) == 40
    assert set(inputs["stamps"]) == {
        (b, band)
        for b in range(8)
        for band in ("100um", "160um", "250um", "350um", "500um")
    }
    np.testing.assert_allclose(inputs["log_cf"], FIR_LOG_CF, rtol=0, atol=CF_ATOL)
    for image in inputs["stamps"].values():
        assert image.ndim == 2 and image.shape[0] == image.shape[1]


def test_fig8_inputs_hold_the_photometry(derived):
    from hotdust_clock.fir.derived import fig8_inputs

    inputs = fig8_inputs(derived, CFG)
    np.testing.assert_allclose(inputs["flux"], FLUX, rtol=1e-12)
    assert inputs["err"].shape == FLUX.shape
    assert np.isfinite(inputs["err"]).all()
    assert inputs["lam_um"].size == CFG.get("fir.sed_grid.n")
    assert inputs["lam_um"][0] == pytest.approx(CFG.get("fir.sed_grid.lo_um"))
    assert inputs["lam_um"][-1] == pytest.approx(CFG.get("fir.sed_grid.hi_um"))
    for key in ("total", "cold", "nuclear"):
        assert inputs[key].shape == (8, inputs["lam_um"].size)
        assert np.isfinite(inputs[key]).all()
    assert (inputs["total"] >= inputs["cold"]).all()


def test_fig11_data_assembles_both_panels(derived):
    from hotdust_clock.fir.derived import fig11_data

    data = fig11_data(derived, CFG)
    np.testing.assert_allclose(data.canonical.x, FIR_SFR[::-1], rtol=1e-8)
    np.testing.assert_allclose(data.canonical.y, AV_EFF[::-1], rtol=1e-8)
    np.testing.assert_allclose(data.energy.x, EB_SFR[::-1], rtol=1e-8)
    np.testing.assert_allclose(data.energy.y, EB_AV[::-1], rtol=1e-8)
    assert data.null_log_sfr.shape == (CFG.get("robustness.null_mc.n_draws"), 8)
    assert data.null_av.shape == data.null_log_sfr.shape
    assert len(data.null_regions) == 8
    assert [label for label, _ in data.alternatives] == [
        r"$L_{\rm bol}\,/3$ only",
        r"$M_{\rm BH}\,\times3.0$ only",
        r"$L_{\rm bol}\,\times3.0$ + $M_{\rm BH}\,\times3.0$",
    ]
    for _, track in data.alternatives:
        assert track.x.size == 8
        # the highest covering factor is drawn first, and it carries the
        # highest star-formation rate of the sequence
        assert track.x[0] == np.max(track.x)


def test_fig11_null_cloud_is_centred_on_the_reference(derived):
    """The null keeps the measured luminosities and follows the reference.

    Its A_V sits on the Garn & Best relation at those SFRs - not on the
    measured A_V^eff, which is what the panel is meant to show. The median
    offsets the panel quotes are the difference between the two.
    """
    from hotdust_clock.fir.derived import fig11_data, reference_mass

    data = fig11_data(derived, CFG)
    assert np.isfinite(data.null_log_sfr).all()
    assert np.isfinite(data.null_av).all()
    reference, _ = garn_best_av(FIR_SFR, log_mstar=reference_mass(CFG))
    medians = np.median(data.null_av, axis=0)
    # The draws are the measured luminosities resampled; their median sits a
    # few per cent above the best fit because the draw distribution is skewed.
    np.testing.assert_allclose(
        np.median(data.null_log_sfr, axis=0), np.log10(FIR_SFR), atol=0.05
    )
    # Residual against the relation evaluated at each draw: the null is
    # constructed to close on it, and the few hundredths that remain come from
    # the asymmetry of the [O II] error distribution.
    at_draw, _ = garn_best_av(10.0**data.null_log_sfr, log_mstar=reference_mass(CFG))
    np.testing.assert_allclose(
        np.median(data.null_av - at_draw, axis=0), 0.0, atol=0.05
    )
    # The measured sequence is far below the relation at the lowest factor.
    assert (AV_EFF - reference)[0] < -1.0
    centres = np.column_stack([np.median(data.null_log_sfr, axis=0), medians])
    for region, expected in zip(data.null_regions, centres, strict=True):
        np.testing.assert_allclose(region["center"], expected, rtol=0, atol=1e-12)

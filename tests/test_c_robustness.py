import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from qsokit.fir.mbb import predicted_flux_9band

from hotdust_clock.attenuation import Sequence, garn_best_av
from hotdust_clock.config import load_paper_config
from hotdust_clock.fir.bands import HATLAS_BANDS, BandSample
from hotdust_clock.fir.mbb import fit_campaign
from hotdust_clock.fir.wise import WiseBand
from hotdust_clock.robustness import null_mc
from hotdust_clock.robustness.alternative_sequences import (
    alternative_labels,
    endpoint_changes,
    factor_text,
    read_alternatives,
)
from hotdust_clock.robustness.band_omission import (
    fractional_change,
    max_absolute_change,
    omit_band_fit,
)
from hotdust_clock.robustness.energy_balance import (
    R_OII,
    absorbed_fraction,
    compute_eb,
    solve_av,
)
from hotdust_clock.robustness.null_mc import (
    av_from_log_sfr,
    interpolation_matrix,
    joint_regions,
    null_oii_log_sequence,
    residual_frequencies,
    run_experiments,
    run_null,
)

FIXTURES = Path(__file__).parent / "fixtures"
FIR = json.loads((FIXTURES / "c_fir_sequences.json").read_text())
EB = json.loads((FIXTURES / "c_energy_balance.json").read_text())
ALT = json.loads((FIXTURES / "c_alternatives.json").read_text())
CFG = load_paper_config()


def _c_fiducial():
    return CFG.get("attenuation.energy_balance.c_fiducial")


def _ref_mass():
    rm = CFG.section("attenuation.reference_mass")
    from hotdust_clock.attenuation import reference_log_mstar

    return reference_log_mstar(
        rm.get("log_mstar_local"),
        gamma=rm.get("evolution.gamma"),
        z_ref=rm.get("evolution.z_ref"),
        slope=rm.get("evolution.slope"),
    )


def _fir_sequence():
    return Sequence(
        log_cf=np.asarray(FIR["log_cf"]),
        sfr=np.asarray(FIR["fir_sfr"]),
        lo=np.zeros(len(FIR["fir_sfr"])),
        hi=np.zeros(len(FIR["fir_sfr"])),
    )


def test_energy_balance_matches_production():
    result = compute_eb(EB["fir_sfr"], EB["oii_sfr_r05"], c=_c_fiducial())
    np.testing.assert_allclose(result["av"], EB["c2_av"], rtol=1e-12, atol=0)
    np.testing.assert_allclose(result["sfr"], EB["c2_sfr"], rtol=1e-12, atol=0)
    assert round(result["sfr"][0], 1) == 31.0
    assert round(result["av"][0], 2) == 0.96


def test_energy_balance_inverts_a_self_consistent_pair():
    intrinsic = np.array([10.0, 50.0])
    av_true = np.array([0.7, 1.9])
    c = _c_fiducial()
    fir = intrinsic * absorbed_fraction(av_true, c)
    oii = intrinsic * 10.0 ** (-0.4 * R_OII * av_true)
    result = compute_eb(fir, oii, c=c)
    np.testing.assert_allclose(result["av"], av_true, rtol=0, atol=1e-9)
    np.testing.assert_allclose(result["sfr"], intrinsic, rtol=1e-9)


def test_absorbed_fraction_limits_and_monotonicity():
    assert absorbed_fraction(0.0, 2.0) == 0.0
    assert absorbed_fraction(50.0, 2.0) == pytest.approx(1.0)
    values = absorbed_fraction(np.linspace(0.1, 3.0, 20), 2.0)
    assert np.all(np.diff(values) > 0)


def test_solve_av_rejects_a_non_positive_ratio():
    with pytest.raises(ValueError, match="positive"):
        solve_av(0.0, 2.0)


def test_solve_av_depends_on_c():
    low = solve_av(5.0, CFG.get("attenuation.energy_balance.c_low"))
    high = solve_av(5.0, CFG.get("attenuation.energy_balance.c_high"))
    assert low > high


def test_null_sequence_closes_on_the_reference():
    fir = _fir_sequence()
    cf_f = np.asarray(FIR["log_cf"])
    cf_o = np.linspace(cf_f[0] - 0.05, cf_f[-1] + 0.03, 10)
    fake, matrix = null_oii_log_sequence(fir.sfr, cf_f, cf_o, log_mstar=_ref_mass())
    assert matrix.shape == (cf_f.size, cf_o.size)
    reference, _ = garn_best_av(fir.sfr, log_mstar=_ref_mass())
    recovered = av_from_log_sfr(np.log10(fir.sfr), fake[None, :], cf_f, cf_o)[0]
    np.testing.assert_allclose(recovered, reference, rtol=0, atol=1e-9)


def test_null_run_is_reproducible_and_bounded():
    fir = _fir_sequence()
    cf_f = np.asarray(FIR["log_cf"])
    cf_o = np.linspace(cf_f[0] - 0.05, cf_f[-1] + 0.03, 10)
    oii = Sequence(
        log_cf=cf_o,
        sfr=np.full(10, 8.0),
        lo=np.full(10, 0.3),
        hi=np.full(10, 0.3),
    )
    nominal = np.asarray(FIR["lir"])
    rng = np.random.default_rng(1)
    mc = nominal[:, None] * rng.normal(1.0, 0.03, size=(nominal.size, 100))
    args = dict(n_draws=120, log_mstar=_ref_mass())
    a = run_null(oii, fir, mc, nominal, rng=np.random.default_rng(7), **args)
    b = run_null(oii, fir, mc, nominal, rng=np.random.default_rng(7), **args)
    np.testing.assert_array_equal(a.av, b.av)
    assert a.av.shape == (120, cf_f.size)
    assert a.log_sfr_fir.shape == a.av.shape
    assert set(a.frequencies) == {
        "lowest_bin_at_most_observed",
        "all_negative",
        "range_at_least_observed",
        "mean_at_most_observed",
        "all_negative_and_wide",
    }
    for value in a.frequencies.values():
        assert 0.0 <= value <= 1.0


def test_experiments_share_one_draw_stream():
    fir = _fir_sequence()
    cf_f = np.asarray(FIR["log_cf"])
    oii = Sequence(
        log_cf=np.linspace(cf_f[0] - 0.05, cf_f[-1] + 0.03, 10),
        sfr=np.full(10, 8.0),
        lo=np.full(10, 0.3),
        hi=np.full(10, 0.3),
    )
    nominal = np.asarray(FIR["lir"])
    rng = np.random.default_rng(3)
    mc = nominal[:, None] * rng.normal(1.0, 0.02, size=(nominal.size, 60))
    kwargs = dict(
        n_draws=40,
        seed=11,
        log_mstar=_ref_mass(),
        zshift_interval=(-0.05, 0.0, 0.06),
    )
    first = run_experiments(oii, fir, mc, nominal, **kwargs)
    second = run_experiments(oii, fir, mc, nominal, **kwargs)
    np.testing.assert_array_equal(
        first.null["independent"].av, second.null["independent"].av
    )
    np.testing.assert_array_equal(first.zshift_draws, second.zshift_draws)
    alone = run_null(
        oii,
        fir,
        mc,
        nominal,
        n_draws=40,
        rng=np.random.default_rng(11),
        log_mstar=_ref_mass(),
    )
    assert not np.array_equal(alone.av, first.null["independent"].av)


def test_joint_regions_are_centred_on_the_draws():
    rng = np.random.default_rng(2)
    av = rng.normal(1.0, 0.1, size=(500, 3))
    log_sfr = rng.normal(1.5, 0.1, size=(500, 3))
    regions = joint_regions(av, log_sfr)
    assert len(regions) == 3
    for b, region in enumerate(regions):
        np.testing.assert_allclose(
            region["center"], [np.median(log_sfr[:, b]), np.median(av[:, b])]
        )
        assert region["covariance"].shape == (2, 2)
        assert region["radius_squared"] > 0


def test_residual_frequencies_of_a_degenerate_pattern():
    observed = np.array([-1.0, -0.5, -0.2, 0.0])
    residual = np.tile(0.05 * observed, (50, 1))
    frequencies = residual_frequencies(residual, observed)
    assert frequencies["lowest_bin_at_most_observed"] == 0.0
    assert frequencies["all_negative"] == 0.0
    assert frequencies["range_at_least_observed"] == 0.0


def _write_tables(tmp_path):
    fir_rows = []
    oii_rows = []
    for name, data in ALT.items():
        for i, (cf, sfr, lo, hi, lbol, mbh) in enumerate(
            zip(
                data["fir"]["log_cf"],
                data["fir"]["sfr"],
                data["fir"]["lo"],
                data["fir"]["hi"],
                data["fir"]["mean_log_lbol"],
                data["fir"]["mean_log_mbh"],
                strict=True,
            )
        ):
            fir_rows.append(
                {
                    "sequence": f"{name}_graymatched",
                    "fir_bin": i,
                    "n": 100 + i,
                    "log_cf": cf,
                    "sfr_fir": sfr,
                    "sfr_fir_lo": lo,
                    "sfr_fir_hi": hi,
                    "L_mean": lbol,
                    "M_mean": mbh,
                }
            )
        for i, (cf, sfr, lo, hi) in enumerate(
            zip(
                data["oii"]["log_cf"],
                data["oii"]["sfr"],
                data["oii"]["lo"],
                data["oii"]["hi"],
                strict=True,
            )
        ):
            oii_rows.append(
                {
                    "scenario": name,
                    "bin": i,
                    "cf_med": cf,
                    "sfr_oii": sfr,
                    "sfr_oii_lo": lo,
                    "sfr_oii_hi": hi,
                }
            )
    fir_path = tmp_path / "fir_nodes.csv"
    oii_path = tmp_path / "oii_bins.csv"
    pd.DataFrame(fir_rows).to_csv(fir_path, index=False)
    pd.DataFrame(oii_rows).to_csv(oii_path, index=False)
    return fir_path, oii_path


def test_read_alternatives_roundtrip(tmp_path):
    fir_path, oii_path = _write_tables(tmp_path)
    alts = read_alternatives(fir_path, oii_path, scenarios=tuple(ALT))
    for name, data in ALT.items():
        np.testing.assert_allclose(alts[name].fir.sfr, data["fir"]["sfr"], rtol=1e-12)
        np.testing.assert_allclose(alts[name].oii.sfr, data["oii"]["sfr"], rtol=1e-12)
        assert alts[name].fir.log_cf.size == len(data["fir"]["log_cf"])


def test_endpoint_factors_are_about_three(tmp_path):
    fir_path, oii_path = _write_tables(tmp_path)
    alts = read_alternatives(fir_path, oii_path, scenarios=tuple(ALT))
    lbol = endpoint_changes(alts["lbol"])
    assert -0.5 < lbol["log_lbol_change"] < -0.44
    assert abs(lbol["log_mbh_change"]) < 0.01
    assert factor_text(lbol["log_lbol_change"]) == "/2.9"

    mbh = endpoint_changes(alts["mbh"])
    assert 0.44 < mbh["log_mbh_change"] < 0.5
    assert abs(mbh["log_lbol_change"]) < 0.01
    assert factor_text(mbh["log_mbh_change"]) == "x3.0"

    both = endpoint_changes(alts["both"])
    assert 0.44 < both["log_lbol_change"] < 0.5
    assert 0.44 < both["log_mbh_change"] < 0.5


def test_alternative_labels_follow_config_and_data(tmp_path):
    fir_path, oii_path = _write_tables(tmp_path)
    alts = read_alternatives(fir_path, oii_path, scenarios=tuple(ALT))
    labels = alternative_labels(
        alts, target_factor=CFG.get("robustness.alternative_sequences.factor")
    )
    assert labels["lbol"] == r"$L_{\rm bol}\,/3$ only"
    assert labels["mbh"] == r"$M_{\rm BH}\,\times3.0$ only"
    assert "3.0" in labels["both"]


def test_fir_resampling_draws_one_index_matrix():
    ratios = np.array([[0.9, 1.0, 1.1]] * 3, dtype=float)
    nominal = np.ones(3)
    ours = null_mc.resample_fir(
        ratios, nominal, n_draws=5, rng=np.random.default_rng(11)
    )
    expected = null_mc.resample_fir(
        ratios, nominal, n_draws=5, rng=np.random.default_rng(11)
    )
    np.testing.assert_array_equal(ours, expected)
    index = np.random.default_rng(11).integers(0, 3, size=(5, 3))
    manual = np.array([[ratios[b, index[m, b]] for b in range(3)] for m in range(5)])
    np.testing.assert_array_equal(ours, manual)


def _synthetic_fit_inputs():
    cosmo = CFG.cosmology("cosmology.mbb")
    n = 20
    z_arr = np.full(n, 1.1)
    weights = np.full(n, 1e-47)
    z_lists = [z_arr] * 9
    w_lists = [weights] * 9
    w_bol = [
        np.full(
            n, 1.0 / (4 * np.pi * cosmo.luminosity_distance(1.1).to("m").value ** 2)
        )
        for _ in range(9)
    ]
    fluxes = predicted_flux_9band(
        30.0,
        8.2,
        45.5,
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
        err4=np.abs(fluxes[:4]) * 0.1,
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
            "err_bootstrap_mJy": repr(float(abs(value) * 0.1)),
            "err_map_mJy": repr(float(abs(value) * 0.1)),
        }
        for band, value in zip(HATLAS_BANDS, fluxes[4:], strict=True)
    ]
    return wise, samples, rows


def test_band_omission_changes_the_luminosity_by_a_few_per_cent():
    wise, samples, rows = _synthetic_fit_inputs()
    kwargs = dict(
        beta=CFG.get("fir.mbb.beta"),
        template_idx=CFG.get("fir.mbb.agn_template"),
        n_mc=0,
        cosmo=CFG.cosmology("cosmology.mbb"),
        seed=CFG.get("fir.mbb.seed"),
        estimator="B",
    )
    full = fit_campaign(rows, [wise], [samples], [20], **kwargs)
    masked = omit_band_fit(rows, [wise], [samples], [20], ("W1", "W2"), **kwargs)
    change = fractional_change(masked.rows, full.rows)
    assert abs(change[0]) < 0.05
    assert max_absolute_change(masked.rows, full.rows) == pytest.approx(abs(change[0]))


def test_band_omission_rejects_unknown_band():
    wise, samples, rows = _synthetic_fit_inputs()
    with pytest.raises(ValueError, match="unknown bands"):
        omit_band_fit(
            rows,
            [wise],
            [samples],
            [20],
            ("W9",),
            beta=CFG.get("fir.mbb.beta"),
            template_idx=CFG.get("fir.mbb.agn_template"),
            n_mc=0,
            cosmo=CFG.cosmology("cosmology.mbb"),
            seed=CFG.get("fir.mbb.seed"),
            estimator="B",
        )


def test_matrix_rows_sum_to_one():
    cf_f = np.array([-0.5, -0.2, 0.1])
    cf_o = np.linspace(-0.55, 0.15, 6)
    matrix = interpolation_matrix(cf_f, cf_o)
    np.testing.assert_allclose(matrix.sum(axis=1), 1.0, rtol=1e-12)

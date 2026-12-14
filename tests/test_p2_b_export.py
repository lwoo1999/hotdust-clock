"""Block B export on small synthetic inputs (no derived products needed)."""

import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from qsokit.binning import bin_equal_n
from qsokit.cf import residual_cf_k
from qsokit.constants import SFR_OII_CAL
from qsokit.spectra.composite import WW, sigma_pix_from_bootstraps
from qsokit.spectra.lines import DEFAULT_P0, fluxes_from_params, process_mcmc_chain
from qsokit.table import SourceTable

from hotdust_clock.attenuation import Sequence
from hotdust_clock.config import PAPER_YAML, ConfigError, load_config
from hotdust_clock.derived import DerivedDir
from hotdust_clock.oii import derived as B
from hotdust_clock.robustness.aperture import (
    aperture_estimate,
    contrast_draws,
    fit_profile,
    missing_fraction,
)
from hotdust_clock.sample.table import (
    FIR_BIN_MAIN8,
    FIR_BIN_ZMATCH,
    FIR_BIN_ZSPLIT,
    IN_FIR_FINAL,
    LOG_CF,
    LOG_L3000,
    LOG_MBH,
    OII_BIN,
    SOURCE_ID,
    Z,
)

N_OII, N_FIR, PER_BIN = 3, 4, 8
FIXTURE = json.loads(
    (Path(__file__).parent / "fixtures/p2_b_production.json").read_text()
)


@pytest.fixture
def cfg(tmp_path):
    data = yaml.safe_load(PAPER_YAML.read_text(encoding="utf-8"))
    data["bins"]["oii"] = N_OII
    data["bins"]["fir"] = N_FIR
    data["robustness"]["host_starlight"]["n_draws"] = 2
    data["robustness"]["aperture"]["contrast_draws"]["n"] = 400
    path = tmp_path / "paper.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return load_config(path)


def _sources():
    rng = np.random.default_rng(5)
    n = N_OII * PER_BIN
    frame = pd.DataFrame(
        {
            SOURCE_ID: [f"sdss:{1000 + i}-55000-{i + 1}" for i in range(n)],
            Z: rng.uniform(0.8, 1.3, n),
            LOG_MBH: rng.normal(8.9, 0.3, n),
            LOG_CF: rng.normal(-0.3, 0.2, n),
            LOG_L3000: rng.normal(45.4, 0.2, n),
            "log_l5100": rng.normal(45.3, 0.2, n),
        }
    )
    frame[OII_BIN] = np.repeat(np.arange(N_OII), PER_BIN)
    fir = np.full(n, -1)
    fir[: N_FIR * 5] = np.repeat(np.arange(N_FIR), 5)
    frame[FIR_BIN_MAIN8] = fir
    frame[IN_FIR_FINAL] = fir >= 0
    frame[FIR_BIN_ZMATCH] = np.where(fir >= 0, fir % 2, -1)
    frame[FIR_BIN_ZSPLIT] = fir
    return frame


SOURCES = _sources()


def _chain(rng, n_boot, n_flat, scale):
    chain = np.tile(DEFAULT_P0, (n_boot, n_flat, 1))
    chain *= 1 + 0.05 * rng.standard_normal(chain.shape)
    chain[..., 0] *= scale
    return chain


def _run(tmp_path):
    rng = np.random.default_rng(11)
    run = tmp_path / "run"
    (run / "oii").mkdir(parents=True)
    SOURCES[[SOURCE_ID, OII_BIN]].to_parquet(run / "oii/bins.parquet", index=False)
    SOURCES[[SOURCE_ID]].to_parquet(run / "oii/specm_ids.parquet", index=False)
    np.save(run / "oii/specm.npy", rng.normal(1.0, 0.1, (len(SOURCES), 2, WW.size)))
    for i in range(N_OII):
        np.save(run / f"oii/mcmc_bin{i}.npy", _chain(rng, 6, 40 + 4 * i, 1 + 0.1 * i))
        boots = rng.normal(1.0, 0.01, (20, WW.size)).astype(np.float32)
        np.save(run / f"oii/median_composites_bin{i}.npy", boots)
    return run


def _inputs(tmp_path, run, steps, **extra):
    data = {"oii": {"run": str(run), "steps": list(steps), **extra}}
    path = tmp_path / "export.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return load_config(path).section("oii")


@pytest.fixture
def sources(monkeypatch):
    monkeypatch.setattr(B, "_sources", lambda d: SOURCES.copy())
    return SOURCES


def test_steps_must_be_known(tmp_path, cfg):
    with pytest.raises(ValueError, match="subset"):
        B.export(_inputs(tmp_path, tmp_path, ["chains"]), DerivedDir(tmp_path), cfg)


def test_missing_input_raises_before_writing(tmp_path, cfg, sources):
    run = _run(tmp_path)
    (run / "oii/mcmc_bin2.npy").unlink()
    out = DerivedDir(tmp_path / "derived")
    with pytest.raises(B.ExportInputError, match="mcmc_bin2"):
        B.export(_inputs(tmp_path, run, ["reference_sed", "sequence"]), out, cfg)
    assert not out.root.exists()
    files = {k: str(tmp_path / "absent") for k in ("parents", "stellar_template")}
    files.update(fit_table=str(tmp_path / "absent"), photometry_long="")
    with pytest.raises(B.ExportInputError, match="fit_table"):
        B.export(_inputs(tmp_path, run, ["reference_sed"], **files), out, cfg)
    with pytest.raises(ConfigError, match="host_refits"):
        B.export(_inputs(tmp_path, run, ["host_starlight"]), out, cfg)


def test_sequence_is_the_stacked_chain_reduction(tmp_path, cfg, sources):
    run = _run(tmp_path)
    out = DerivedDir(tmp_path / "derived")
    record = B.export(_inputs(tmp_path, run, ["sequence"]), out, cfg)
    assert record["inputs"]["sequence.chain_bin0"]["path"] == "oii/mcmc_bin0.npy"
    # The reference reduction stacks all bins, truncated to the shortest chain.
    chains = [np.load(run / f"oii/mcmc_bin{i}.npy") for i in range(N_OII)]
    stacked = np.stack([c[:, :40, :] for c in chains])
    fluxes = process_mcmc_chain(stacked, nlr_r_fid=0.5)
    l3000 = np.array(
        [
            np.median(10 ** SOURCES.loc[SOURCES[OII_BIN] == i, LOG_L3000])
            for i in range(3)
        ]
    )
    sfr = SFR_OII_CAL * fluxes_from_params(stacked, nlr_r_fid=0.5)[3]
    sfr = np.nanpercentile(
        np.nanmedian(sfr * l3000[:, None, None], axis=-1), [16, 50, 84], axis=-1
    ).T
    table = out.table(B.SEQUENCE)
    for name, ref in zip(B.QUANTITIES[:4], fluxes, strict=True):
        np.testing.assert_array_equal(B._percentiles(table, name), ref)
    np.testing.assert_array_equal(B._percentiles(table, "sfr"), sfr)
    np.testing.assert_array_equal(table["n"], [PER_BIN] * N_OII)
    meta = out.json(B.SEQUENCE_META)
    assert meta["n_samples_used"] == 40 and meta["chain_shapes"][2] == [6, 48, 10]
    seq = B.oii_sequence(out, ratio="fiducial")
    np.testing.assert_array_equal(seq.sfr, sfr[:, 1])
    np.testing.assert_array_equal(seq.lo, sfr[:, 1] - sfr[:, 0])
    np.testing.assert_array_equal(seq.hi, sfr[:, 2] - sfr[:, 1])
    cf = [np.median(SOURCES.loc[SOURCES[OII_BIN] == i, LOG_CF]) for i in range(3)]
    np.testing.assert_array_equal(seq.log_cf, cf)
    # The re-evaluation at the fiducial ratio recovers the posterior median.
    again = B.oii_ratio_sequence(out, ratio="fiducial")
    np.testing.assert_allclose(again.sfr, seq.sfr, rtol=1e-12)
    low, high = (B.oii_sequence(out, ratio=r) for r in ("low", "high"))
    np.testing.assert_array_equal(low.lo, low.hi)
    r_cf, r_lo, r_hi = B.ratio_band(out)
    np.testing.assert_array_equal(r_lo, np.minimum(low.sfr, high.sfr))
    np.testing.assert_array_equal(r_hi, np.maximum(low.sfr, high.sfr))
    with pytest.raises(ValueError, match="ratio"):
        B.oii_sequence(out, ratio="r=0")


def test_membership_must_match_the_line_fits(tmp_path, cfg, sources):
    run = _run(tmp_path)
    bins = SOURCES[[SOURCE_ID, OII_BIN]].copy()
    bins.loc[0, OII_BIN], bins.loc[PER_BIN, OII_BIN] = 1, 0
    bins.to_parquet(run / "oii/bins.parquet", index=False)
    with pytest.raises(ValueError, match="membership"):
        B.export(_inputs(tmp_path, run, ["sequence"]), DerivedDir(tmp_path / "d"), cfg)


def test_fig6_composites_and_draws(tmp_path, cfg, sources):
    run = _run(tmp_path)
    out = DerivedDir(tmp_path / "derived")
    B.export(_inputs(tmp_path, run, ["sequence", "line_fits"]), out, cfg)
    spectra = np.load(run / "oii/specm.npy")
    payload = B.fig6_payload(out)
    np.testing.assert_array_equal(payload["cf"], B.oii_log_cf(out))
    for i, rec in enumerate(payload["bins"]):
        rows = np.flatnonzero(SOURCES[OII_BIN].to_numpy() == i)
        np.testing.assert_array_equal(
            rec["flux"], np.nanmedian(spectra[rows, 0], axis=0)
        )
        boots = np.load(run / f"oii/median_composites_bin{i}.npy")
        np.testing.assert_array_equal(rec["err"], sigma_pix_from_bootstraps(boots)[0])
        np.testing.assert_array_equal(rec["wave"], WW)
        flat = np.load(run / f"oii/mcmc_bin{i}.npy").reshape(-1, 10)
        idx = np.random.default_rng(i + 7).choice(len(flat), 100, replace=False)
        np.testing.assert_array_equal(rec["draws"], flat[idx])
        assert len(np.unique(idx)) == 100


def _fig4_files(tmp_path):
    sid = "sdss:7584-56957-24"
    fit = {
        SOURCE_ID: sid,
        "z": 1.05,
        "disk_amp": 44.98,
        "dust_temp": 1392.0,
        "dust_lbol": 44.99,
        "av_smc": 0.126,
        "cold_dust": 45.6,
        "dust_model": 2,
        "chi2": 10.0,
    }
    pd.DataFrame([fit]).to_parquet(tmp_path / "fits.parquet", index=False)
    bands = ["sdss_g", "sdss_r", "wise_w1", "wise_w4"]
    phot = pd.DataFrame(
        {
            SOURCE_ID: sid,
            "band": bands,
            "fnu_jy": [6e-5, 7e-5, 3e-4, 1e-3],
            "sigma_stat_jy": [1e-6, 1e-6, 1e-5, 2e-3],
            "cal_frac": [0.009, 0.009, 0.024, 0.06],
            "kind": ["gaussian", "gaussian", "gaussian", "upper_limit"],
            "limit_nsigma": [np.nan, np.nan, np.nan, 3.0],
        }
    )
    other = phot.assign(**{SOURCE_ID: "sdss:1-2-3"})
    pd.concat([other, phot]).to_parquet(tmp_path / "long.parquet", index=False)
    parents = pd.DataFrame({SOURCE_ID: [sid, "sdss:1-2-3"], LOG_MBH: [8.45, 9.0]})
    parents.to_parquet(tmp_path / "parents.parquet", index=False)
    wave = np.geomspace(100.0, 1.6e6, 3000)
    with gzip.open(tmp_path / "ssp.spec.gz", "wt") as fh:
        fh.write("# synthetic SSP\n")
        for w in wave:
            fh.write(f"{w:.6e} {1e-3 * (w / 5000.0) ** -2.5:.6e}\n")
    return (
        {
            "fit_table": str(tmp_path / "fits.parquet"),
            "photometry_long": str(tmp_path / "long.parquet"),
            "parents": str(tmp_path / "parents.parquet"),
            "stellar_template": str(tmp_path / "ssp.spec.gz"),
        },
        fit,
        phot,
    )


def test_fig4_reference_sed(tmp_path, cfg):
    files, fit, phot = _fig4_files(tmp_path)
    out = DerivedDir(tmp_path / "derived")
    B.export(_inputs(tmp_path, tmp_path, ["reference_sed"], **files), out, cfg)
    got = B.fig4_inputs(out)
    wave, curves, points, log_mass = B.reference_sed_inputs(
        fit, phot.to_dict(orient="records"), 8.45, files["stellar_template"], cfg
    )
    np.testing.assert_array_equal(got["wave"], wave)
    assert len(wave) == 900 and wave[0] == pytest.approx(0.12)
    for k in B.CURVES:
        np.testing.assert_array_equal(got["components"][k], curves[k])
    for k in B.POINTS:
        np.testing.assert_array_equal(got["photometry"][k], points[k])
    np.testing.assert_array_equal(got["photometry"]["detected"], [1, 1, 1, 0])
    meta = out.json(B.REFERENCE_SED_META)
    assert meta["bands"] == list(phot["band"]) and meta["n_detected"] == 3
    # Host curve scales with the host mass on the injection scale.
    expected = 11.18 + (8.45 - 8.9 - 0.74 * np.log10(2.05)) / 1.16 + 0.15
    assert log_mass == pytest.approx(expected, rel=1e-15)


def _aperture_dir(tmp_path, cfg):
    rng = np.random.default_rng(3)
    groups = cfg.get("robustness.aperture.groups")
    root = tmp_path / "stacks"
    (root / "stacks/joint").mkdir(parents=True)
    for b in range(N_OII):
        for j, g in enumerate(groups):
            values = rng.normal(0.05 * (1 + 0.2 * j), 0.004, 50).astype(np.float32)
            if b == 1 and j == 2:
                values[0] = -1.0
            np.savez(root / B.APERTURE_DRAW_FILE.format(b=b, g=g), oii0=values)
    members = SOURCES[[SOURCE_ID, Z]].copy()
    members["fiber_group"] = [groups[i % 3] for i in range(len(members))]
    members["matched_joint_main"] = np.arange(len(members)) % 4 != 0
    members.to_parquet(root / B.APERTURE_MEMBERS, index=False)
    return root, members


def test_contrast_draws_share_the_reference_draw():
    oii0 = [[np.ones(5), np.full(5, 2.0), np.array([3.0, -1, 3, 3, 3])]]
    draws, invalid = contrast_draws(oii0, n_draws=200, seed=1)
    assert np.all(draws[:, 0] == 0.0) and invalid > 0
    np.testing.assert_allclose(draws[:, 1], np.log10(2.0))
    assert len(draws) + invalid == 200


def test_aperture_export_and_summary(tmp_path, cfg, sources):
    root, members = _aperture_dir(tmp_path, cfg)
    out = DerivedDir(tmp_path / "derived")
    B.export(
        _inputs(tmp_path, tmp_path, ["aperture"], aperture_stacks=str(root)), out, cfg
    )
    meta = out.json(B.APERTURE)
    assert meta["matched_redshift_median"] == float(
        members.loc[members.matched_joint_main, Z].median()
    )
    assert sum(meta["counts_full_sample"].values()) == len(SOURCES)
    oii0 = out.arrays(B.APERTURE_DRAWS)["oii0"]
    assert oii0.shape == (N_OII, 3, 50) and oii0.dtype == np.float32
    got = B.aperture_summary(out, cfg)
    ref = aperture_estimate(
        oii0,
        z=meta["matched_redshift_median"],
        counts=list(meta["counts_full_sample"].values()),
        diameter=np.array([1.5, 2.0, 3.0]),
        cosmology=cfg.cosmology("cosmology.sed"),
        n_draws=400,
        seed=20261002,
        initial=[(0.3, 3.0), (1.0, 3.0), (2.0, 5.0)],
        bounds=([0.2, 0.1], [4.0, 30.0]),
        seeing=0.0,
        order=256,
    )
    assert got["missing_fraction"] == ref["missing_fraction"]
    assert 0 < got["missing_fraction"] < 1 and got["n_invalid"] > 0
    members.iloc[:-1].to_parquet(root / B.APERTURE_MEMBERS, index=False)
    with pytest.raises(ValueError, match="sample"):
        B.export(
            _inputs(tmp_path, tmp_path, ["aperture"], aperture_stacks=str(root)),
            out,
            cfg,
        )


def test_aperture_fit_reproduces_the_production_record():
    a = FIXTURE["aperture"]
    fit = fit_profile(
        [1.5, 2.0, 3.0],
        np.asarray(a["ratio_p16_p50_p84"])[1],
        np.asarray(a["covariance"]),
        scale=a["kpc_per_arcsec"],
        initial=[(0.3, 3.0), (1.0, 3.0), (2.0, 5.0)],
        bounds=([0.2, 0.1], [4.0, 30.0]),
        seeing=0.0,
        order=256,
    )
    # Least-squares optimum; production (Linux, numpy 1.24) values. The
    # optimiser path may differ in the last bits on another platform.
    assert fit["n"] == pytest.approx(a["n"], rel=1e-9)
    assert fit["re_kpc"] == pytest.approx(a["re_kpc"], rel=1e-9)
    missing, dex = missing_fraction(
        [1.5, 2.0, 3.0],
        a["counts_full_sample"],
        re_arcsec=fit["re_kpc"] / a["kpc_per_arcsec"],
        n=fit["n"],
        seeing=0.0,
        order=256,
    )
    assert missing == pytest.approx(a["missing_fraction"], rel=1e-9)
    assert dex == pytest.approx(a["missing_dex"], rel=1e-9)
    assert round(100 * missing) == 11 and round(dex, 2) == 0.05


def _refits(rng):
    rows = []
    base = SOURCES.copy()
    for k, scatter in ((0, 0.0), (1, 0.05)):
        frame = pd.DataFrame(
            {
                SOURCE_ID: base[SOURCE_ID],
                "scenario_id": f"scatter_d{k}",
                "status": "ok",
                "log_cf": base[LOG_CF] + scatter * rng.standard_normal(len(base)),
                "log_l5100": base["log_l5100"],
                "log_mstar_injected": rng.normal(10.9, 0.2, len(base)),
            }
        )
        rows.append(frame)
    rows.append(rows[0].assign(scenario_id="coherent_m1"))
    out = pd.concat(rows, ignore_index=True)
    out.loc[(out.scenario_id == "scatter_d1").to_numpy().nonzero()[0][0], "status"] = (
        "driver_error"
    )
    return out


def _ranked_sources():
    frame = SOURCES.copy()
    for column, n_bins in ((OII_BIN, N_OII), (FIR_BIN_MAIN8, N_FIR)):
        rows = (frame[column] >= 0).to_numpy()
        k, _ = residual_cf_k(
            frame.loc[rows, LOG_CF].to_numpy(),
            frame.loc[rows, "log_l5100"].to_numpy(),
            frame.loc[rows, Z].to_numpy(),
            frame.loc[rows, LOG_MBH].to_numpy(),
        )
        sub = pd.DataFrame({SOURCE_ID: frame.loc[rows, SOURCE_ID], "k": k})
        frame.loc[rows, column] = bin_equal_n(
            SourceTable(sub), mask=np.ones(len(sub), bool), key="k", n_bins=n_bins
        )
    return frame


def test_host_starlight_retention_and_masses(tmp_path, cfg, monkeypatch):
    ranked = _ranked_sources()
    monkeypatch.setattr(B, "_sources", lambda d: ranked.copy())
    refits = _refits(np.random.default_rng(2))
    refits.to_parquet(tmp_path / "refits.parquet", index=False)
    out = DerivedDir(tmp_path / "derived")
    inputs = _inputs(
        tmp_path,
        tmp_path,
        ["host_starlight"],
        host_refits=str(tmp_path / "refits.parquet"),
    )
    B.export(inputs, out, cfg)
    data = out.json(B.HOST)
    oii0, oii1 = data["populations"]["oii"]["draws"]
    assert oii0["n_top_retained"] == oii0["n_original_top"] == PER_BIN
    assert oii1["n_finite"] == len(SOURCES) - 1 and oii0["n_finite"] == len(SOURCES)
    fir0 = data["populations"]["fir"]["draws"][0]
    assert fir0["n_top_retained"] == fir0["n_original_top"] == 5
    draw0 = refits.loc[refits.scenario_id == "scatter_d0"].reset_index(drop=True)
    mass = (
        draw0["log_mstar_injected"]
        + (0.74 / 1.16) * (np.log10(1 + ranked[Z]) - np.log10(2.16))
        - 0.15
    )
    medians = [float(np.median(mass[ranked[OII_BIN] == b])) for b in range(N_OII)]
    np.testing.assert_allclose(
        data["oii_mass_bins"][0]["median_log_mstar"], medians, rtol=1e-14
    )
    assert sum(data["oii_mass_bins"][1]["n_members"]) == len(SOURCES) - 1
    fir = Sequence(
        np.linspace(-0.6, 0.0, 4), np.array([25.0, 50, 90, 150]), np.ones(4), np.ones(4)
    )
    oii = Sequence(np.linspace(-0.7, 0.1, 3), np.ones(3), np.ones(3), np.ones(3))
    summary = B.host_starlight_summary(out, cfg, oii=oii, fir=fir)
    assert summary["retention"]["oii"] == pytest.approx(
        np.mean([1.0, oii1["n_top_retained"] / PER_BIN])
    )
    assert summary["delta"].shape == (4,)


def test_numbers_from_synthetic_products(tmp_path, cfg, monkeypatch):
    ranked = _ranked_sources()
    monkeypatch.setattr(B, "_sources", lambda d: ranked.copy())
    fir = Sequence(
        np.linspace(-0.6, 0.0, 4),
        np.array([25.0, 50, 90, 150]),
        np.array([2.0, 4, 6, 9]),
        np.array([2.0, 4, 6, 9]),
    )
    monkeypatch.setattr(B, "_fir_sequence", lambda d, c, shifted: fir)
    run = _run(tmp_path)
    ranked[[SOURCE_ID, OII_BIN]].to_parquet(run / "oii/bins.parquet", index=False)
    root, _ = _aperture_dir(tmp_path, cfg)
    _refits(np.random.default_rng(2)).to_parquet(tmp_path / "r.parquet", index=False)
    out = DerivedDir(tmp_path / "derived")
    inputs = _inputs(
        tmp_path,
        run,
        ["sequence", "aperture", "host_starlight"],
        aperture_stacks=str(root),
        host_refits=str(tmp_path / "r.parquet"),
    )
    B.export(inputs, out, cfg)
    out.write_json(B.REFERENCE_SED_META, {"chi2": 10.0, "n_detected": 8})
    got = {n.key: n for n in B.numbers(out, cfg)}
    assert all(k.startswith("oii.") for k in got)
    assert got["oii.reference_log_mstar"].value == pytest.approx(10.9666415725, 1e-10)
    assert got["oii.mass_evolution_delta_av"].value == pytest.approx(-0.184, abs=1e-3)
    assert got["oii.host_mass_scatter_dex"].value == pytest.approx(0.25, abs=1e-3)
    assert got["oii.host_delta_av_min"].value <= got["oii.host_delta_av_max"].value
    assert got["oii.av_cf_slope"].printed == "1.79"


def test_fig3_ylim_of_the_production_sequences():
    from hotdust_clock.figures.fig3 import fig3_ylim

    seq = json.loads(
        (Path(__file__).parent / "fixtures/sequences_production.json").read_text()
    )
    exp = seq["expected"]
    fir = Sequence(
        np.asarray(seq["fir_main8"]["log_cf"]),
        np.asarray(exp["fir_sfr"]),
        np.ones(8),
        np.ones(8),
    )
    o = seq["oii"]
    oii = Sequence(*(np.asarray(o[k]) for k in ("log_cf", "sfr", "lo", "hi")))
    # The deployed figure raised the lower limit (lowest error bar 0.668).
    assert fig3_ylim(oii, fir) == (0.6, None)
    high = Sequence(oii.log_cf, oii.sfr / 30.0, oii.lo / 30.0, oii.hi / 30.0)
    lo, hi = fig3_ylim(high, fir)
    assert hi is not None and hi > 2.9 and round(hi * 20) == hi * 20

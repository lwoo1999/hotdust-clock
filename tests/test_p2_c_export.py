"""Export of the FIR derived products from a synthetic run directory.

The run is a few bins of a smooth synthetic SED, so the fits converge quickly
and the products can be checked against the inputs they were built from.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from astropy.cosmology import Planck18
from qsokit.fir.mbb import BAND_NAMES_9, sed_flux_mjy_members

from hotdust_clock.attenuation import Sequence
from hotdust_clock.config import load_config
from hotdust_clock.derived import DerivedDir
from hotdust_clock.fir import derived
from hotdust_clock.robustness.alternative_sequences import (
    alternatives_from_table,
    read_alternatives,
)

# The synthetic SEDs are refitted by qsokit's least squares, which reports
# every step of its line search on this data; the fits are checked, not noisy.
pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning")

HATLAS = ("100um", "160um", "250um", "350um", "500um")
LAMBDAS = {"W1": 3.4, "W2": 4.6, "W3": 12.0, "W4": 22.0}
CAL = {"w3": 1.02, "w4": 0.87}


@pytest.fixture
def config(tmp_path):
    path = tmp_path / "paper.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "cosmology": {"sed": "Planck15", "mbb": "Planck18"},
                "bins": {"fir": 8, "fir_zmatch": 4, "fir_zsplit": 4},
                "fir": {
                    "estimator": "B",
                    "n_bootstrap": 20,
                    "mbb": {
                        "beta": 2.0,
                        "agn_template": 0,
                        "n_mc": 4,
                        "seed": 42,
                    },
                    "zshift": {"seed": 0},
                    "sed_grid": {"lo_um": 2.5, "hi_um": 800.0, "n": 32},
                },
                "attenuation": {
                    "reference_mass": {
                        "log_mstar_local": 11.18,
                        "evolution": {"gamma": 0.74, "z_ref": 1.16, "slope": 1.16},
                    },
                    "energy_balance": {
                        "c_fiducial": 2.0,
                        "c_low": 1.0,
                        "c_high": 2.55,
                    },
                },
                "robustness": {
                    "alternative_sequences": {
                        "scenarios": ["lbol", "mbh", "both"],
                        "factor": 3.0,
                    },
                    "null_mc": {"n_draws": 50, "seed": 20261001},
                },
            }
        ),
        encoding="utf-8",
    )
    return load_config(path)


def _sed() -> np.ndarray:
    """Nine-band flux density of one fiducial bin, in mJy."""
    lam = np.array(
        [LAMBDAS[name] for name in BAND_NAMES_9[:4]]
        + [float(name[:-2]) for name in HATLAS]
    )
    total, _, _ = sed_flux_mjy_members(
        lam,
        30.0,
        8.0,
        -99.0,
        np.array([1.0]),
        beta_cold=2.0,
        template_idx=0,
        cosmo=Planck18,
    )
    return np.asarray(total, dtype=float).ravel()


def _members(bin_id: int, n: int) -> dict:
    z = 0.9 + 0.02 * np.arange(n)
    log_lbol = 46.0 + 0.05 * np.arange(n)
    return {
        "z": z,
        "log_lbol": log_lbol,
        "weight": 10.0**-log_lbol,
        "source_id": [f"s{bin_id:02d}-{i:02d}" for i in range(n)],
    }


def _write_campaign(root, campaign: str, *, n_bins: int, n_members: int = 6) -> None:
    fir = root / "fir"
    wise = root / "wise"
    for path in (
        fir,
        wise,
        fir / "stamps" / campaign,
        wise / "stamps" / campaign,
    ):
        path.mkdir(parents=True, exist_ok=True)
    sed = _sed()
    phot_rows, band_rows, stack_rows = [], [], []
    flux_bins = {}
    z_bins = {}
    weight_bins = {}
    id_bins = {}
    for b in range(n_bins):
        (fir / "stamps" / campaign / f"bin{b}").mkdir(parents=True)
        (wise / "stamps" / campaign / f"bin{b}").mkdir(parents=True)
        members = _members(b, n_members)
        ids = np.asarray(members["source_id"], dtype=object)
        flux = np.tile(sed * (1.0 + 0.2 * b), (n_members, 1))
        flux[0, 0] = np.nan  # one missing W1 measurement
        flux_bins[b] = flux[:, :4]
        z_bins[b] = members["z"]
        weight_bins[b] = members["weight"]
        id_bins[b] = ids
        for band, value in zip(HATLAS, sed[4:], strict=True):
            phot_rows.append(
                {
                    "bin": b,
                    "band": band,
                    "n_used": n_members,
                    "flux_mJy": value,
                    "err_mJy": 0.05 * abs(value),
                    "err_map_mJy": 0.06 * abs(value),
                    "err_bootstrap_mJy": 0.05 * abs(value),
                    "method": "pacs_aperture",
                }
            )
            table = pd.DataFrame({"source_id": ids, "weight": members["weight"]})
            table.to_parquet(
                fir / "stamps" / campaign / f"bin{b}" / f"{band}_members.parquet",
                index=False,
            )
            np.save(
                fir / "stamps" / campaign / f"bin{b}" / f"{band}.npy",
                np.full((21, 21), float(b), dtype=float),
            )
        for band in ("w3", "w4"):
            stack_rows.append(
                {
                    "bin": b,
                    "band": band,
                    "flux_mJy": 0.3 / CAL[band],
                    "err16_mJy": 0.29 / CAL[band],
                    "err84_mJy": 0.31 / CAL[band],
                    "n_src": n_members,
                }
            )
            audit = pd.DataFrame(
                {
                    "source_id": ids,
                    "status": ["used"] * (n_members - 1) + ["skipped"],
                }
            )
            audit.to_parquet(
                wise / "stamps" / campaign / f"bin{b}" / f"{band}_members.parquet",
                index=False,
            )
        band_rows.append(
            {
                "bin": b,
                "W1": 0.1,
                "W2": 0.2,
                "W3": 0.3,
                "W4": 0.4,
                "err_W1": 0.01,
                "err_W2": 0.02,
                "err_W3": 0.03,
                "err_W4": 0.04,
                "w4_estimator": "unwise_stack_B",
                "w3_cal": CAL["w3"],
                "w4_cal": CAL["w4"],
            }
        )
    pd.DataFrame(phot_rows).to_csv(fir / f"photometry_{campaign}.csv", index=False)
    pd.DataFrame(band_rows).to_csv(wise / f"bands_{campaign}.csv", index=False)
    pd.DataFrame(stack_rows).to_csv(wise / f"stack_w34_{campaign}.csv", index=False)
    np.savez(
        root / "wise" / f"persource_{campaign}.npz",
        **{f"flux_mjy_bin{b + 1}": flux_bins[b] for b in range(n_bins)},
        **{f"z_bin{b + 1}": z_bins[b] for b in range(n_bins)},
        **{f"weight_bin{b + 1}": weight_bins[b] for b in range(n_bins)},
        **{f"source_id_bin{b + 1}": id_bins[b] for b in range(n_bins)},
    )


def _write_alternatives(directory, *, n_fir: int = 2, n_oii: int = 3) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    fir_rows, oii_rows = [], []
    for scenario, shift in (("lbol", 0.1), ("mbh", 0.2), ("both", 0.3)):
        for b in range(n_fir):
            fir_rows.append(
                {
                    "sequence": f"{scenario}_graymatched",
                    "fir_bin": b,
                    "log_cf": -0.5 + 0.1 * b,
                    "sfr_fir": 20.0 + 5.0 * b + shift,
                    "sfr_fir_lo": 2.0,
                    "sfr_fir_hi": 3.0,
                    "sfr_oii_interp": 5.0,
                    "av": 1.0,
                    "av_lo": 0.1,
                    "av_hi": 0.1,
                    "extrap": "in",
                    "n": 100 + b,
                    "L_mean": 46.0 + shift,
                    "M_mean": 8.9 + shift,
                    "z_mean": 1.1,
                    "L_med": 46.0,
                    "M_med": 8.9,
                    "z_med": 1.1,
                }
            )
        for b in range(n_oii):
            oii_rows.append(
                {
                    "bin": b,
                    "n": 200 + b,
                    "cf_med": -0.6 + 0.1 * b,
                    "L_mean": 45.9,
                    "M_mean": 8.9,
                    "z_mean": 1.1,
                    "L_med": 45.9,
                    "M_med": 8.9,
                    "z_med": 1.1,
                    "sfr_oii": 5.0 + 0.5 * b,
                    "sfr_oii_lo": 0.2,
                    "sfr_oii_hi": 0.3,
                    "scenario": scenario,
                }
            )
    pd.DataFrame(fir_rows).to_csv(directory / "fir_nodes_final.csv", index=False)
    pd.DataFrame(oii_rows).to_csv(directory / "oii_bins_final.csv", index=False)


@pytest.fixture
def run(tmp_path):
    root = tmp_path / "run"
    _write_campaign(root, "main8", n_bins=2)
    _write_campaign(root, "zmatch", n_bins=1, n_members=5)
    _write_campaign(root, "z2cf4", n_bins=2)
    _write_campaign(root, "aggfull1", n_bins=1)
    _write_campaign(root, "agglowz1", n_bins=1)
    _write_alternatives(tmp_path / "alternatives")
    return root


@pytest.fixture
def exported(tmp_path, run, config):
    out = DerivedDir(tmp_path / "derived")
    inputs = load_config(_inputs(tmp_path, run, tmp_path / "alternatives"))
    record = derived.export(inputs, out, config)
    return out, record


def _inputs(tmp_path, run, alternatives):
    path = tmp_path / "export.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "run": str(run),
                "campaigns": ["main8", "zmatch", "z2cf4", "aggfull1", "agglowz1"],
                "steps": ["fits", "stamps", "robustness"],
                "alternatives": str(alternatives),
            }
        ),
        encoding="utf-8",
    )
    return path


def test_export_writes_every_product(exported):
    out, record = exported
    expected = {
        "fir/photometry.parquet",
        "fir/fits.parquet",
        "fir/lir_mc.npz",
        "fir/zshift.json",
        "fir/stamps.npz",
        "robustness/band_omission.parquet",
        "robustness/alternative.parquet",
    }
    assert expected <= set(out.files())
    fits = out.table("fir/fits.parquet")
    assert fits["campaign"].value_counts().to_dict() == {
        "main8": 2,
        "zmatch": 1,
        "z2cf4": 2,
        "aggfull1": 1,
        "agglowz1": 1,
    }
    photometry = out.table("fir/photometry.parquet")
    assert len(photometry) == 7 * len(BAND_NAMES_9)
    stamps = out.arrays("fir/stamps.npz")
    assert len(stamps) == 2 * len(HATLAS)
    assert record["inputs"]
    for entry in record["inputs"].values():
        assert "/" not in entry["path"] or not entry["path"].startswith("/")
        assert len(entry["sha256"]) == 64


def test_shift_is_the_aggregate_luminosity_ratio(exported):
    out, _ = exported
    fits = out.table("fir/fits.parquet").set_index("campaign")
    block = out.json("fir/zshift.json")
    expected = np.log10(fits.loc["agglowz1", "lir"] / fits.loc["aggfull1", "lir"])
    assert block["delta_log_sfr"] == pytest.approx(expected, rel=0, abs=1e-15)
    assert block["aggregates"]["agglowz1"]["n"] == fits.loc["agglowz1", "n"]


def test_draws_have_one_row_per_bin(exported):
    out, _ = exported
    draws = out.arrays("fir/lir_mc.npz")
    fits = out.table("fir/fits.parquet")
    for campaign, values in draws.items():
        bins = int((fits["campaign"] == campaign).sum())
        assert values.shape == (bins, 4)


def test_band_omission_removes_the_bands(exported):
    out, _ = exported
    table = out.table("robustness/band_omission.parquet")
    baseline = table[table["bands"] == "all"].set_index("bin")
    dropped = table[table["bands"] == "drop_W1W2"].set_index("bin")
    assert (dropped["n_ok"] == baseline["n_ok"] - 2).all()
    triple = table[table["bands"] == "drop_W1W2W3"].set_index("bin")
    assert (triple["n_ok"] == baseline["n_ok"] - 3).all()
    assert (table[table["bands"] == "all"]["frac_lir"] == 0).all()


def test_alternative_table_matches_its_source(exported, tmp_path):
    out, _ = exported
    table = out.table("robustness/alternative.parquet")
    scenarios = ("lbol", "mbh", "both")
    mine = alternatives_from_table(table, scenarios=scenarios)
    original = read_alternatives(
        tmp_path / "alternatives" / "fir_nodes_final.csv",
        tmp_path / "alternatives" / "oii_bins_final.csv",
        scenarios=scenarios,
    )
    for name in scenarios:
        np.testing.assert_array_equal(mine[name].fir.sfr, original[name].fir.sfr)
        np.testing.assert_array_equal(mine[name].oii.sfr, original[name].oii.sfr)
        np.testing.assert_array_equal(mine[name].oii.log_cf, original[name].oii.log_cf)
        np.testing.assert_array_equal(mine[name].n, original[name].n)


def test_stamps_are_the_saved_images(exported, run):
    out, _ = exported
    arrays = out.arrays("fir/stamps.npz")
    for key, value in arrays.items():
        band, _, index = key.rpartition("_bin")
        saved = np.load(run / "fir/stamps/main8" / f"bin{index}" / f"{band}.npy")
        np.testing.assert_array_equal(value, saved)


def test_provenance_paths_are_relative(exported, run):
    _, record = exported
    names = {entry["path"] for entry in record["inputs"].values()}
    assert "fir/mbb_main8.csv" not in names  # the fits are recomputed
    for entry in record["inputs"].values():
        assert not Path(entry["path"]).is_absolute()
        assert str(run) not in entry["path"]


# --------------------------------------------------------------------------
# readers, on the exported products plus a synthetic per-source table
# --------------------------------------------------------------------------


def _sources(n_bins: int, n_members: int = 6) -> pd.DataFrame:
    rows = []
    for b in range(n_bins):
        for i in range(n_members):
            rows.append(
                {
                    "source_id": f"s{b:02d}-{i:02d}",
                    "z": 0.9 + 0.02 * i,
                    "log_lbol": 46.0 + 0.05 * i,
                    "log_cf": -0.6 + 0.2 * b + 0.01 * i,
                    "fir_bin_main8": b,
                    "fir_bin_zmatch": -1,
                    "fir_bin_zsplit": b,
                }
            )
    return pd.DataFrame(rows)


def test_sequence_uses_the_bin_medians(exported, monkeypatch):
    out, _ = exported
    frame = _sources(2)
    monkeypatch.setattr(derived, "_sources", lambda d: frame)
    sequence = derived.fir_sequence(out, "main8", shifted=False)
    assert sequence.sfr.size == 2
    expected = np.array(
        [frame[frame["fir_bin_main8"] == b]["log_cf"].median() for b in range(2)]
    )
    np.testing.assert_array_equal(sequence.log_cf, expected)


def test_shift_scales_the_sequence(exported, monkeypatch):
    out, _ = exported
    monkeypatch.setattr(derived, "_sources", lambda d: _sources(2))
    plain = derived.fir_sequence(out, "main8", shifted=False)
    shifted = derived.fir_sequence(out, "main8", shifted=True)
    delta = out.json("fir/zshift.json")["delta_log_sfr"]
    np.testing.assert_allclose(shifted.sfr, plain.sfr * 10.0**delta, rtol=1e-15)
    np.testing.assert_array_equal(shifted.log_cf, plain.log_cf)


def test_split_campaign_returns_two_halves(exported, monkeypatch):
    out, _ = exported
    monkeypatch.setattr(derived, "_sources", lambda d: _sources(2))
    full = derived.fir_sequence(out, "z2cf4", shifted=False)
    low = derived.fir_sequence(out, "zsplit_low", shifted=False)
    high = derived.fir_sequence(out, "zsplit_high", shifted=False)
    np.testing.assert_array_equal(low.sfr, full.sfr[:1])
    np.testing.assert_array_equal(high.sfr, full.sfr[1:])


def test_fig7_inputs_key_the_images(exported, monkeypatch):
    out, _ = exported
    monkeypatch.setattr(derived, "_sources", lambda d: _sources(2))
    inputs = derived.fig7_inputs(out)
    assert set(inputs["stamps"]) == {(b, band) for b in range(2) for band in HATLAS}
    assert inputs["log_cf"].size == 2


def test_fig8_inputs_stack_the_bands(exported, monkeypatch, config):
    out, _ = exported
    monkeypatch.setattr(derived, "_sources", lambda d: _sources(2))
    inputs = derived.fig8_inputs(out, config)
    flux = inputs["flux"]
    assert flux.shape == (2, len(BAND_NAMES_9))
    assert np.isfinite(flux).all()
    assert inputs["lam_um"].size == config.get("fir.sed_grid.n")
    for key in ("total", "cold", "nuclear"):
        assert inputs[key].shape == (2, inputs["lam_um"].size)
        assert np.isfinite(inputs[key]).all()


def test_energy_balance_solves_every_bin(exported, monkeypatch, config):
    out, _ = exported
    monkeypatch.setattr(derived, "_sources", lambda d: _sources(2))
    fir = derived.fir_sequence(out, "main8", shifted=True)
    oii = Sequence(
        log_cf=np.linspace(-0.8, 0.1, 5),
        sfr=np.full(5, 10.0),
        lo=np.full(5, 0.5),
        hi=np.full(5, 0.5),
    )
    module = types.ModuleType("hotdust_clock.oii.derived")
    module.oii_sequence = lambda d, *, ratio: oii
    module.oii_ratio_sequence = lambda d, *, ratio: oii
    monkeypatch.setitem(sys.modules, "hotdust_clock.oii.derived", module)
    balance = derived.energy_balance(out, fir, config)
    assert set(balance) == {"fiducial", "c_low", "c_high", "r_low", "r_high"}
    for result in balance.values():
        assert result["av"].shape == fir.sfr.shape
        assert (result["sfr"] > fir.sfr).all()

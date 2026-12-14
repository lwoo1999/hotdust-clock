"""Synthetic export of the per-source table. No production products required."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from qsokit.ids import SourceId
from qsokit.spectra.composite import SPECM_NWAVE
from qsokit.spectra.specm import SpecmBundle

from hotdust_clock.config import ConfigError, load_config
from hotdust_clock.derived import DerivedDir, sha256
from hotdust_clock.sample.derived import export, load_sources, numbers
from hotdust_clock.sample.table import (
    FIR_BIN_MAIN8,
    FIR_BIN_ZMATCH,
    IN_FIR_FINAL,
    IN_OII_FINAL,
    LOG_CF,
    LOG_CF_K_FIR,
    LOG_CF_K_OII,
    LOG_L5100,
    LOG_MBH,
    OII_BIN,
    OUT_OF_SAMPLE,
    PER_SOURCE_COLUMNS,
    SOURCE_ID,
    Z,
)

_PAPER = {
    "sample": {
        "log_lbol_min": 46.0,
        "z_oii": [0.8, 1.3],
        "z_fir": [0.36, 2.0],
        "desi_snr_conti_min": 2.0,
        "w12_snr_min": 3.0,
        "av_max": 0.3,
        "log_cf_min": -1.2,
        "log_mbh_min": 0.0,
        "chi2_gate_k": 2.0,
        "chi2_mad_scale": 1.4826,
        "repeat_match_arcsec": 1.0,
        "repeat_dz_norm_max": 0.01,
    },
    "bins": {"oii": 2, "fir": 2, "fir_zmatch": 2, "fir_zsplit": 1},
}
_FIT_ID = "synthetic_fit"
_SDSS_CHI2 = (1.0, 1.2, 1.5, 1.8, 2.2, 2.6, 3.0, 4.0)
_DESI_CHI2 = (7.0, 9.0)


def _sid(survey: str, index: int) -> str:
    if survey == "sdss":
        return str(SourceId.parse(f"sdss:1000-50000-{index}"))
    return str(SourceId.parse(f"desi:{9000 + index}"))


def _parent_rows():
    """Ten sources. Counts are fixed in the tests below, not by the exporter."""
    specs = [
        ("sdss", 1, 1.00, 1.0, 0.10, 0.0, 800.0, 45.0, False, 0.1),
        ("sdss", 2, 1.05, 1.2, 0.10, 0.1, 900.0, 45.0, False, 0.1),
        ("sdss", 3, 1.10, 1.5, 0.10, 0.2, 1000.0, 45.0, False, 0.1),
        ("sdss", 4, 1.15, 1.8, 0.10, -0.1, 1100.0, 45.0, False, 0.1),
        ("sdss", 5, 0.50, 2.2, 0.10, 0.3, 1200.0, 45.0, False, 0.1),
        ("sdss", 6, 1.20, 2.6, 0.10, -1.2, 1300.0, 45.0, False, 0.1),
        ("sdss", 7, 1.00, 3.0, 0.40, 0.0, 1400.0, 45.0, False, 0.1),
        ("sdss", 8, 1.00, 4.0, 0.10, 0.0, 1700.0, 45.0, False, 0.0),
        ("desi", 1, 1.02, 7.0, 0.05, 0.05, 1500.0, 45.0, False, 0.1),
        ("desi", 2, 1.00, 9.0, 0.05, 0.40, 1600.0, 45.1, True, 0.1),
    ]
    rows = []
    fits = []
    for i, spec in enumerate(specs):
        survey, index, z, chi2, av, log_cf, temp, l5100, duplicate, sigma = spec
        sid = _sid(survey, index)
        ra = 10.0 if i in (0, 9) else 30.0 + 5.0 * i
        dec = 0.2 / 3600.0 if i == 9 else 0.0
        rows.append(
            {
                "source_id": sid,
                "survey": survey,
                "ra": ra,
                "dec": dec,
                "z": z,
                "log_lbol": 47.0,
                "log_mbh": 8.0,
                "log_ledd": -1.0,
                "log_l3000": 45.0,
                "psfmag_ok": True,
                "first_rq": True,
                "vlass_rq": True,
                "in_hatlas": True,
                "log_l3000_positive": True,
                "snr_conti": 5.0,
                "is_sdss_duplicate": duplicate,
                "w1_snr": 100.0,
                "w2_snr": 100.0,
            }
        )
        fits.append(
            {
                "source_id": sid,
                "fit_id": _FIT_ID,
                "success": True,
                "chi2": chi2,
                "av_physical": av,
                "nband": 8,
                "l_dust_1to3": 1.0,
                "log_cf": log_cf,
                "log_l5100_fit": l5100,
                "dust_temp": temp,
                "w2_sigma": sigma,
            }
        )
    return rows, fits


def _write_specm(run: Path, survey: str, ids: list[str]) -> None:
    flux = np.ones((len(ids), 2, SPECM_NWAVE), dtype=float)
    SpecmBundle(flux, np.array(ids, dtype=object)).save(
        run / "spectra" / survey / "specm.npy",
        run / "spectra" / survey / "specm_ids.parquet",
    )


def _write_inputs(root: Path) -> tuple[Path, Path]:
    run = root / "run"
    for relative in (
        "tables",
        "sed",
        "photometry",
        "spectra/sdss",
        "spectra/desi",
    ):
        (run / relative).mkdir(parents=True, exist_ok=True)
    rows, fits = _parent_rows()
    pd.DataFrame(rows).to_parquet(run / "tables" / "sources.parquet", index=False)
    fit_frame = pd.DataFrame(fits).drop(columns=["w2_sigma"])
    fit_frame.to_parquet(run / "sed" / "fits.parquet", index=False)
    long_rows = []
    for row, fit in zip(rows, fits, strict=True):
        for band in ("wise_w1", "wise_w2", "wise_w3", "wise_w4"):
            sigma = 0.1
            kind = "gaussian"
            if band == "wise_w2":
                sigma = fit["w2_sigma"]
            sdss_one = row["source_id"].endswith("-1") and row["survey"] == "sdss"
            sdss_two = row["source_id"].endswith("-2") and row["survey"] == "sdss"
            if band == "wise_w3" and sdss_one:
                kind = "upper_limit"
            if band == "wise_w4" and sdss_one:
                kind = "blend_upper"
            if band == "wise_w4" and sdss_two:
                kind = "upper_limit"
            long_rows.append(
                {
                    "source_id": row["source_id"],
                    "band": band,
                    "fnu_jy": 1.0,
                    "sigma_stat_jy": sigma,
                    "kind": kind,
                }
            )
    pd.DataFrame(long_rows).to_parquet(run / "photometry" / "long.parquet", index=False)
    pd.DataFrame(
        {"source_id": [row["source_id"] for row in rows], "n_w12": 2}
    ).to_parquet(run / "photometry" / "sources.parquet", index=False)
    by_survey = {"sdss": [], "desi": []}
    for row in rows:
        if row["source_id"].endswith("-5") or row["source_id"].endswith("-8"):
            continue
        by_survey[row["survey"]].append(row["source_id"])
    for survey, ids in by_survey.items():
        _write_specm(run, survey, ids)
    audited = [
        row["source_id"] for row in rows if not row["source_id"].endswith(("-5", "-8"))
    ]
    pd.DataFrame(
        {
            "source_id": audited,
            "core_pass": [not sid.endswith("-4") for sid in audited],
        }
    ).to_parquet(run / "tables" / "spectral_coverage_sdss_main.parquet", index=False)
    pd.DataFrame(
        {
            "source_id": [_sid("sdss", 1), _sid("sdss", 2), _sid("sdss", 3)],
            "survey": ["sdss", "sdss", "sdss"],
            "success_x": [True, True, True],
            "success_y": [True, True, True],
            "av_x": [0.1, 0.1, 0.1],
            "av_y": [0.1, 0.1, 0.5],
            "chi2_x": [1.0, 1.0, 1.0],
            "chi2_y": [1.0, 1.0, 1.0],
            "log_cf_x": [0.0, 0.0, 0.0],
            "log_cf_y": [0.01, 0.02, 0.50],
            "pass_x": [False, False, False],
            "pass_y": [False, False, True],
        }
    ).to_parquet(run / "tables" / "ukidss_pairs.parquet", index=False)
    inputs = {
        "sample": {
            "run": str(run),
            "sources": "tables/sources.parquet",
            "fits": "sed/fits.parquet",
            "fit_id": _FIT_ID,
            "photometry_long": "photometry/long.parquet",
            "photometry_sources": "photometry/sources.parquet",
            "sed_photometry_long": "photometry/long.parquet",
            "specm_sdss_npy": "spectra/sdss/specm.npy",
            "specm_sdss_ids": "spectra/sdss/specm_ids.parquet",
            "specm_desi_npy": "spectra/desi/specm.npy",
            "specm_desi_ids": "spectra/desi/specm_ids.parquet",
            "coverage_glob": "tables/spectral_coverage_*.parquet",
            "ukidss_pairs": "tables/ukidss_pairs.parquet",
            "steps": ["table", "ukidss"],
        }
    }
    inputs_path = root / "export.yaml"
    paper_path = root / "paper.yaml"
    inputs_path.write_text(yaml.safe_dump(inputs), encoding="utf-8")
    paper_path.write_text(yaml.safe_dump(_PAPER), encoding="utf-8")
    return inputs_path, paper_path


def _mad_threshold(values) -> float:
    x = np.log10(np.asarray(values, dtype=float))
    center = float(np.median(x))
    sigma = 1.4826 * float(np.median(np.abs(x - center)))
    return float(10.0 ** (center + 2.0 * sigma))


@pytest.fixture
def exported(tmp_path: Path):
    inputs_path, paper_path = _write_inputs(tmp_path)
    out = DerivedDir(tmp_path / "derived")
    record = export(
        load_config(inputs_path).section("sample"), out, load_config(paper_path)
    )
    return out, load_config(paper_path), record, tmp_path / "run"


def test_missing_input_names_the_key(tmp_path: Path):
    inputs_path, paper_path = _write_inputs(tmp_path)
    inputs = load_config(inputs_path).section("sample")
    broken = dict(inputs.data)
    broken["photometry_long"] = "missing/long.parquet"
    cfg = load_config(paper_path)
    with pytest.raises(FileNotFoundError, match="photometry_long"):
        export(type(inputs)(broken, inputs.source), DerivedDir(tmp_path / "out"), cfg)


def test_unknown_step_raises(tmp_path: Path):
    inputs_path, paper_path = _write_inputs(tmp_path)
    inputs = load_config(inputs_path).section("sample")
    broken = dict(inputs.data)
    broken["steps"] = ("nope",)
    with pytest.raises(ConfigError, match="nope"):
        export(
            type(inputs)(broken, inputs.source),
            DerivedDir(tmp_path / "out"),
            load_config(paper_path),
        )


def test_export_counts_and_w12_not_from_parent_snr(exported):
    out, cfg, _record, _run = exported
    frame = load_sources(out)
    assert set(PER_SOURCE_COLUMNS) <= set(frame.columns)
    assert frame[SOURCE_ID].is_unique
    absent = {_sid("sdss", 8), _sid("desi", 2)}
    assert absent.isdisjoint(set(frame[SOURCE_ID]))
    by_id = frame.set_index(SOURCE_ID)
    assert float(by_id.loc[_sid("sdss", 1), "w1_snr"]) == pytest.approx(10.0)
    assert bool(by_id.loc[_sid("sdss", 1), "w12_available"])
    assert not bool(by_id.loc[_sid("sdss", 4), "specm_available"])
    assert bool(by_id.loc[_sid("sdss", 4), "in_oii_preselection"])
    assert not bool(by_id.loc[_sid("sdss", 4), IN_OII_FINAL])
    assert bool(by_id.loc[_sid("sdss", 4), IN_FIR_FINAL])
    assert bool(by_id.loc[_sid("sdss", 6), "in_oii_final_ungated"])
    assert not bool(by_id.loc[_sid("sdss", 6), IN_OII_FINAL])
    assert not bool(by_id.loc[_sid("sdss", 7), "sed_quality"])
    assert not bool(by_id.loc[_sid("sdss", 5), "in_oii_preselection"])
    assert bool(by_id.loc[_sid("sdss", 5), IN_FIR_FINAL])
    assert int(by_id.loc[_sid("sdss", 6), OII_BIN]) == OUT_OF_SAMPLE
    assert int(frame.loc[frame[IN_OII_FINAL], OII_BIN].min()) == 0
    got = {item.key: item for item in numbers(out, cfg)}
    assert got["sample.n_oii_preselection"].value == 7
    assert got["sample.n_oii_preselection"].printed == "7 (6 + 1)"
    assert got["sample.n_oii_final"].value == 4
    assert got["sample.n_oii_final_sdss"].value == 3
    assert got["sample.n_oii_final_desi"].value == 1
    assert got["sample.n_fir_preselection"].value == 8
    assert got["sample.n_fir_final"].value == 6
    assert got["sample.n_fir_final_sdss"].value == 5
    assert got["sample.n_cf_floor_oii"].value == 1
    assert got["sample.n_cf_floor_fir"].value == 1
    assert got["sample.n_cf_floor_fir_sdss"].value == 1
    assert got["sample.n_cf_floor_fir_desi"].value == 0
    assert got["sample.w12_n_oii"].value == 9
    assert got["sample.w12_n_both_oii"].value == 8
    assert got["sample.w12_frac_oii"].value == pytest.approx(8 / 9)
    assert got["sample.w12_frac_fir"].value == pytest.approx(9 / 10)
    assert got["sample.w3_frac_oii"].value == pytest.approx(1 / 7)
    assert got["sample.w4_frac_oii"].value == pytest.approx(2 / 7)
    assert got["sample.w3_frac_fir"].value == pytest.approx(1 / 8)
    assert got["sample.w4_frac_fir"].value == pytest.approx(2 / 8)
    assert got["sample.av_n_eligible_oii"].value == 7
    assert got["sample.av_n_excluded_oii"].value == 1
    assert got["sample.av_frac_oii"].value == pytest.approx(1 / 7)
    assert got["sample.av_n_eligible_fir"].value == 8
    assert got["sample.av_n_excluded_fir"].value == 1
    assert got["sample.dust_temp_min"].value == 800.0
    assert got["sample.dust_temp_max"].value == 1500.0
    assert got["sample.dust_temp_min"].printed == "800"
    assert got["sample.n_repeat"].value == 1
    assert got["sample.repeat_median_log_l5100"].value == pytest.approx(0.1)
    assert got["sample.repeat_median_log_cf"].value == pytest.approx(0.4)
    assert got["sample.repeat_median_log_mbh"].value == pytest.approx(0.0)
    assert got["sample.ukidss_n_candidates"].value == 3
    assert got["sample.ukidss_n_both_pass"].value == 2
    assert got["sample.ukidss_delta_median"].value == pytest.approx(0.015)
    assert got["sample.ukidss_delta_p16"].value == pytest.approx(
        np.percentile([0.01, 0.02], 16)
    )
    assert got["sample.ukidss_delta_p84"].value == pytest.approx(
        np.percentile([0.01, 0.02], 84)
    )
    for item in got.values():
        assert item.where == "hotdust_clock.sample.derived.numbers"
    assert set(got) == {
        "sample.n_oii_preselection",
        "sample.n_oii_preselection_sdss",
        "sample.n_oii_preselection_desi",
        "sample.n_oii_final",
        "sample.n_oii_final_sdss",
        "sample.n_oii_final_desi",
        "sample.n_fir_preselection",
        "sample.n_fir_preselection_sdss",
        "sample.n_fir_preselection_desi",
        "sample.n_fir_final",
        "sample.n_fir_final_sdss",
        "sample.n_fir_final_desi",
        "sample.n_cf_floor_oii",
        "sample.n_cf_floor_oii_sdss",
        "sample.n_cf_floor_oii_desi",
        "sample.n_cf_floor_fir",
        "sample.n_cf_floor_fir_sdss",
        "sample.n_cf_floor_fir_desi",
        "sample.w12_n_oii",
        "sample.w12_n_both_oii",
        "sample.w12_frac_oii",
        "sample.w12_n_fir",
        "sample.w12_n_both_fir",
        "sample.w12_frac_fir",
        "sample.w3_frac_oii",
        "sample.w4_frac_oii",
        "sample.w3_frac_fir",
        "sample.w4_frac_fir",
        "sample.av_n_eligible_oii",
        "sample.av_n_excluded_oii",
        "sample.av_frac_oii",
        "sample.av_n_eligible_fir",
        "sample.av_n_excluded_fir",
        "sample.av_frac_fir",
        "sample.chi2_n_sdss",
        "sample.chi2_threshold_sdss",
        "sample.chi2_n_desi",
        "sample.chi2_threshold_desi",
        "sample.dust_temp_min",
        "sample.dust_temp_max",
        "sample.n_repeat",
        "sample.repeat_median_log_l5100",
        "sample.repeat_median_log_cf",
        "sample.repeat_median_log_mbh",
        "sample.ukidss_n_candidates",
        "sample.ukidss_n_both_pass",
        "sample.ukidss_delta_median",
        "sample.ukidss_delta_p16",
        "sample.ukidss_delta_p84",
        "sample.median_eddington_ratio_oii",
    }


def test_chi2_threshold_matches_an_independent_mad(exported):
    out, _cfg, _record, _run = exported
    gate = out.json("sample/chi2_gate.json")["per_survey"]
    assert gate["sdss"]["n"] == 8
    assert gate["desi"]["n"] == 2
    assert gate["sdss"]["threshold"] == _mad_threshold(_SDSS_CHI2)
    assert gate["desi"]["threshold"] == _mad_threshold(_DESI_CHI2)


def test_cfk_residual_identity_and_bins(exported):
    out, _cfg, _record, _run = exported
    frame = load_sources(out)
    payload = out.json("sample/cf_k.json")
    assert payload["rebuilt"] is True
    assert payload["oii"]["n"] == 4
    assert payload["fir"]["n"] == 6
    for name, mask_name, residual_name in (
        ("oii", IN_OII_FINAL, LOG_CF_K_OII),
        ("fir", IN_FIR_FINAL, LOG_CF_K_FIR),
    ):
        coef = np.asarray(payload[name]["coefficients"], dtype=float)
        assert coef.shape == (4,)
        chosen = frame.loc[frame[mask_name].to_numpy(dtype=bool)]
        predicted = (
            coef[0] * chosen[LOG_L5100].to_numpy(dtype=float)
            + coef[1] * np.log10(1.0 + chosen[Z].to_numpy(dtype=float))
            + coef[2] * chosen[LOG_MBH].to_numpy(dtype=float)
            + coef[3]
        )
        residual = chosen[LOG_CF].to_numpy(dtype=float) - predicted
        assert residual == pytest.approx(chosen[residual_name].to_numpy(dtype=float))
    oii_bins = frame.loc[frame[IN_OII_FINAL], OII_BIN].to_numpy(dtype=int)
    assert sorted(set(oii_bins)) == [0, 1]
    assert abs(int((oii_bins == 0).sum()) - int((oii_bins == 1).sum())) <= 1
    assert int((frame[OII_BIN] == OUT_OF_SAMPLE).sum()) == len(frame) - 4
    fir_bins = frame.loc[frame[IN_FIR_FINAL], FIR_BIN_MAIN8].to_numpy(dtype=int)
    assert abs(int((fir_bins == 0).sum()) - int((fir_bins == 1).sum())) <= 1
    zmatch = frame.loc[frame[FIR_BIN_ZMATCH] >= 0, FIR_BIN_ZMATCH].to_numpy(dtype=int)
    assert len(zmatch) == 5
    assert abs(int((zmatch == 0).sum()) - int((zmatch == 1).sum())) <= 1


def test_ukidss_passes_are_recomputed(exported):
    out, _cfg, _record, _run = exported
    pairs = out.table("sample/ukidss_pairs.parquet")
    failing = pairs.loc[np.isclose(pairs["log_cf_y"], 0.50)].iloc[0]
    assert bool(failing["pass_x"])
    assert not bool(failing["pass_y"])


def test_provenance_paths_are_relative(exported):
    _out, _cfg, record, run = exported
    assert record["notes"]
    for item in record["inputs"].values():
        assert not Path(item["path"]).is_absolute()
        assert item["sha256"] == sha256(run / item["path"])
    assert record["inputs"]["sources"]["path"] == "tables/sources.parquet"

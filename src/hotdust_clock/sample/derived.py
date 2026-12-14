"""Derived per-source table and the sample numbers computed from it.

``export`` reads the level-2 carrier, the SED fits, the photometry long table
and the processed spectra. It does not refit the SED. W1/W2 availability is
computed from the long table. W3/W4 statuses are that table's ``kind`` column.
CF_k is refit on each final sample. A missing input raises.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from qsokit.catalogs.photometry import (
    w12_available_from_photometry,
    w12_snr_from_photometry,
)
from qsokit.errors import ContractError
from qsokit.ids import SourceId
from qsokit.sed.censoring import DETECTION, NO_COVERAGE, STATUSES
from qsokit.spectra.availability import coverage_from_processed_files
from qsokit.table import SourceTable

from hotdust_clock.config import Config, ConfigError
from hotdust_clock.derived import Number, sha256
from hotdust_clock.sample.bins import (
    assign_fir_main8,
    assign_fir_zmatch,
    assign_fir_zsplit,
    assign_oii,
    bin_log_cf_median,
)
from hotdust_clock.sample.cfk import fit_cf_k
from hotdust_clock.sample.chi2 import estimate_survey_mad
from hotdust_clock.sample.coverage import core_pass_map, coverage_frame
from hotdust_clock.sample.cutflow import count_by_survey, cutflow
from hotdust_clock.sample.diagnostics import (
    av_exclusion_rate,
    both_pass_delta,
    censored_fraction,
    one_to_one_match,
    quality_pass,
    repeat_offsets,
    repeat_redshift_ok,
    successful_fit_mask,
)
from hotdust_clock.sample.gates import non_sed_mask
from hotdust_clock.sample.table import (
    AV_PHYSICAL,
    CHI2,
    DEC,
    FIR_BIN_MAIN8,
    FIR_BIN_ZMATCH,
    FIR_BIN_ZSPLIT,
    FIRST_RQ,
    FLAGS_COMPUTED,
    IN_FIR_FINAL,
    IN_HATLAS,
    IN_OII_FINAL,
    IS_SDSS_DUPLICATE,
    LOG_CF,
    LOG_CF_K_FIR,
    LOG_CF_K_OII,
    LOG_L3000,
    LOG_L3000_POSITIVE,
    LOG_L5100,
    LOG_LBOL,
    LOG_LEDD,
    LOG_MBH,
    OII_BIN,
    OUT_OF_SAMPLE,
    PER_SOURCE_COLUMNS,
    PSFMAG_OK,
    RA,
    SNR_CONTI,
    SOURCE_ID,
    SPECM_AVAILABLE,
    SUCCESS,
    SURVEY,
    SURVEY_DESI,
    SURVEY_SDSS,
    VLASS_RQ,
    W1_SNR,
    W2_SNR,
    W12_AVAILABLE,
    W12_COMPUTED,
    Z,
)

SOURCES_REL = "sources.parquet"
CFK_REL = "sample/cf_k.json"
CHI2_REL = "sample/chi2_gate.json"
W12_REL = "sample/w12_snr.json"
REPEAT_REL = "sample/repeat_pairs.parquet"
UKIDSS_REL = "sample/ukidss_pairs.parquet"

DUST_TEMP = "dust_temp"
NBAND = "nband"
L_DUST = "l_dust_1to3"
W3_STATUS = "w3_status"
W4_STATUS = "w4_status"
IN_OII_PRESELECTION = "in_oii_preselection"
IN_FIR_PRESELECTION = "in_fir_preselection"
IN_OII_FINAL_UNGATED = "in_oii_final_ungated"
IN_FIR_FINAL_UNGATED = "in_fir_final_ungated"
SED_QUALITY = "sed_quality"
W3_BAND = "wise_w3"
W4_BAND = "wise_w4"

_WHERE = "hotdust_clock.sample.derived.numbers"
_STEPS = ("table", "ukidss")
_FIT_COLUMNS = (
    SOURCE_ID,
    "fit_id",
    SUCCESS,
    CHI2,
    AV_PHYSICAL,
    NBAND,
    L_DUST,
    LOG_CF,
    "log_l5100_fit",
    DUST_TEMP,
)
_PARENT_COLUMNS = (
    SOURCE_ID,
    SURVEY,
    Z,
    LOG_LBOL,
    LOG_MBH,
    LOG_LEDD,
    LOG_L3000,
    RA,
    DEC,
    PSFMAG_OK,
    FIRST_RQ,
    VLASS_RQ,
    IN_HATLAS,
    LOG_L3000_POSITIVE,
    SNR_CONTI,
    IS_SDSS_DUPLICATE,
)
_TABLE_FILES = (
    "sources",
    "fits",
    "photometry_long",
    "sed_photometry_long",
    "photometry_sources",
    "specm_sdss_npy",
    "specm_sdss_ids",
    "specm_desi_npy",
    "specm_desi_ids",
)
_OUTPUT_COLUMNS = (
    *PER_SOURCE_COLUMNS,
    IN_OII_PRESELECTION,
    IN_FIR_PRESELECTION,
    IN_OII_FINAL_UNGATED,
    IN_FIR_FINAL_UNGATED,
    SED_QUALITY,
    AV_PHYSICAL,
    CHI2,
    DUST_TEMP,
    SUCCESS,
    NBAND,
    L_DUST,
    W12_AVAILABLE,
    W1_SNR,
    W2_SNR,
    SPECM_AVAILABLE,
    W3_STATUS,
    W4_STATUS,
)


def _sample_config(cfg: Config) -> dict:
    return {
        "z_oii": cfg.interval("sample.z_oii"),
        "z_fir": cfg.interval("sample.z_fir"),
        "lbol_min": float(cfg.get("sample.log_lbol_min")),
        "log_mbh_min": float(cfg.get("sample.log_mbh_min")),
        "desi_snr_conti_min": float(cfg.get("sample.desi_snr_conti_min")),
        "w12_snr_min": float(cfg.get("sample.w12_snr_min")),
        "av_max": float(cfg.get("sample.av_max")),
        "log_cf_min": float(cfg.get("sample.log_cf_min")),
        "chi2_k": float(cfg.get("sample.chi2_gate_k")),
        "chi2_scale": float(cfg.get("sample.chi2_mad_scale")),
        "repeat_arcsec": float(cfg.get("sample.repeat_match_arcsec")),
        "repeat_dz": float(cfg.get("sample.repeat_dz_norm_max")),
        "n_oii": int(cfg.get("bins.oii")),
        "n_fir": int(cfg.get("bins.fir")),
        "n_zmatch": int(cfg.get("bins.fir_zmatch")),
        "n_zsplit": int(cfg.get("bins.fir_zsplit")),
    }


def _steps(inputs: Config) -> list[str]:
    if "steps" not in inputs.data:
        return list(_STEPS)
    steps = [str(item) for item in inputs.get("steps")]
    unknown = [item for item in steps if item not in _STEPS]
    if unknown:
        raise ConfigError(f"unknown sample steps {unknown}")
    if not steps:
        raise ConfigError("sample steps is empty")
    return steps


def _run(inputs: Config) -> Path:
    path = Path(str(inputs.get("run")))
    if not path.is_absolute():
        path = Path.cwd() / path
    return path


def _resolve(inputs: Config, key: str) -> Path:
    raw = Path(str(inputs.get(key)))
    if raw.is_absolute():
        return raw
    return _run(inputs) / raw


def _require_file(inputs: Config, key: str) -> Path:
    path = _resolve(inputs, key)
    if not path.is_file():
        raise FileNotFoundError(f"sample export: missing input {key}: {path}")
    return path


def _relative(path: Path, run: Path) -> str:
    try:
        return path.resolve().relative_to(run.resolve()).as_posix()
    except ValueError:
        return path.name


def _record(store: dict, name: str, path: Path, run: Path) -> None:
    store[name] = {"path": _relative(path, run), "sha256": sha256(path)}


def _optional_file(inputs: Config, key: str) -> Path | None:
    if key not in inputs.data:
        return None
    return _require_file(inputs, key)


def _read_sources(path: Path) -> pd.DataFrame:
    frame = SourceTable(pd.read_parquet(path)).frame.copy()
    missing = [name for name in _PARENT_COLUMNS if name not in frame.columns]
    if missing:
        raise ContractError(f"sources table missing {missing}")
    if FLAGS_COMPUTED in frame.columns:
        if not bool(SourceTable(frame).bool_mask(FLAGS_COMPUTED).all()):
            raise ContractError("flags_computed must be true for every row")
    else:
        frame[FLAGS_COMPUTED] = True
    return frame


def _attach_fits(frame: pd.DataFrame, path: Path, fit_id: str) -> pd.DataFrame:
    try:
        fits = pd.read_parquet(path, columns=list(_FIT_COLUMNS))
    except (KeyError, ValueError) as exc:
        raise ContractError("fit table is missing a required column") from exc
    fits = fits.loc[fits["fit_id"].astype(str) == str(fit_id)].drop(columns=["fit_id"])
    if fits.empty:
        raise ContractError(f"fit table has no rows for fit_id {fit_id}")
    fits[SOURCE_ID] = [str(SourceId.parse(str(item))) for item in fits[SOURCE_ID]]
    if fits[SOURCE_ID].duplicated().any():
        raise ContractError("fit table has duplicate source_id for the requested fit")
    aligned = fits.set_index(SOURCE_ID).reindex(frame[SOURCE_ID].to_numpy())
    out = frame.copy()
    out[SUCCESS] = aligned[SUCCESS].fillna(False).to_numpy(dtype=bool)
    for name in (CHI2, AV_PHYSICAL, NBAND, L_DUST, LOG_CF, DUST_TEMP):
        out[name] = aligned[name].to_numpy(dtype=float)
    out[LOG_L5100] = aligned["log_l5100_fit"].to_numpy(dtype=float)
    return out


def _attach_w12(
    frame: pd.DataFrame, long: pd.DataFrame, sources: pd.DataFrame
) -> pd.DataFrame:
    ids = frame[SOURCE_ID].to_numpy()
    available = w12_available_from_photometry(ids, long=long, sources=sources)
    w1, w2 = w12_snr_from_photometry(ids, long=long)
    out = frame.copy()
    out[W12_AVAILABLE] = np.asarray(available, dtype=bool)
    out[W1_SNR] = np.asarray(w1, dtype=float)
    out[W2_SNR] = np.asarray(w2, dtype=float)
    out[W12_COMPUTED] = True
    return out


def _coverage_audits(inputs: Config, run: Path, store: dict) -> dict[str, bool]:
    if "coverage_glob" not in inputs.data:
        raise ConfigError(f"{inputs.source}: missing key 'coverage_glob'")
    pattern = str(inputs.get("coverage_glob"))
    if Path(pattern).is_absolute():
        raise ConfigError("coverage_glob must be relative to the run")
    matches = sorted(path for path in run.glob(pattern) if path.is_file())
    if not matches:
        raise FileNotFoundError("sample export: missing input coverage_glob")
    frames = []
    for path in matches:
        rel = _relative(path, run)
        _record(store, f"coverage:{rel}", path, run)
        try:
            frames.append(pd.read_parquet(path, columns=[SOURCE_ID, "core_pass"]))
        except (KeyError, ValueError) as exc:
            raise ContractError(
                f"coverage audit {rel} lacks source_id or core_pass"
            ) from exc
    return core_pass_map(
        np.concatenate([item[SOURCE_ID].to_numpy() for item in frames]),
        np.concatenate([item["core_pass"].to_numpy() for item in frames]),
    )


def _attach_specm(frame: pd.DataFrame, inputs: Config, store: dict) -> pd.DataFrame:
    run = _run(inputs)
    sdss_report = _optional_file(inputs, "specm_sdss_report")
    desi_report = _optional_file(inputs, "specm_desi_report")
    if sdss_report is not None:
        _record(store, "specm_sdss_report", sdss_report, run)
    if desi_report is not None:
        _record(store, "specm_desi_report", desi_report, run)
    coverage = coverage_from_processed_files(
        frame[SOURCE_ID].to_numpy(),
        sdss_npy=_require_recorded(inputs, "specm_sdss_npy", store),
        sdss_ids=_require_recorded(inputs, "specm_sdss_ids", store),
        desi_npy=_require_recorded(inputs, "specm_desi_npy", store),
        desi_ids=_require_recorded(inputs, "specm_desi_ids", store),
        sdss_report=sdss_report,
        desi_report=desi_report,
    )
    audits = _coverage_audits(inputs, run, store)
    return coverage_frame(frame, coverage, audits)


def _require_recorded(inputs: Config, key: str, store: dict) -> Path:
    path = _require_file(inputs, key)
    _record(store, key, path, _run(inputs))
    return path


def _band_status(long: pd.DataFrame, source_ids: np.ndarray, band: str) -> np.ndarray:
    if "kind" not in long.columns or "band" not in long.columns:
        raise ContractError("photometry long missing kind or band")
    wanted = [str(SourceId.parse(str(item))) for item in source_ids]
    index = {sid: i for i, sid in enumerate(wanted)}
    out = np.full(len(wanted), NO_COVERAGE, dtype=object)
    keep = long["band"].astype(str).to_numpy() == band
    if not bool(keep.any()):
        return out
    sub = long.loc[keep, [SOURCE_ID, "kind"]]
    seen: set[str] = set()
    for sid, kind in zip(
        sub[SOURCE_ID].to_numpy(), sub["kind"].to_numpy(), strict=True
    ):
        key = str(SourceId.parse(str(sid)))
        slot = index.get(key)
        if slot is None:
            continue
        if key in seen:
            raise ContractError(f"multiple {band} rows for one source")
        # The SED input table spells a detection with its likelihood kind.
        label = DETECTION if str(kind) == "gaussian" else str(kind)
        if label not in STATUSES:
            raise ContractError(f"unknown {band} kind {label!r}")
        seen.add(key)
        out[slot] = label
    return out


def _chi2_gate(frame: pd.DataFrame, sample: dict) -> tuple[dict[str, float], dict]:
    survey = frame[SURVEY].astype(str).to_numpy()
    success = frame[SUCCESS].to_numpy(dtype=bool)
    chi2 = frame[CHI2].to_numpy(dtype=float)
    thresholds: dict[str, float] = {}
    per_survey: dict[str, dict] = {}
    for name in sorted(set(survey)):
        selected = (survey == name) & success
        mad = estimate_survey_mad(
            chi2[selected], k=sample["chi2_k"], mad_scale=sample["chi2_scale"]
        )
        thresholds[name] = mad.threshold
        per_survey[name] = {
            "n": mad.n,
            "center": mad.center,
            "sigma_mad": mad.sigma_mad,
            "k": mad.k,
            "mad_scale": mad.mad_scale,
            "threshold": mad.threshold,
        }
    return thresholds, {"per_survey": per_survey}


def _repeat_pairs(
    frame: pd.DataFrame, sample: dict, thresholds: dict[str, float]
) -> pd.DataFrame:
    survey = frame[SURVEY].astype(str).to_numpy()
    desi = (survey == SURVEY_DESI) & frame[IS_SDSS_DUPLICATE].to_numpy(dtype=bool)
    sdss = survey == SURVEY_SDSS
    if not bool(desi.any()) or not bool(sdss.any()):
        raise ContractError("repeat pairs need SDSS rows and flagged DESI duplicates")
    desi_pos = np.flatnonzero(desi)
    sdss_pos = np.flatnonzero(sdss)
    ra = frame[RA].to_numpy(dtype=float)
    dec = frame[DEC].to_numpy(dtype=float)
    match = one_to_one_match(
        ra[desi_pos],
        dec[desi_pos],
        ra[sdss_pos],
        dec[sdss_pos],
        radius_arcsec=sample["repeat_arcsec"],
    )
    linked = match >= 0
    desi_hit = desi_pos[linked]
    sdss_hit = sdss_pos[match[linked]]
    z = frame[Z].to_numpy(dtype=float)
    redshift_ok = repeat_redshift_ok(
        z[desi_hit], z[sdss_hit], dz_norm_max=sample["repeat_dz"]
    )
    desi_hit = desi_hit[redshift_ok]
    sdss_hit = sdss_hit[redshift_ok]
    scope = non_sed_mask(
        frame,
        view="fir",
        z_lo=sample["z_fir"][0],
        z_hi=sample["z_fir"][1],
        lbol_min=sample["lbol_min"],
        log_mbh_min=sample["log_mbh_min"],
        desi_snr_conti_min=sample["desi_snr_conti_min"],
        w12_snr_min=sample["w12_snr_min"],
        apply_desi_duplicate_cut=False,
    )
    quality = quality_pass(
        frame[SUCCESS].to_numpy(dtype=bool),
        frame[AV_PHYSICAL].to_numpy(dtype=float),
        frame[CHI2].to_numpy(dtype=float),
        frame[LOG_CF].to_numpy(dtype=float),
        survey,
        av_max=sample["av_max"],
        log_cf_min=sample["log_cf_min"],
        chi2_thresholds=thresholds,
    )
    keep = scope[desi_hit] & scope[sdss_hit] & quality[desi_hit] & quality[sdss_hit]
    desi_hit = desi_hit[keep]
    sdss_hit = sdss_hit[keep]
    if desi_hit.size == 0:
        raise ContractError("repeat sample is empty")
    l5100 = frame[LOG_L5100].to_numpy(dtype=float)
    log_cf = frame[LOG_CF].to_numpy(dtype=float)
    log_mbh = frame[LOG_MBH].to_numpy(dtype=float)
    delta_l = l5100[desi_hit] - l5100[sdss_hit]
    delta_cf = log_cf[desi_hit] - log_cf[sdss_hit]
    delta_m = log_mbh[desi_hit] - log_mbh[sdss_hit]
    finite = np.isfinite(delta_l) & np.isfinite(delta_cf) & np.isfinite(delta_m)
    if not bool(finite.all()):
        raise ContractError("repeat offsets must be finite")
    ids = frame[SOURCE_ID].to_numpy()
    return pd.DataFrame(
        {
            "desi_source_id": ids[desi_hit],
            "sdss_source_id": ids[sdss_hit],
            "delta_log_l5100": delta_l,
            "delta_log_cf": delta_cf,
            "delta_log_mbh": delta_m,
        }
    )


def _json_floats(values) -> list:
    out = []
    for item in np.asarray(values, dtype=float):
        out.append(float(item) if np.isfinite(item) else None)
    return out


def _coef_list(coefficients) -> list | None:
    if coefficients is None:
        return None
    return [float(item) for item in np.asarray(coefficients, dtype=float)]


def _assign_products(frame: pd.DataFrame, sample: dict, masks: dict) -> dict:
    oii_final = masks["oii_final"]
    fir_final = masks["fir_final"]
    oii_fit = fit_cf_k(
        frame[LOG_CF].to_numpy(dtype=float),
        frame[LOG_L5100].to_numpy(dtype=float),
        frame[Z].to_numpy(dtype=float),
        frame[LOG_MBH].to_numpy(dtype=float),
        mask=oii_final,
    )
    fir_fit = fit_cf_k(
        frame[LOG_CF].to_numpy(dtype=float),
        frame[LOG_L5100].to_numpy(dtype=float),
        frame[Z].to_numpy(dtype=float),
        frame[LOG_MBH].to_numpy(dtype=float),
        mask=fir_final,
    )
    frame[LOG_CF_K_OII] = oii_fit.residual
    frame[LOG_CF_K_FIR] = fir_fit.residual
    frame[OII_BIN] = assign_oii(frame, mask=oii_final, n_bins=sample["n_oii"])
    frame[FIR_BIN_MAIN8] = assign_fir_main8(
        frame, mask=fir_final, n_bins=sample["n_fir"]
    )
    frame[FIR_BIN_ZMATCH] = assign_fir_zmatch(
        frame,
        in_fir=fir_final,
        z_lo=sample["z_oii"][0],
        z_hi=sample["z_oii"][1],
        n_bins=sample["n_zmatch"],
    )
    frame[FIR_BIN_ZSPLIT] = assign_fir_zsplit(
        frame, in_fir=fir_final, n_per_half=sample["n_zsplit"]
    )
    frame[IN_OII_FINAL] = oii_final
    frame[IN_FIR_FINAL] = fir_final
    return {
        "rebuilt": True,
        "oii": {
            "n": int(oii_final.sum()),
            "coefficients": _coef_list(oii_fit.coefficients),
            "bin_log_cf_median": _json_floats(
                bin_log_cf_median(
                    frame[LOG_CF].to_numpy(dtype=float),
                    frame[OII_BIN].to_numpy(),
                    n_bins=sample["n_oii"],
                )
            ),
        },
        "fir": {
            "n": int(fir_final.sum()),
            "coefficients": _coef_list(fir_fit.coefficients),
            "bin_log_cf_median": _json_floats(
                bin_log_cf_median(
                    frame[LOG_CF].to_numpy(dtype=float),
                    frame[FIR_BIN_MAIN8].to_numpy(),
                    n_bins=sample["n_fir"],
                )
            ),
        },
    }


def _export_table(inputs: Config, out, sample: dict) -> dict:
    store: dict = {}
    sources_path = _require_recorded(inputs, "sources", store)
    fits_path = _require_recorded(inputs, "fits", store)
    long_path = _require_recorded(inputs, "photometry_long", store)
    photo_sources_path = _require_recorded(inputs, "photometry_sources", store)
    fit_id = str(inputs.get("fit_id"))
    frame = _read_sources(sources_path)
    long = pd.read_parquet(long_path)
    photo_sources = pd.read_parquet(photo_sources_path)
    frame = _attach_w12(frame, long, photo_sources)
    frame = _attach_fits(frame, fits_path, fit_id)
    frame = _attach_specm(frame, inputs, store)
    # W3/W4 constraint types are those of the SED fit, i.e. of its input table.
    sed_long_path = _require_recorded(inputs, "sed_photometry_long", store)
    sed_long = pd.read_parquet(sed_long_path, columns=[SOURCE_ID, "band", "kind"])
    frame[W3_STATUS] = _band_status(sed_long, frame[SOURCE_ID].to_numpy(), W3_BAND)
    frame[W4_STATUS] = _band_status(sed_long, frame[SOURCE_ID].to_numpy(), W4_BAND)
    thresholds, chi2_record = _chi2_gate(frame, sample)
    flow = cutflow(
        frame,
        z_oii=sample["z_oii"],
        z_fir=sample["z_fir"],
        lbol_min=sample["lbol_min"],
        log_mbh_min=sample["log_mbh_min"],
        desi_snr_conti_min=sample["desi_snr_conti_min"],
        w12_snr_min=sample["w12_snr_min"],
        apply_desi_duplicate_cut=True,
        av_max=sample["av_max"],
        log_cf_min=sample["log_cf_min"],
        chi2_thresholds=thresholds,
    )
    masks = flow["masks"]
    repeats = _repeat_pairs(frame, sample, thresholds)
    cfk = _assign_products(frame, sample, masks)
    frame[IN_OII_PRESELECTION] = masks["oii_preselection"]
    frame[IN_FIR_PRESELECTION] = masks["fir_preselection"]
    frame[IN_OII_FINAL_UNGATED] = masks["oii_final_ungated"]
    frame[IN_FIR_FINAL_UNGATED] = masks["fir_final_ungated"]
    frame[SED_QUALITY] = masks["sed_quality"]
    union = masks["oii_preselection"] | masks["fir_preselection"]
    kept = frame.iloc[np.flatnonzero(union)][list(_OUTPUT_COLUMNS)]
    table = kept.reset_index(drop=True)
    if table[SOURCE_ID].duplicated().any():
        raise ContractError("per-source table has duplicate source_id")
    if int(table[OII_BIN].min()) < OUT_OF_SAMPLE:
        raise ContractError("bin id below the out-of-sample code")
    out.write_table(SOURCES_REL, table)
    out.write_json(CFK_REL, cfk)
    out.write_json(CHI2_REL, chi2_record)
    w12 = flow["w12_snr"]
    if w12 is None:
        raise ContractError("W1/W2 rates require w12_snr_min")
    out.write_json(
        W12_REL,
        {
            "oii_lum_z_base": w12["oii_lum_z_base"],
            "fir_lum_z_base": w12["fir_lum_z_base"],
        },
    )
    out.write_table(REPEAT_REL, repeats)
    return {
        "inputs": store,
        "notes": [
            "CF_k coefficients are refit on the final samples.",
            "w12_available and W1/W2 SNR come from the photometry long table.",
            "W3/W4 statuses are the photometry kind column.",
            f"fit_id={fit_id}",
        ],
    }


def _export_ukidss(inputs: Config, out, sample: dict) -> dict:
    store: dict = {}
    sources_path = _require_recorded(inputs, "sources", store)
    fits_path = _require_recorded(inputs, "fits", store)
    pairs_path = _require_recorded(inputs, "ukidss_pairs", store)
    fit_id = str(inputs.get("fit_id"))
    frame = _attach_fits(_read_sources(sources_path), fits_path, fit_id)
    thresholds, _chi2_record = _chi2_gate(frame, sample)
    pairs = pd.read_parquet(pairs_path)
    required = (
        SOURCE_ID,
        SURVEY,
        "success_x",
        "success_y",
        "av_x",
        "av_y",
        "chi2_x",
        "chi2_y",
        "log_cf_x",
        "log_cf_y",
    )
    missing = [name for name in required if name not in pairs.columns]
    if missing:
        raise ContractError(f"UKIDSS pairs missing {missing}")
    if pairs.empty:
        raise ContractError("UKIDSS pair table is empty")
    survey = pairs[SURVEY].astype(str).to_numpy()
    shared = dict(
        av_max=sample["av_max"],
        log_cf_min=sample["log_cf_min"],
        chi2_thresholds=thresholds,
    )
    pass_x = quality_pass(
        pairs["success_x"].to_numpy(dtype=bool),
        pairs["av_x"].to_numpy(dtype=float),
        pairs["chi2_x"].to_numpy(dtype=float),
        pairs["log_cf_x"].to_numpy(dtype=float),
        survey,
        **shared,
    )
    pass_y = quality_pass(
        pairs["success_y"].to_numpy(dtype=bool),
        pairs["av_y"].to_numpy(dtype=float),
        pairs["chi2_y"].to_numpy(dtype=float),
        pairs["log_cf_y"].to_numpy(dtype=float),
        survey,
        **shared,
    )
    if not bool((pass_x & pass_y).any()):
        raise ContractError("UKIDSS both-pass sample is empty")
    slim = pd.DataFrame(
        {
            SOURCE_ID: [str(SourceId.parse(str(item))) for item in pairs[SOURCE_ID]],
            "log_cf_x": pairs["log_cf_x"].to_numpy(dtype=float),
            "log_cf_y": pairs["log_cf_y"].to_numpy(dtype=float),
            "pass_x": pass_x,
            "pass_y": pass_y,
        }
    )
    out.write_table(UKIDSS_REL, slim)
    return {
        "inputs": store,
        "notes": [
            "UKIDSS passes are recomputed with the survey chi-squared gate.",
        ],
    }


def export(inputs: Config, out, cfg: Config) -> dict:
    """Write the per-source table and the sample side products.

    ``steps`` selects ``table`` and ``ukidss``. Omitting it runs both. A
    missing file raises; nothing is skipped or replaced.
    """
    sample = _sample_config(cfg)
    record: dict = {"inputs": {}, "notes": []}
    for name in _steps(inputs):
        step = _export_table if name == "table" else _export_ukidss
        piece = step(inputs, out, sample)
        record["inputs"].update(piece["inputs"])
        record["notes"].extend(piece["notes"])
    return record


def load_sources(d) -> pd.DataFrame:
    """Per-source table. Rows are the union of the two preselection samples."""
    frame = d.table(SOURCES_REL)
    missing = [name for name in PER_SOURCE_COLUMNS if name not in frame.columns]
    if missing:
        raise ContractError(f"sources table missing {missing}")
    if frame[SOURCE_ID].duplicated().any():
        raise ContractError("per-source table has duplicate source_id")
    return frame


def _number(key: str, value: float, printed: str | None) -> Number:
    return Number(key, float(value), printed, _WHERE)


def _split_printed(counts: dict) -> str:
    return f"{counts['n']:,} ({counts['sdss']:,} + {counts['desi']:,})"


def _percent(fraction: float) -> str:
    return f"{100.0 * fraction:.1f}%"


def _count_numbers(prefix: str, counts: dict, *, printed: str | None) -> list[Number]:
    return [
        _number(f"{prefix}", counts["n"], printed),
        _number(f"{prefix}_sdss", counts["sdss"], None),
        _number(f"{prefix}_desi", counts["desi"], None),
    ]


def _rate_fraction(block: dict) -> tuple[int, int, float]:
    combined = block["combined"]
    n = int(combined["n"])
    n_both = int(combined["n_both_ge"])
    if n == 0:
        raise ContractError("W1/W2 rate has an empty luminosity-redshift base")
    return n, n_both, n_both / n


def _finite_temp(values) -> np.ndarray:
    temps = np.asarray(values, dtype=float)
    temps = temps[np.isfinite(temps)]
    if temps.size == 0:
        raise ContractError("final sample has no finite dust temperature")
    return temps


def numbers(d, cfg: Config) -> list[Number]:
    """Manuscript numbers owned by the sample, read from the derived products."""
    frame = load_sources(d)
    survey = frame[SURVEY].to_numpy()
    av_max = float(cfg.get("sample.av_max"))
    out: list[Number] = []
    stages = {
        "sample.n_oii_preselection": frame[IN_OII_PRESELECTION].to_numpy(dtype=bool),
        "sample.n_oii_final": frame[IN_OII_FINAL].to_numpy(dtype=bool),
        "sample.n_fir_preselection": frame[IN_FIR_PRESELECTION].to_numpy(dtype=bool),
        "sample.n_fir_final": frame[IN_FIR_FINAL].to_numpy(dtype=bool),
    }
    for key, mask in stages.items():
        counts = count_by_survey(survey, mask)
        out.extend(_count_numbers(key, counts, printed=_split_printed(counts)))
    for view, ungated_name, final_name in (
        ("oii", IN_OII_FINAL_UNGATED, IN_OII_FINAL),
        ("fir", IN_FIR_FINAL_UNGATED, IN_FIR_FINAL),
    ):
        ungated = frame[ungated_name].to_numpy(dtype=bool)
        final = frame[final_name].to_numpy(dtype=bool)
        counts = count_by_survey(survey, ungated & ~final)
        out.extend(
            _count_numbers(
                f"sample.n_cf_floor_{view}",
                counts,
                printed=_split_printed(counts),
            )
        )
    w12 = d.json(W12_REL)
    for view, block_name in (("oii", "oii_lum_z_base"), ("fir", "fir_lum_z_base")):
        n, n_both, fraction = _rate_fraction(w12[block_name])
        out.append(_number(f"sample.w12_n_{view}", n, None))
        out.append(_number(f"sample.w12_n_both_{view}", n_both, None))
        out.append(_number(f"sample.w12_frac_{view}", fraction, _percent(fraction)))
    for view, mask_name in (("oii", IN_OII_PRESELECTION), ("fir", IN_FIR_PRESELECTION)):
        mask = frame[mask_name].to_numpy(dtype=bool)
        for band, column in (("w3", W3_STATUS), ("w4", W4_STATUS)):
            rate = censored_fraction(frame[column].to_numpy(), mask)
            if rate["fraction"] is None:
                raise ContractError(f"{view} {band} censor rate has an empty sample")
            out.append(_number(f"sample.{band}_frac_{view}", rate["fraction"], None))
    fit_ok = successful_fit_mask(
        frame[SUCCESS].to_numpy(dtype=bool),
        frame[CHI2].to_numpy(dtype=float),
        frame[NBAND].to_numpy(dtype=float),
        frame[AV_PHYSICAL].to_numpy(dtype=float),
        frame[L_DUST].to_numpy(dtype=float),
    )
    for view, mask_name in (("oii", IN_OII_PRESELECTION), ("fir", IN_FIR_PRESELECTION)):
        rate = av_exclusion_rate(
            frame[AV_PHYSICAL].to_numpy(dtype=float),
            frame[mask_name].to_numpy(dtype=bool) & fit_ok,
            av_max=av_max,
        )
        if rate["fraction"] is None:
            raise ContractError(f"{view} A_V rate has an empty sample")
        out.append(_number(f"sample.av_n_eligible_{view}", rate["n_eligible"], None))
        out.append(_number(f"sample.av_n_excluded_{view}", rate["n_excluded"], None))
        fraction = rate["fraction"]
        out.append(_number(f"sample.av_frac_{view}", fraction, _percent(fraction)))
    chi2 = d.json(CHI2_REL)["per_survey"]
    for name, record in chi2.items():
        out.append(_number(f"sample.chi2_n_{name}", record["n"], None))
        out.append(_number(f"sample.chi2_threshold_{name}", record["threshold"], None))
    oii_final = frame[IN_OII_FINAL].to_numpy(dtype=bool)
    fir_final = frame[IN_FIR_FINAL].to_numpy(dtype=bool)
    final = oii_final | fir_final
    temps = _finite_temp(frame.loc[final, DUST_TEMP].to_numpy(dtype=float))
    temp_min = float(np.min(temps))
    temp_max = float(np.max(temps))
    out.append(_number("sample.dust_temp_min", temp_min, str(int(round(temp_min)))))
    out.append(_number("sample.dust_temp_max", temp_max, str(int(round(temp_max)))))
    repeats = d.table(REPEAT_REL)
    if repeats.empty:
        raise ContractError("repeat sample is empty")
    stats = repeat_offsets(
        repeats["delta_log_l5100"].to_numpy(dtype=float),
        repeats["delta_log_cf"].to_numpy(dtype=float),
        repeats["delta_log_mbh"].to_numpy(dtype=float),
        keep=np.ones(len(repeats), dtype=bool),
    )
    if int(stats["n"]) == 0 or stats["delta_log_l5100"]["median"] is None:
        raise ContractError("repeat sample is empty")
    out.append(_number("sample.n_repeat", stats["n"], f"{int(stats['n']):,}"))
    for key, block in (
        ("sample.repeat_median_log_l5100", stats["delta_log_l5100"]),
        ("sample.repeat_median_log_cf", stats["delta_log_cf"]),
        ("sample.repeat_median_log_mbh", stats["delta_log_mbh"]),
    ):
        out.append(_number(key, block["median"], None))
    ukidss = d.table(UKIDSS_REL)
    if ukidss.empty:
        raise ContractError("UKIDSS pair table is empty")
    paired = both_pass_delta(
        ukidss["log_cf_x"].to_numpy(dtype=float),
        ukidss["log_cf_y"].to_numpy(dtype=float),
        ukidss["pass_x"].to_numpy(dtype=bool),
        ukidss["pass_y"].to_numpy(dtype=bool),
    )
    if int(paired.get("n", 0)) == 0 or "median" not in paired:
        raise ContractError("UKIDSS both-pass sample is empty")
    out.append(_number("sample.ukidss_n_candidates", len(ukidss), f"{len(ukidss):,}"))
    out.append(
        _number("sample.ukidss_n_both_pass", paired["n"], f"{int(paired['n']):,}")
    )
    out.append(
        _number(
            "sample.ukidss_delta_median",
            paired["median"],
            f"{paired['median']:+.3f}",
        )
    )
    out.append(
        _number("sample.ukidss_delta_p16", paired["p16"], f"{paired['p16']:+.3f}")
    )
    out.append(
        _number("sample.ukidss_delta_p84", paired["p84"], f"{paired['p84']:+.3f}")
    )
    ledd = 10.0 ** float(np.median(frame.loc[frame[IN_OII_FINAL], LOG_LEDD]))
    out.append(_number("sample.median_eddington_ratio_oii", ledd, f"{ledd:.2f}"))
    return out

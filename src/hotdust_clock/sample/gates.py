"""Catalog and SED masks. Every cut value is an argument.

Redshift windows are open. ``log_lbol``, ``log_mbh`` and ``log_cf`` use a
strict lower bound. ``av_physical`` uses a strict upper bound and must
already be the physical A_V. W1/W2 signal-to-noise uses ``>=`` and a NaN
fails. There is no upper bound on log CF.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd
from qsokit.errors import ContractError
from qsokit.table import SourceTable

from hotdust_clock.sample.chi2 import chi2_mask
from hotdust_clock.sample.table import (
    AV_PHYSICAL,
    CHI2,
    FIRST_RQ,
    FLAGS_COMPUTED,
    IN_HATLAS,
    IS_SDSS_DUPLICATE,
    LOG_CF,
    LOG_L3000_POSITIVE,
    LOG_LBOL,
    LOG_MBH,
    PSFMAG_OK,
    SNR_CONTI,
    SPECM_AVAILABLE,
    SPECM_COMPUTED,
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

_VIEWS = ("oii", "fir")


def _table(frame: pd.DataFrame) -> SourceTable:
    return SourceTable(frame)


def _require_all_true(table: SourceTable, column: str, *, message: str) -> None:
    if column not in table.frame.columns:
        raise ContractError(message)
    if not bool(table.bool_mask(column).all()):
        raise ContractError(message)


def _require_w12(table: SourceTable) -> None:
    _require_all_true(
        table,
        W12_COMPUTED,
        message="w12_computed must be present and true for every row",
    )
    if W12_AVAILABLE not in table.frame.columns:
        raise ContractError("missing w12_available")


def _require_flags(table: SourceTable) -> None:
    _require_all_true(
        table,
        FLAGS_COMPUTED,
        message="flags_computed must be present and true for every row",
    )
    _require_w12(table)


def w12_snr_mask(w1_snr, w2_snr, *, snr_min: float) -> np.ndarray:
    """Both bands at or above ``snr_min``. A non-finite SNR fails."""
    w1 = np.asarray(w1_snr, dtype=float)
    w2 = np.asarray(w2_snr, dtype=float)
    return (w1 >= float(snr_min)) & (w2 >= float(snr_min))


def lum_z_base_mask(
    frame: pd.DataFrame,
    *,
    view: str,
    z_lo: float,
    z_hi: float,
    lbol_min: float,
    log_mbh_min: float,
) -> np.ndarray:
    """Known survey, open redshift window, and strict luminosity and mass cuts."""
    if view not in _VIEWS:
        raise ContractError(f"unknown view {view!r}")
    table = _table(frame)
    survey = np.asarray(table.column(SURVEY))
    known = (survey == SURVEY_SDSS) | (survey == SURVEY_DESI)
    z = np.asarray(table.column(Z), dtype=float)
    lbol = np.asarray(table.column(LOG_LBOL), dtype=float)
    mbh = np.asarray(table.column(LOG_MBH), dtype=float)
    return (
        known
        & (z > float(z_lo))
        & (z < float(z_hi))
        & (lbol > float(lbol_min))
        & (mbh > float(log_mbh_min))
    )


def non_sed_mask(
    frame: pd.DataFrame,
    *,
    view: str,
    z_lo: float,
    z_hi: float,
    lbol_min: float,
    log_mbh_min: float,
    desi_snr_conti_min: float,
    w12_snr_min: float | None,
    apply_desi_duplicate_cut: bool,
) -> np.ndarray:
    """Radio, footprint, duplicate and W1/W2 cuts. No SED columns.

    FIR additionally requires the H-ATLAS footprint. SDSS requires
    ``psfmag_ok``. DESI requires a positive continuum luminosity flag and
    ``snr_conti`` strictly above ``desi_snr_conti_min``. ``w12_snr_min``
    is applied only when it is not None.
    """
    if view not in _VIEWS:
        raise ContractError(f"unknown view {view!r}")
    table = _table(frame)
    _require_flags(table)
    survey = np.asarray(table.column(SURVEY))
    sdss = survey == SURVEY_SDSS
    desi = survey == SURVEY_DESI
    z = np.asarray(table.column(Z), dtype=float)
    lbol = np.asarray(table.column(LOG_LBOL), dtype=float)
    mbh = np.asarray(table.column(LOG_MBH), dtype=float)
    z_ok = (z > float(z_lo)) & (z < float(z_hi))
    radio = table.bool_mask(FIRST_RQ) & table.bool_mask(VLASS_RQ)
    w12 = table.bool_mask(W12_AVAILABLE)
    if apply_desi_duplicate_cut:
        desi_not_duplicate = ~table.bool_mask(IS_SDSS_DUPLICATE)
    else:
        desi_not_duplicate = np.ones(len(table), dtype=bool)
    sdss_ok = (
        sdss
        & table.bool_mask(PSFMAG_OK)
        & w12
        & z_ok
        & (lbol > float(lbol_min))
        & (mbh > float(log_mbh_min))
        & radio
    )
    desi_ok = (
        desi
        & z_ok
        & (lbol > float(lbol_min))
        & (mbh > float(log_mbh_min))
        & table.bool_mask(LOG_L3000_POSITIVE)
        & (np.asarray(table.column(SNR_CONTI), dtype=float) > float(desi_snr_conti_min))
        & desi_not_duplicate
        & radio
        & w12
    )
    if view == "fir":
        footprint = table.bool_mask(IN_HATLAS)
        sdss_ok = sdss_ok & footprint
        desi_ok = desi_ok & footprint
    base = sdss_ok | desi_ok
    if w12_snr_min is None:
        return base
    missing = [name for name in (W1_SNR, W2_SNR) if name not in table.frame.columns]
    if missing:
        raise ContractError(f"w12_snr_min requires columns {missing}")
    return base & w12_snr_mask(
        table.column(W1_SNR), table.column(W2_SNR), snr_min=w12_snr_min
    )


def sed_quality_mask(
    frame: pd.DataFrame,
    *,
    av_max: float,
    chi2_thresholds: Mapping[str, float],
) -> np.ndarray:
    """Successful fit, finite ``av_physical < av_max``, and the chi-squared gate."""
    table = _table(frame)
    av = np.asarray(table.column(AV_PHYSICAL), dtype=float)
    chi2 = np.asarray(table.column(CHI2), dtype=float)
    survey = np.asarray(table.column(SURVEY))
    return (
        table.bool_mask(SUCCESS)
        & np.isfinite(av)
        & (av < float(av_max))
        & chi2_mask(chi2, survey, thresholds=chi2_thresholds)
    )


def cf_floor_mask(log_cf, *, log_cf_min: float) -> np.ndarray:
    """Finite ``log_cf`` strictly above ``log_cf_min``. No upper bound."""
    values = np.asarray(log_cf, dtype=float)
    return np.isfinite(values) & (values > float(log_cf_min))


def _require_specm(table: SourceTable) -> None:
    _require_all_true(
        table,
        SPECM_COMPUTED,
        message="oii final selection requires computed spectral coverage",
    )
    if SPECM_AVAILABLE not in table.frame.columns:
        raise ContractError("missing specm_available")


def select_mask(
    frame: pd.DataFrame,
    *,
    view: str,
    z_lo: float,
    z_hi: float,
    lbol_min: float,
    log_mbh_min: float,
    desi_snr_conti_min: float,
    w12_snr_min: float | None,
    apply_desi_duplicate_cut: bool,
    apply_sed: bool,
    final: bool,
    apply_cf_floor: bool,
    av_max: float,
    log_cf_min: float,
    chi2_thresholds: Mapping[str, float] | None,
) -> np.ndarray:
    """Preselection when ``final`` is false. The final sample applies SED quality.

    ``final=True`` requires ``apply_sed``. The [O II] final sample also
    requires spectral coverage. ``apply_cf_floor`` requires ``apply_sed``.
    """
    if view not in _VIEWS:
        raise ContractError(f"unknown view {view!r}")
    if final and not apply_sed:
        raise ContractError("final=True requires apply_sed=True")
    if apply_cf_floor and not apply_sed:
        raise ContractError("apply_cf_floor requires apply_sed=True")
    if apply_sed and chi2_thresholds is None:
        raise ContractError("SED quality requires chi2 thresholds")
    table = _table(frame)
    mask = non_sed_mask(
        frame,
        view=view,
        z_lo=z_lo,
        z_hi=z_hi,
        lbol_min=lbol_min,
        log_mbh_min=log_mbh_min,
        desi_snr_conti_min=desi_snr_conti_min,
        w12_snr_min=w12_snr_min,
        apply_desi_duplicate_cut=apply_desi_duplicate_cut,
    )
    if final and view == "oii":
        _require_specm(table)
        mask = mask & table.bool_mask(SPECM_AVAILABLE)
    if apply_sed:
        mask = mask & sed_quality_mask(
            frame, av_max=av_max, chi2_thresholds=chi2_thresholds
        )
    if apply_cf_floor:
        mask = mask & cf_floor_mask(table.column(LOG_CF), log_cf_min=log_cf_min)
    return mask

"""Radio, footprint and SDSS-duplicate flags.

SDSS ``first_rq`` is left as it arrived (the catalog matched flag). DESI
``first_rq`` is a spatial FIRST match. VLASS runs on both surveys. A DESI
row is a duplicate when an SDSS reference coordinate lies strictly inside
the match radius. SDSS rows are never duplicates. ``flags_computed`` is set
true only by these functions.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from qsokit.catalogs.desi import sdss_duplicate_mask
from qsokit.catalogs.radio import apply_first_rq_filter, apply_vlass_rq_filter
from qsokit.errors import ContractError
from qsokit.fir.footprint import contains
from qsokit.table import SourceTable

from hotdust_clock.sample.table import (
    DEC,
    FIRST_RQ,
    FLAGS_COMPUTED,
    IN_HATLAS,
    IS_SDSS_DUPLICATE,
    RA,
    SURVEY,
    SURVEY_DESI,
    SURVEY_SDSS,
    VLASS_RQ,
)


def _as_bool(values, *, name: str) -> np.ndarray:
    arr = np.asanyarray(values)
    if arr.dtype.kind != "b":
        raise ContractError(f"{name} must be bool; got {arr.dtype}")
    return np.asarray(arr, dtype=bool)


def duplicate_mask(
    desi_ra,
    desi_dec,
    sdss_ra,
    sdss_dec,
    *,
    radius_arcsec: float,
) -> np.ndarray:
    """True when the nearest SDSS coordinate is strictly inside the radius."""
    return sdss_duplicate_mask(
        desi_ra,
        desi_dec,
        sdss_ra,
        sdss_dec,
        radius_arcsec=radius_arcsec,
    )


def _hatlas(
    ra,
    dec,
    *,
    in_hatlas: np.ndarray | None,
    hatlas_maps: list[Path] | None,
    stamp_arcmin: float | None,
    nan_max_frac: float | None,
    zero_max_frac: float | None,
    n_proc: int,
) -> np.ndarray:
    if in_hatlas is not None and hatlas_maps is not None:
        raise ContractError("pass hatlas_maps or in_hatlas, not both")
    if in_hatlas is not None:
        return _as_bool(in_hatlas, name="in_hatlas")
    if not hatlas_maps:
        raise ContractError("in_hatlas requires maps or a boolean array")
    if stamp_arcmin is None or nan_max_frac is None or zero_max_frac is None:
        raise ContractError(
            "H-ATLAS maps require stamp_arcmin, nan_max_frac, zero_max_frac"
        )
    return _as_bool(
        contains(
            ra,
            dec,
            maps=hatlas_maps,
            stamp_arcmin=stamp_arcmin,
            nan_max_frac=nan_max_frac,
            zero_max_frac=zero_max_frac,
            n_proc=n_proc,
        ),
        name="in_hatlas",
    )


def compute_quality_flags(
    frame: pd.DataFrame,
    *,
    sdss_ref_ra,
    sdss_ref_dec,
    duplicate_radius_arcsec: float,
    first_catalog: Path | None,
    first_radius_arcsec: float,
    vlass_catalog: Path | None,
    vlass_radius_arcsec: float,
    vlass_snr_min: float,
    in_hatlas: np.ndarray | None,
    hatlas_maps: list[Path] | None,
    stamp_arcmin: float | None,
    nan_max_frac: float | None,
    zero_max_frac: float | None,
    n_proc: int,
) -> pd.DataFrame:
    """Overwrite radio, footprint and duplicate columns and mark them computed.

    DESI FIRST and VLASS read the catalog paths. Pass ``in_hatlas`` to skip
    the map test. ``first_catalog`` is read only when the table has DESI rows.
    """
    table = SourceTable(frame)
    n = len(table)
    survey = np.asarray(table.column(SURVEY))
    sdss = survey == SURVEY_SDSS
    desi = survey == SURVEY_DESI
    if not bool((sdss | desi).all()):
        raise ContractError("quality flags require survey in {sdss, desi}")
    ra = np.asarray(table.column(RA), dtype=float)
    dec = np.asarray(table.column(DEC), dtype=float)
    ref_ra = np.asarray(sdss_ref_ra, dtype=float)
    ref_dec = np.asarray(sdss_ref_dec, dtype=float)
    if ref_ra.shape != ref_dec.shape or ref_ra.ndim != 1:
        raise ContractError("sdss_ref_ra/dec must be 1-d and the same length")
    first = np.array(table.bool_mask(FIRST_RQ), dtype=bool, copy=True)
    if desi.any():
        if first_catalog is None:
            raise ContractError("DESI rows require a FIRST catalog")
        first[desi] = apply_first_rq_filter(
            ra[desi],
            dec[desi],
            catalog_path=Path(first_catalog),
            radius_arcsec=first_radius_arcsec,
        )
    if vlass_catalog is None:
        raise ContractError("VLASS catalog is required")
    vlass = apply_vlass_rq_filter(
        ra,
        dec,
        catalog_path=Path(vlass_catalog),
        radius_arcsec=vlass_radius_arcsec,
        snr_min=vlass_snr_min,
    )
    dup = np.zeros(n, dtype=bool)
    if desi.any():
        dup[desi] = duplicate_mask(
            ra[desi], dec[desi], ref_ra, ref_dec, radius_arcsec=duplicate_radius_arcsec
        )
    hatlas = _hatlas(
        ra,
        dec,
        in_hatlas=in_hatlas,
        hatlas_maps=hatlas_maps,
        stamp_arcmin=stamp_arcmin,
        nan_max_frac=nan_max_frac,
        zero_max_frac=zero_max_frac,
        n_proc=n_proc,
    )
    if hatlas.shape != (n,):
        raise ContractError("in_hatlas length does not match the table")
    out = table.assign(
        **{
            FIRST_RQ: first,
            VLASS_RQ: vlass,
            IS_SDSS_DUPLICATE: dup,
            IN_HATLAS: hatlas,
            FLAGS_COMPUTED: np.ones(n, dtype=bool),
        }
    )
    if list(out.id_strings()) != list(table.id_strings()):
        raise ContractError("quality flags changed source_id order")
    return out.frame

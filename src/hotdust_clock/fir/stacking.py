"""H-ATLAS image stacking of one hot-dust bin in one band."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from qsokit.fir.estimators import (
    bin_draw_seed,
    member_draw_rows,
    shared_bootstrap_draws,
    stack_image,
)
from qsokit.fir.stacking import (
    BAND_INFO,
    apply_gama_spire_to_dr2,
    bootstrap_flux,
    collect_stamps,
    load_map,
    measure_flux,
    stamp_size_pix,
)

HATLAS_FIELD_ORDER = ("GAMA9_DR1", "GAMA12_DR1", "GAMA15_DR1", "NGP_DR2")

PHOTOMETRY_COLUMNS = (
    "bin",
    "band",
    "n_used",
    "flux_mJy",
    "err_mJy",
    "err_map_mJy",
    "err_bootstrap_mJy",
    "method",
)


@dataclass(frozen=True)
class StackPhotometry:
    """One stacked flux density, its map error and its bootstrap error."""

    bin: int
    band: str
    n_used: int
    flux_mJy: float
    err_mJy: float
    err_map_mJy: float
    err_bootstrap_mJy: float
    method: str

    def as_row(self) -> dict:
        return asdict(self)


def stack_bin(
    band: str,
    ra,
    dec,
    weights,
    w_bol,
    data,
    wcs,
    *,
    bin_index: int,
    stamp_arcmin: float,
    blank_max_frac: float,
    estimator: str,
    n_bootstrap: int,
    psf_path: str | Path | None = None,
) -> tuple[StackPhotometry, np.ndarray, np.ndarray]:
    """Stack the cutouts of one bin and measure the stacked flux density.

    Returns the photometry row, the indices of the members that entered the
    stack and the stacked image. ``w_bol`` holds the bolometric flux of every
    member, which the median-of-ratios estimator needs.
    """
    if estimator not in ("A", "B"):
        raise ValueError(f"stack estimator must be A or B, got {estimator!r}")
    if BAND_INFO[band]["kind"] == "spire" and psf_path is None:
        raise ValueError(f"{band} stacking needs the SPIRE PSF")
    ra = np.asarray(ra, dtype=float)
    dec = np.asarray(dec, dtype=float)
    weights = np.asarray(weights, dtype=float)
    w_bol = np.asarray(w_bol, dtype=float)
    if not (ra.size == dec.size == weights.size == w_bol.size):
        raise ValueError("coordinates and weights disagree")
    size = stamp_size_pix(band, stamp_arcmin=stamp_arcmin)
    stamps, used = collect_stamps(
        ra,
        dec,
        data,
        wcs,
        size,
        nan_max_frac=blank_max_frac,
        zero_max_frac=blank_max_frac,
    )
    if used.size == 0:
        raise ValueError(f"bin {bin_index} {band}: no usable cutouts")
    stacked = stack_image(stamps, estimator, w_bol=w_bol[used])
    phot = measure_flux(stacked, band, psf_path=psf_path)
    flux_jy = float(phot["flux"])
    err_jy = float(phot["flux_err"])

    draws = shared_bootstrap_draws(int(ra.size), n_bootstrap, bin_draw_seed(bin_index))
    rows = member_draw_rows(draws, used, n_members=int(ra.size))
    boot_err_jy, _ = bootstrap_flux(
        stamps,
        weights[used],
        band,
        n_boot=n_bootstrap,
        draws=rows,
        estimator=estimator,
        w_bol=w_bol[used],
        psf_path=None if psf_path is None else Path(psf_path),
    )
    scale = 1e3
    row = StackPhotometry(
        bin=int(bin_index),
        band=band,
        n_used=int(used.size),
        flux_mJy=flux_jy * scale if np.isfinite(flux_jy) else np.nan,
        err_mJy=boot_err_jy * scale if np.isfinite(boot_err_jy) else np.nan,
        err_map_mJy=err_jy * scale if np.isfinite(err_jy) else np.nan,
        err_bootstrap_mJy=(boot_err_jy * scale if np.isfinite(boot_err_jy) else np.nan),
        method=str(phot.get("method", "")),
    )
    return row, used, stacked


def load_hatlas_maps(
    root: str | Path,
    band: str,
    *,
    gama_spire_to_dr2: bool,
    fields=HATLAS_FIELD_ORDER,
) -> list[tuple]:
    """Load existing H-ATLAS maps in the caller's field order.

    The default order is GAMA9, GAMA12, GAMA15, then NGP. Missing maps are
    skipped. GAMA DR1 SPIRE data are scaled to DR2 in memory when requested;
    input FITS files are never modified.
    """
    root = Path(root)
    suffix = band.removesuffix("um")
    loaded = []
    for field in fields:
        path = root / f"HATLAS_{field}_BACKSUB{suffix}.FITS"
        data, wcs = load_map(path)
        if data is None:
            continue
        data = apply_gama_spire_to_dr2(
            data, path, band, gama_spire_to_dr2=gama_spire_to_dr2
        )
        loaded.append((data, wcs))
    if not loaded:
        raise FileNotFoundError(f"no H-ATLAS {band} maps under {root}")
    return loaded


def stack_bin_fields(
    maps,
    band: str,
    ra,
    dec,
    weights,
    w_bol,
    *,
    bin_index: int,
    stamp_arcmin: float,
    blank_max_frac: float,
    estimator: str,
    n_bootstrap: int,
    psf_path: str | Path | None = None,
) -> tuple[StackPhotometry, np.ndarray, np.ndarray]:
    """Stack one bin from an ordered sequence of H-ATLAS field maps.

    Each source belongs to the first map that yields a usable cutout, so a
    source covered by multiple fields enters only once. The returned member
    indices follow field order, then input order within each field. A single
    map delegates directly to :func:`stack_bin` and is bit-identical to it.
    """
    maps = list(maps)
    if not maps:
        raise ValueError("at least one H-ATLAS map is required")
    if len(maps) == 1:
        data, wcs = maps[0]
        return stack_bin(
            band,
            ra,
            dec,
            weights,
            w_bol,
            data,
            wcs,
            bin_index=bin_index,
            stamp_arcmin=stamp_arcmin,
            blank_max_frac=blank_max_frac,
            estimator=estimator,
            n_bootstrap=n_bootstrap,
            psf_path=psf_path,
        )
    if estimator not in ("A", "B"):
        raise ValueError(f"stack estimator must be A or B, got {estimator!r}")
    if BAND_INFO[band]["kind"] == "spire" and psf_path is None:
        raise ValueError(f"{band} stacking needs the SPIRE PSF")
    ra = np.asarray(ra, dtype=float)
    dec = np.asarray(dec, dtype=float)
    weights = np.asarray(weights, dtype=float)
    w_bol = np.asarray(w_bol, dtype=float)
    if not (ra.size == dec.size == weights.size == w_bol.size):
        raise ValueError("coordinates and weights disagree")
    size = stamp_size_pix(band, stamp_arcmin=stamp_arcmin)
    taken = np.zeros(ra.size, dtype=bool)
    stamps_parts, used_parts = [], []
    for data, wcs in maps:
        leftover = ~taken
        if not leftover.any():
            break
        stamps, used_local = collect_stamps(
            ra[leftover],
            dec[leftover],
            data,
            wcs,
            size,
            nan_max_frac=blank_max_frac,
            zero_max_frac=blank_max_frac,
        )
        if used_local.size == 0:
            continue
        used = np.flatnonzero(leftover)[used_local]
        taken[used] = True
        stamps_parts.append(stamps)
        used_parts.append(used)
    if not stamps_parts:
        raise ValueError(f"bin {bin_index} {band}: no usable cutouts")
    stamps = np.concatenate(stamps_parts)
    used = np.concatenate(used_parts)
    stacked = stack_image(stamps, estimator, w_bol=w_bol[used])
    phot = measure_flux(stacked, band, psf_path=psf_path)
    flux_jy = float(phot["flux"])
    err_jy = float(phot["flux_err"])
    draws = shared_bootstrap_draws(ra.size, n_bootstrap, bin_draw_seed(bin_index))
    rows = member_draw_rows(draws, used, n_members=ra.size)
    boot_err_jy, _ = bootstrap_flux(
        stamps,
        weights[used],
        band,
        n_boot=n_bootstrap,
        draws=rows,
        estimator=estimator,
        w_bol=w_bol[used],
        psf_path=None if psf_path is None else Path(psf_path),
    )
    scale = 1e3
    row = StackPhotometry(
        bin=int(bin_index),
        band=band,
        n_used=int(used.size),
        flux_mJy=flux_jy * scale if np.isfinite(flux_jy) else np.nan,
        err_mJy=boot_err_jy * scale if np.isfinite(boot_err_jy) else np.nan,
        err_map_mJy=err_jy * scale if np.isfinite(err_jy) else np.nan,
        err_bootstrap_mJy=(boot_err_jy * scale if np.isfinite(boot_err_jy) else np.nan),
        method=str(phot.get("method", "")),
    )
    return row, used, stacked

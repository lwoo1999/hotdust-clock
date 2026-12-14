"""Equal-count bins on a masked subset, then the per-bin median log CF.

Ranking goes through ``qsokit.binning.bin_equal_n``. The mask is required:
bins are assigned only on the rows that already belong to the sample.
``n_bins`` is always an argument.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from qsokit.binning import bin_equal_n
from qsokit.errors import ContractError
from qsokit.table import SourceTable

from hotdust_clock.sample.table import LOG_CF_K_FIR, LOG_CF_K_OII, OUT_OF_SAMPLE, Z


def assign_equal_n(
    frame: pd.DataFrame,
    *,
    mask: np.ndarray,
    key: str,
    n_bins: int,
) -> np.ndarray:
    """Assign ``0 .. n_bins-1`` on ``mask``, ranked by ``key``.

    Rows outside ``mask`` are ``OUT_OF_SAMPLE``. Occupied bins differ in size
    by at most one. ``mask`` is positional on ``frame`` and must be boolean.
    """
    table = SourceTable(frame)
    return bin_equal_n(table, mask=np.asarray(mask), key=key, n_bins=n_bins)


def assign_oii(
    frame: pd.DataFrame,
    *,
    mask: np.ndarray,
    n_bins: int,
) -> np.ndarray:
    """Equal-count bins of the [O II] sample, ranked by ``log_cf_k_oii``."""
    return assign_equal_n(frame, mask=mask, key=LOG_CF_K_OII, n_bins=n_bins)


def assign_fir_main8(
    frame: pd.DataFrame,
    *,
    mask: np.ndarray,
    n_bins: int,
) -> np.ndarray:
    """Equal-count bins of the FIR sample, ranked by ``log_cf_k_fir``."""
    return assign_equal_n(frame, mask=mask, key=LOG_CF_K_FIR, n_bins=n_bins)


def _bool_mask(mask: np.ndarray, n: int, *, name: str) -> np.ndarray:
    mask = np.asarray(mask)
    if mask.shape != (n,) or mask.dtype != bool:
        raise ContractError(f"{name} must be a bool mask aligned to the table")
    return mask


def assign_fir_zmatch(
    frame: pd.DataFrame,
    *,
    in_fir: np.ndarray,
    z_lo: float,
    z_hi: float,
    n_bins: int,
) -> np.ndarray:
    """Equal-count ``log_cf_k_fir`` bins of the FIR rows with ``z_lo < z < z_hi``.

    The redshift window is open. Ranking uses the residual already fit on the
    full FIR sample. Rows outside the window are ``OUT_OF_SAMPLE``.
    """
    if int(n_bins) < 1:
        raise ContractError(f"zmatch n_bins must be >= 1, got {n_bins!r}")
    table = SourceTable(frame)
    mask = _bool_mask(in_fir, len(table), name="in_fir")
    z = np.asarray(table.column(Z), dtype=float)
    subset = mask & (z > float(z_lo)) & (z < float(z_hi))
    return bin_equal_n(table, mask=subset, key=LOG_CF_K_FIR, n_bins=int(n_bins))


def assign_fir_zsplit(
    frame: pd.DataFrame,
    *,
    in_fir: np.ndarray,
    n_per_half: int,
) -> np.ndarray:
    """Split the FIR sample at its median redshift, then bin each half.

    Rows at or below the median occupy bins ``0 .. n_per_half-1``. Rows above
    the median occupy bins ``n_per_half .. 2*n_per_half-1``. Each half is
    ranked by ``log_cf_k_fir``.
    """
    if int(n_per_half) < 1:
        raise ContractError(f"n_per_half must be >= 1, got {n_per_half!r}")
    table = SourceTable(frame)
    mask = _bool_mask(in_fir, len(table), name="in_fir")
    n_per_half = int(n_per_half)
    idx = np.flatnonzero(mask)
    out = np.full(len(table), OUT_OF_SAMPLE, dtype=np.int32)
    if idx.size == 0:
        return out
    z = np.asarray(table.column(Z)[idx], dtype=float)
    z_med = float(np.median(z))
    low = np.zeros(len(table), dtype=bool)
    high = np.zeros(len(table), dtype=bool)
    low[idx[z <= z_med]] = True
    high[idx[z > z_med]] = True
    bins_low = bin_equal_n(table, mask=low, key=LOG_CF_K_FIR, n_bins=n_per_half)
    bins_high = bin_equal_n(table, mask=high, key=LOG_CF_K_FIR, n_bins=n_per_half)
    out[low] = bins_low[low]
    out[high] = bins_high[high] + n_per_half
    return out


def bin_log_cf_median(
    log_cf: np.ndarray,
    bin_id: np.ndarray,
    *,
    n_bins: int,
) -> np.ndarray:
    """Median physical log CF of each bin.

    Only rows with ``bin_id == i`` enter bin ``i``. Empty bins and bins whose
    log CF values are all non-finite are NaN. ``n_bins`` is required.
    """
    if int(n_bins) < 1:
        raise ContractError(f"n_bins must be >= 1, got {n_bins!r}")
    values = np.asarray(log_cf, dtype=float)
    labels = np.asarray(bin_id)
    if values.shape != labels.shape:
        raise ContractError(
            f"log_cf shape {values.shape} does not match bin_id shape {labels.shape}"
        )
    n_bins = int(n_bins)
    out = np.empty(n_bins, dtype=float)
    for i in range(n_bins):
        members = values[labels == i]
        if members.size == 0:
            out[i] = np.nan
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            out[i] = float(np.nanmedian(members))
    return out

"""Per-bin FIR star-formation sequences from the fitted dust luminosities."""

from __future__ import annotations

import numpy as np
from qsokit.constants import LSUN_TO_ERGS, SFR_IR_CAL

from hotdust_clock.attenuation import Sequence
from hotdust_clock.fir.mbb import MbbRow
from hotdust_clock.sample.bins import bin_log_cf_median
from hotdust_clock.sample.table import LOG_CF

SFR_PER_LSUN = SFR_IR_CAL * LSUN_TO_ERGS


def sequence_from_fit(rows: list[MbbRow], log_cf) -> Sequence:
    """SFR from L_IR with the 16th-84th percentile errors of the fit.

    ``log_cf`` is the per-bin representative covering factor, which is the
    median of the member values and is supplied by the sample layer. The
    errors are the half-widths of the Monte Carlo draws about their median,
    as the fitted product defines them, so they are not offsets from
    ``sfr`` itself.
    """
    log_cf = np.asarray(log_cf, dtype=float)
    if log_cf.size != len(rows):
        raise ValueError(f"{log_cf.size} covering factors for {len(rows)} bins")
    lir = np.array([r.lir for r in rows], dtype=float)
    lo = np.array([r.lir_err_lo for r in rows], dtype=float)
    hi = np.array([r.lir_err_hi for r in rows], dtype=float)
    return Sequence(
        log_cf=log_cf,
        sfr=SFR_PER_LSUN * lir,
        lo=SFR_PER_LSUN * lo,
        hi=SFR_PER_LSUN * hi,
    )


def bin_coordinates(table, *, bin_column: str, n_bins: int):
    """Median physical log CF of each bin, the horizontal coordinate.

    ``table`` is the per-source table; ``bin_column`` one of its bin columns.
    """
    log_cf = np.asarray(table[LOG_CF], dtype=float)
    labels = np.asarray(table[bin_column])
    return bin_log_cf_median(log_cf, labels, n_bins=n_bins)


def log_sfr_ratio(seq: Sequence) -> float:
    """log10 of the last-to-first SFR ratio, the size of the decline."""
    return float(np.log10(seq.sfr[-1] / seq.sfr[0]))

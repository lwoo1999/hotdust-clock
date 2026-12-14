"""Redshift normalisation of the FIR sequence: one vertical shift."""

from __future__ import annotations

import numpy as np

from hotdust_clock.attenuation import Sequence
from hotdust_clock.fir.mbb import MbbRow


def whole_sample_offset(full: MbbRow, low_z: MbbRow) -> float:
    """log10 SFR(low-z aggregate) - log10 SFR(full aggregate).

    Two single-bin aggregates, no covering-factor subdivision. Negative means
    the full sample is brighter, so the full sequence moves down.
    """
    if not (full.lir > 0 and low_z.lir > 0):
        raise ValueError("aggregate luminosities must be positive")
    return float(np.log10(low_z.lir) - np.log10(full.lir))


def offset_draws(
    full_lir: np.ndarray, low_z_lir: np.ndarray, *, n_draws: int, seed: int
) -> np.ndarray:
    """Monte Carlo distribution of the offset from the two aggregate draws.

    The two sets are combined as independent, an approximation: the low-z
    aggregate is a subset of the full one, so their errors are correlated.
    """
    full = np.asarray(full_lir, dtype=float)
    low = np.asarray(low_z_lir, dtype=float)
    full = full[np.isfinite(full) & (full > 0)]
    low = low[np.isfinite(low) & (low > 0)]
    if full.size == 0 or low.size == 0:
        return np.empty(0)
    take = min(full.size, low.size, int(n_draws))
    rng = np.random.default_rng(seed)
    return np.log10(rng.choice(low, take)) - np.log10(rng.choice(full, take))


def offset_interval(draws: np.ndarray) -> tuple[float, float, float]:
    """16th, 50th and 84th percentiles of the offset draws."""
    values = np.asarray(draws, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return (np.nan, np.nan, np.nan)
    p16, p50, p84 = np.percentile(values, [16, 50, 84])
    return (float(p16), float(p50), float(p84))


def shift_sequence(seq: Sequence, delta_log_sfr: float) -> Sequence:
    """Move a sequence vertically by ``delta_log_sfr``, errors scaled alike."""
    factor = 10.0 ** float(delta_log_sfr)
    return Sequence(
        log_cf=np.asarray(seq.log_cf, dtype=float),
        sfr=np.asarray(seq.sfr, dtype=float) * factor,
        lo=np.asarray(seq.lo, dtype=float) * factor,
        hi=np.asarray(seq.hi, dtype=float) * factor,
    )

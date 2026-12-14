"""Per-bin source membership and luminosity summaries."""

from __future__ import annotations

import numpy as np

from hotdust_clock.sample.bins import bin_log_cf_median
from hotdust_clock.sample.table import (
    LOG_CF,
    LOG_L3000,
    OII_BIN,
    OUT_OF_SAMPLE,
    SOURCE_ID,
)


def bin_records(frame, *, n_bins):
    """Summarize identified optical members, with mean and median CF coordinates."""
    if frame[SOURCE_ID].duplicated().any():
        raise ValueError("source identifiers must be unique")
    labels = frame[OII_BIN].to_numpy()
    if np.any((labels < OUT_OF_SAMPLE) | (labels >= n_bins)):
        raise ValueError("invalid optical bin labels")
    log_cf = frame[LOG_CF].to_numpy(dtype=float)
    medians = bin_log_cf_median(log_cf, labels, n_bins=n_bins)
    result = []
    for i in range(n_bins):
        selected = frame.loc[labels == i]
        if selected.empty:
            raise ValueError(f"empty optical bin {i}")
        luminosity = np.power(10.0, selected[LOG_L3000].to_numpy(dtype=float))
        luminosity = luminosity[np.isfinite(luminosity) & (luminosity > 0)]
        if not luminosity.size:
            raise ValueError(f"bin {i} has no finite luminosities")
        result.append(
            {
                "source_ids": selected[SOURCE_ID].tolist(),
                "n": len(selected),
                "mean_log_cf": float(np.nanmean(log_cf[labels == i])),
                "median_log_cf": medians[i],
                "l3000": float(np.median(luminosity)),
            }
        )
    return result

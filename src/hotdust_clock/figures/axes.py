"""Axis limits from the plotted data and error bars."""

from __future__ import annotations

import numpy as np


def padded_lim(values, *, pad: float = 0.08, log: bool = False, reverse: bool = False):
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if log:
        v = v[v > 0]
    if v.size == 0:
        raise ValueError("no finite values for axis limits")
    lo, hi = float(np.min(v)), float(np.max(v))
    if log:
        span = max(float(np.log10(hi) - np.log10(lo)), 0.15)
        lo = 10 ** (np.log10(lo) - pad * span)
        hi = 10 ** (np.log10(hi) + pad * span)
    else:
        span = hi - lo
        if span <= 0:
            span = max(abs(hi), 0.05)
        lo -= pad * span
        hi += pad * span
    if reverse:
        return hi, lo
    return lo, hi

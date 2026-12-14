"""Per-survey one-sided MAD gate on chi-squared.

On the estimation rows, ``x = log10(chi2)``, ``center`` is the median of
``x`` and ``sigma = mad_scale * median(|x - center|)``. A row is kept when
``chi2`` is finite and ``chi2 < 10 ** (center + k * sigma)``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from qsokit.errors import ContractError


@dataclass(frozen=True)
class SurveyMad:
    """Frozen one-sided cut for one survey."""

    n: int
    center: float
    sigma_mad: float
    k: float
    mad_scale: float
    threshold: float


def estimate_survey_mad(chi2, *, k: float, mad_scale: float) -> SurveyMad:
    """Estimate the cut on finite, strictly positive chi-squared values.

    ``chi2`` is already restricted to one survey and to the rows that enter
    the estimate (successful fits, before the chi-squared, A_V and CF cuts).
    """
    values = np.asarray(chi2, dtype=float)
    x = np.log10(values[np.isfinite(values) & (values > 0)])
    if x.size == 0:
        raise ContractError("chi2 MAD estimation domain is empty")
    if not np.isfinite(k) or not np.isfinite(mad_scale) or mad_scale <= 0:
        raise ContractError("chi2 MAD k and mad_scale must be finite and mad_scale > 0")
    center = float(np.median(x))
    sigma = float(mad_scale * np.median(np.abs(x - center)))
    threshold = float(10.0 ** (center + float(k) * sigma))
    return SurveyMad(
        n=int(x.size),
        center=center,
        sigma_mad=sigma,
        k=float(k),
        mad_scale=float(mad_scale),
        threshold=threshold,
    )


def chi2_mask(
    chi2,
    survey,
    *,
    thresholds: Mapping[str, float],
) -> np.ndarray:
    """Finite chi-squared strictly below the survey threshold.

    Every row must carry a survey name present in ``thresholds``.
    """
    if not thresholds:
        raise ContractError("chi2 gate has no survey thresholds")
    values = np.asarray(chi2, dtype=float)
    labels = np.asarray(survey)
    if values.shape != labels.shape:
        raise ContractError(
            f"chi2 shape {values.shape} does not match survey shape {labels.shape}"
        )
    known = np.zeros(values.shape, dtype=bool)
    below = np.zeros(values.shape, dtype=bool)
    for name, threshold in thresholds.items():
        selected = labels == name
        known |= selected
        below |= selected & (values < float(threshold))
    if (~known).any():
        bad = sorted({str(item) for item in labels[~known]})
        raise ContractError(f"chi2 gate: unknown survey labels {bad}")
    return np.isfinite(values) & below

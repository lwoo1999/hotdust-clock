"""Refit the FIR SED with one or two WISE bands removed."""

from __future__ import annotations

import numpy as np

from hotdust_clock.fir.bands import BAND_INDEX
from hotdust_clock.fir.mbb import CampaignFit, MbbRow, fit_campaign


def omit_band_fit(
    phot_rows: list[dict],
    wise_bands,
    pacs_samples,
    n_source,
    bands: tuple[str, ...],
    **fit_kwargs,
) -> CampaignFit:
    """Fit with ``bands`` dropped from the photometry.

    The masked bands are removed through a NaN flux, so the shared band-validity
    rule drops them from the fit exactly as a missing measurement would.
    """
    unknown = set(bands) - set(BAND_INDEX)
    if unknown:
        raise ValueError(f"unknown bands {sorted(unknown)}")
    return fit_campaign(
        phot_rows,
        wise_bands,
        pacs_samples,
        n_source,
        mask_bands=tuple(bands),
        **fit_kwargs,
    )


def fractional_change(rows: list[MbbRow], reference: list[MbbRow]) -> np.ndarray:
    """Per-bin fractional change of the cold-dust luminosity."""
    if len(rows) != len(reference):
        raise ValueError("the two fits cover different bin counts")
    out = np.empty(len(rows))
    for i, (row, ref) in enumerate(zip(rows, reference, strict=True)):
        if not (row.lir > 0 and ref.lir > 0):
            out[i] = np.nan
            continue
        out[i] = row.lir / ref.lir - 1.0
    return out


def max_absolute_change(rows: list[MbbRow], reference: list[MbbRow]) -> float:
    """Largest absolute fractional change over the bins."""
    return float(np.nanmax(np.abs(fractional_change(rows, reference))))

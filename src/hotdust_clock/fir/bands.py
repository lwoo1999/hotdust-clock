"""Nine-band photometry tables and per-band member samples for the FIR stacks."""

from __future__ import annotations

import csv
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from qsokit.fir.mbb import BAND_NAMES_9
from qsokit.fir.stacking import photometry_err_mjy

BAND_INDEX = {name: i for i, name in enumerate(BAND_NAMES_9)}
HATLAS_BANDS = ("100um", "160um", "250um", "350um", "500um")
WISE_BANDS = ("W1", "W2", "W3", "W4")
N_BANDS = len(BAND_NAMES_9)


@dataclass(frozen=True)
class BandSample:
    """Members used by one band of one bin: their redshifts and stack weights."""

    z: np.ndarray
    weight: np.ndarray


def read_photometry_csv(path: str | Path) -> list[dict]:
    with Path(path).open(newline="") as fh:
        return list(csv.DictReader(fh))


def bin_flux_err(rows: list[dict], bin_id: int) -> tuple[np.ndarray, np.ndarray]:
    """H-ATLAS flux densities and bootstrap errors of one bin, in mJy.

    Positions of bands that are absent from ``rows`` stay NaN so that the
    fitter masks them.
    """
    flux = np.full(N_BANDS, np.nan)
    err = np.full(N_BANDS, np.nan)
    for row in rows:
        if int(row["bin"]) != int(bin_id):
            continue
        j = BAND_INDEX.get(row["band"])
        if j is None:
            continue
        flux[j] = float(row["flux_mJy"])
        err[j] = photometry_err_mjy(row)
    return flux, err


def read_band_members(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """SourceIds and weights of the members a band actually stacked."""
    frame = pd.read_parquet(path, columns=["source_id", "weight"])
    return frame["source_id"].to_numpy(dtype=object), frame["weight"].to_numpy(float)


def band_sample(source_ids, weights, z_by_source: Mapping[str, float]) -> BandSample:
    """Redshifts of the given members, dropped when z or the weight is unusable."""
    z = np.array([float(z_by_source[str(s)]) for s in source_ids], dtype=float)
    w = np.asarray(weights, dtype=float)
    ok = np.isfinite(z) & np.isfinite(w) & (w > 0)
    return BandSample(z=z[ok], weight=w[ok])


def bin_member_sample(
    source_ids, z_by_source: Mapping[str, float], *, log_lbol
) -> BandSample:
    """All members of a bin with their inverse-bolometric weights.

    Used by the SED model curves of one bin, which are reduced over every bin
    member rather than over the members of one band.
    """
    z = np.array([float(z_by_source[str(s)]) for s in source_ids], dtype=float)
    w = np.power(10.0, -np.asarray(log_lbol, dtype=float))
    ok = np.isfinite(z) & np.isfinite(w) & (w > 0)
    return BandSample(z=z[ok], weight=w[ok])

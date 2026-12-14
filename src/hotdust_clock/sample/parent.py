"""Wide parent: concatenate the survey loaders, then apply an open window.

The window keeps finite coordinates, redshift and log bolometric luminosity,
with ``z_lo < z < z_hi`` and ``log_lbol > log_lbol_min``. It does not apply
SED, covering-factor, A_V, chi-squared, radio, footprint or W1/W2 cuts.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from qsokit.catalogs.desi import load_desi_parent as _load_desi_parent
from qsokit.catalogs.sdss import load_sdss_parent as _load_sdss_parent
from qsokit.errors import ContractError
from qsokit.ids import SourceId
from qsokit.table import SourceTable

from hotdust_clock.sample.table import (
    DEC,
    LOG_LBOL,
    RA,
    SURVEY,
    SURVEY_DESI,
    SURVEY_SDSS,
    Z,
)


def load_sdss_parent(lyke_path: Path, ws22_path: Path) -> pd.DataFrame:
    """SDSS parent from the Lyke catalog and the Wu & Shen property table."""
    return _load_sdss_parent(Path(lyke_path), Path(ws22_path)).frame


def load_desi_parent(jk_path: Path, *, log_l3000_min: float) -> pd.DataFrame:
    """DESI parent. ``log_l3000_positive`` uses a strict comparison."""
    return _load_desi_parent(Path(jk_path), log_l3000_min=log_l3000_min).frame


def concat_parents(sdss: pd.DataFrame, desi: pd.DataFrame) -> pd.DataFrame:
    """Stack the two survey tables. Identifiers must match the survey column."""
    for frame, expected in ((sdss, SURVEY_SDSS), (desi, SURVEY_DESI)):
        if len(frame) == 0:
            continue
        surveys = {SourceId.parse(str(s)).survey for s in frame["source_id"]}
        if surveys != {expected}:
            raise ContractError(
                f"{expected} table contains other surveys: {sorted(surveys)}"
            )
        column = set(frame[SURVEY].astype(str))
        if column != {expected}:
            raise ContractError(f"{expected} survey column is {sorted(column)}")
    cols = list(dict.fromkeys([*sdss.columns, *desi.columns]))
    stacked = pd.concat(
        [sdss.reindex(columns=cols), desi.reindex(columns=cols)],
        ignore_index=True,
    )
    return SourceTable(stacked).frame


def wide_parent_mask(
    frame: pd.DataFrame,
    *,
    z_lo: float,
    z_hi: float,
    log_lbol_min: float,
) -> np.ndarray:
    """Open redshift window and a strict bolometric-luminosity floor."""
    ra = np.asarray(frame[RA], dtype=float)
    dec = np.asarray(frame[DEC], dtype=float)
    z = np.asarray(frame[Z], dtype=float)
    log_lbol = np.asarray(frame[LOG_LBOL], dtype=float)
    finite = np.isfinite(ra) & np.isfinite(dec) & np.isfinite(z) & np.isfinite(log_lbol)
    above = (z > float(z_lo)) & (z < float(z_hi)) & (log_lbol > float(log_lbol_min))
    return finite & above


def select_wide_parent(
    frame: pd.DataFrame,
    *,
    z_lo: float,
    z_hi: float,
    log_lbol_min: float,
) -> pd.DataFrame:
    """Rows that pass :func:`wide_parent_mask`, with every input column kept."""
    mask = wide_parent_mask(frame, z_lo=z_lo, z_hi=z_hi, log_lbol_min=log_lbol_min)
    return frame.loc[mask].reset_index(drop=True)

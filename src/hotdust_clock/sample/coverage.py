"""Spectral coverage joined by source_id.

A row is available only when the processed spectrum meets the wavelength-grid
standard. A later audit can turn an available row off; an unavailable row
stays unavailable and is not required to have an audit.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from qsokit.errors import ContractError
from qsokit.ids import SourceId
from qsokit.spectra.availability import SpecmCoverage, attach_specm_coverage
from qsokit.table import SourceTable

from hotdust_clock.sample.table import SOURCE_ID, SPECM_AVAILABLE, SPECM_COMPUTED


def attach_coverage(frame: pd.DataFrame, coverage: SpecmCoverage) -> pd.DataFrame:
    """Add spectral-coverage columns matched on source_id, not on row order."""
    return attach_specm_coverage(SourceTable(frame), coverage).frame


def core_pass_map(source_id, core_pass) -> dict[str, bool]:
    """Map source_id to its audit bit. Two audits of one source must agree."""
    passed: dict[str, bool] = {}
    ids = np.asarray(source_id, dtype=object)
    bits = np.asarray(core_pass)
    for sid, ok in zip(ids, bits, strict=True):
        key = str(SourceId.parse(str(sid)))
        bit = bool(ok)
        if passed.setdefault(key, bit) != bit:
            raise ContractError(f"coverage audits disagree for {key}")
    return passed


def apply_core_pass(
    specm_available,
    source_id,
    audits: dict[str, bool],
) -> np.ndarray:
    """AND the audit into rows that are already available.

    An available source missing from ``audits`` raises. Unavailable sources
    are left false and do not need an audit.
    """
    available = np.asarray(specm_available, dtype=bool)
    ids = [str(SourceId.parse(str(s))) for s in np.asarray(source_id, dtype=object)]
    if available.shape != (len(ids),):
        raise ContractError("specm_available length must match source_id")
    out = available.copy()
    missing = [
        sid
        for sid, keep in zip(ids, available, strict=True)
        if keep and sid not in audits
    ]
    if missing:
        raise ContractError(
            f"{len(missing)} spectra lack a coverage audit, e.g. {missing[0]}"
        )
    for i, (sid, keep) in enumerate(zip(ids, available, strict=True)):
        if keep:
            out[i] = audits[sid]
    return out


def coverage_frame(
    frame: pd.DataFrame,
    coverage: SpecmCoverage,
    audits: dict[str, bool] | None,
) -> pd.DataFrame:
    """Attach grid coverage, then optionally apply an audit."""
    out = attach_coverage(frame, coverage)
    if audits is None:
        return out
    updated = apply_core_pass(
        out[SPECM_AVAILABLE].to_numpy(dtype=bool),
        out[SOURCE_ID].to_numpy(),
        audits,
    )
    out = out.copy()
    out[SPECM_AVAILABLE] = updated
    if not bool(out[SPECM_COMPUTED].all()):
        raise ContractError("spectral coverage was not marked computed")
    return out

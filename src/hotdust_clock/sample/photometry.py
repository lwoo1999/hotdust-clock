"""Assemble the long photometry table used by the SED fit.

Optical and W1/W2 rows are kept. W3 is re-censored at ``w3_nsigma`` on the
statistical signal-to-noise. W4 rows are built from the measurement table,
scaled by ``k_w4``, and checked against that same threshold. When
``w4_nsigma`` differs, W4 is re-censored at ``w4_nsigma``. Blend rows are
left unchanged by the re-censor.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from qsokit.errors import ContractError
from qsokit.sed.censoring import BLEND_UPPER, DETECTION, UPPER_LIMIT, threshold_censor
from qsokit.wise.w34_rows import w34_rows

from hotdust_clock.sample.table import SOURCE_ID, SURVEY, Z

_LS_SOURCE = "ls_dr9_tractor"
_W12 = ("wise_w1", "wise_w2")


def assemble_provisional(
    long: pd.DataFrame,
    sources: pd.DataFrame,
    meas: pd.DataFrame,
    k_w4: float,
    *,
    w3_nsigma: float,
    w4_nsigma: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return ``(long rows, per-source W3/W4 readiness)``."""
    w12_sources = set(long.loc[long["band"].isin(_W12), "source"])
    if w12_sources - {_LS_SOURCE}:
        raise ContractError(f"W1/W2 has non-LS sources {sorted(w12_sources)}")
    w3 = long[long["band"] == "wise_w3"].copy()
    if set(w3["source"]) - {_LS_SOURCE}:
        raise ContractError(f"W3 has non-LS sources {sorted(set(w3['source']))}")
    if (meas["band"] != "wise_w4").any() or meas.duplicated([SOURCE_ID, "band"]).any():
        raise ContractError("provisional table must be one wise_w4 row per source")
    extra = set(meas[SOURCE_ID]) - set(sources[SOURCE_ID])
    if extra:
        raise ContractError(f"{len(extra)} measured source ids are not in the parent")
    keep = long[~long["band"].isin(["wise_w3", "wise_w4"])].copy()
    keep["limit_nsigma"] = np.nan
    w3 = threshold_censor(w3, w3_nsigma)
    w4 = w34_rows(meas, {"wise_w4": float(k_w4)})
    if not (
        threshold_censor(w4, w3_nsigma)["kind"].to_numpy() == w4["kind"].to_numpy()
    ).all():
        raise ContractError(
            "W4 statuses disagree with the row SNR at the measurement threshold"
        )
    if w4_nsigma != w3_nsigma:
        w4 = threshold_censor(w4, w4_nsigma)
    w4 = w4.merge(sources[[SOURCE_ID, SURVEY, Z]], on=SOURCE_ID, how="left")
    merged = pd.concat([keep, w3[keep.columns], w4[keep.columns]], ignore_index=True)
    order = {sid: i for i, sid in enumerate(sources[SOURCE_ID])}
    merged = merged.sort_values(
        [SOURCE_ID, "band"],
        key=lambda series: series.map(order) if series.name == SOURCE_ID else series,
        kind="stable",
    ).reset_index(drop=True)
    status = meas.set_index(SOURCE_ID)["status"]
    ready = pd.DataFrame(
        {
            SOURCE_ID: sources[SOURCE_ID].to_numpy(),
            SURVEY: sources[SURVEY].to_numpy(),
        }
    )
    ready["w3_row"] = ready[SOURCE_ID].isin(set(w3[SOURCE_ID]))
    ready["w4_status"] = ready[SOURCE_ID].map(status).fillna("missing")
    if "reason" in meas.columns:
        ready["w4_reason"] = ready[SOURCE_ID].map(meas.set_index(SOURCE_ID)["reason"])
    else:
        ready["w4_reason"] = None
    ready["w34_ready"] = ready["w3_row"] & ready["w4_status"].isin(
        [DETECTION, UPPER_LIMIT, BLEND_UPPER]
    )
    return merged, ready

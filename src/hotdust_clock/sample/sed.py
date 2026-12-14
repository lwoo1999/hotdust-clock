"""Drive the per-source SED fit.

Each record is a ``qsokit`` source-photometry object. ``require_w34`` fails
a source that has optical coverage but is missing W3 or W4, instead of
fitting with that band omitted. ``include_cal`` selects whether the
chi-squared uses the calibration term. The cosmology is the caller's.
"""

from __future__ import annotations

import pandas as pd
from qsokit.sed.linear_fit import fit_source, fit_source_w34_required, result_row


def fit_sources(
    records,
    *,
    cosmo,
    include_cal: bool,
    require_w34: bool,
) -> pd.DataFrame:
    """One result row per record, in the same order."""
    fit = fit_source_w34_required if require_w34 else fit_source
    rows = [
        result_row(fit(record, include_cal=include_cal, cosmo=cosmo))
        for record in records
    ]
    return pd.DataFrame(rows)

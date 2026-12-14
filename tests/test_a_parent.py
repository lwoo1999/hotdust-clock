"""Wide-parent window and survey concatenation."""

import numpy as np
import pandas as pd
import pytest
from qsokit.errors import ContractError

from hotdust_clock.sample.parent import (
    concat_parents,
    select_wide_parent,
    wide_parent_mask,
)


def _frame():
    return pd.DataFrame(
        {
            "source_id": [
                "sdss:1-52000-1",
                "sdss:2-52000-2",
                "sdss:3-52000-3",
                "sdss:4-52000-4",
            ],
            "survey": ["sdss", "sdss", "sdss", "sdss"],
            "ra": [1.0, 1.0, np.nan, 1.0],
            "dec": [2.0, 2.0, 2.0, 2.0],
            "z": [0.36, 1.0, 1.0, 2.0],
            "log_lbol": [46.0, 45.5, 46.0, 46.0],
        }
    )


def test_wide_parent_is_an_open_window():
    frame = _frame()
    mask = wide_parent_mask(frame, z_lo=0.36, z_hi=2.0, log_lbol_min=45.5)
    np.testing.assert_array_equal(mask, [False, False, False, False])
    frame.loc[1, "log_lbol"] = 45.6
    frame.loc[1, "z"] = 0.37
    kept = select_wide_parent(frame, z_lo=0.36, z_hi=2.0, log_lbol_min=45.5)
    assert list(kept["source_id"]) == ["sdss:2-52000-2"]


def test_concat_rejects_a_mismatched_survey():
    sdss = _frame().iloc[:1]
    desi = pd.DataFrame(
        {
            "source_id": ["desi:10"],
            "survey": ["sdss"],
            "ra": [0.0],
            "dec": [0.0],
            "z": [1.0],
            "log_lbol": [46.0],
        }
    )
    with pytest.raises(ContractError):
        concat_parents(sdss, desi)
    desi["survey"] = "desi"
    both = concat_parents(sdss, desi)
    assert list(both["source_id"]) == ["sdss:1-52000-1", "desi:10"]

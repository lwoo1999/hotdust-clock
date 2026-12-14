"""Spectral coverage is joined by source_id and then audited."""

import numpy as np
import pandas as pd
import pytest
from qsokit.errors import ContractError
from qsokit.spectra.availability import SpecmCoverage

from hotdust_clock.sample.coverage import (
    apply_core_pass,
    attach_coverage,
    core_pass_map,
)


def test_attach_follows_source_id_not_row_order():
    frame = pd.DataFrame(
        {
            "source_id": ["desi:20", "sdss:1-52000-1"],
            "survey": ["desi", "sdss"],
        }
    )
    coverage = SpecmCoverage(
        source_ids=("sdss:1-52000-1", "desi:20"),
        available=np.array([True, False]),
        missing_ids=(),
        invalid_ids=(),
    )
    out = attach_coverage(frame, coverage)
    assert list(out["source_id"]) == ["desi:20", "sdss:1-52000-1"]
    np.testing.assert_array_equal(out["specm_available"].to_numpy(), [False, True])
    assert out["specm_coverage_computed"].all()


def test_core_pass_turns_off_only_available_rows():
    audits = core_pass_map(["sdss:1-52000-1", "desi:20"], [True, False])
    out = apply_core_pass(
        np.array([True, True, False]),
        ["sdss:1-52000-1", "desi:20", "desi:21"],
        audits,
    )
    np.testing.assert_array_equal(out, [True, False, False])
    with pytest.raises(ContractError):
        apply_core_pass(np.array([True]), ["desi:99"], audits)
    with pytest.raises(ContractError):
        core_pass_map(["sdss:1-52000-1", "sdss:1-52000-1"], [True, False])

"""Provisional W3/W4 assembly censors on statistical signal-to-noise."""

import numpy as np
import pandas as pd
import pytest

from hotdust_clock.sample.photometry import assemble_provisional


def _long():
    rows = []
    for band, fnu, sigma in (
        ("sdss_g", 1.0, 0.1),
        ("wise_w1", 1.0, 0.1),
        ("wise_w3", 1.0, 1.0),
    ):
        source = "ls_dr9_tractor" if band.startswith("wise") else "sdss_photo"
        rows.append(
            {
                "source_id": "sdss:1-52000-1",
                "band": band,
                "cal_version": "t",
                "source": source,
                "cal_frac": 0.0,
                "ph_qual": None,
                "cc_flag": None,
                "fnu_jy": fnu,
                "sigma_stat_jy": sigma,
                "kind": "gaussian",
            }
        )
    return pd.DataFrame(rows)


def test_w3_below_threshold_becomes_an_upper_limit_and_w4_is_scaled():
    sources = pd.DataFrame(
        {"source_id": ["sdss:1-52000-1"], "survey": ["sdss"], "z": [1.0]}
    )
    meas = pd.DataFrame(
        {
            "source_id": ["sdss:1-52000-1"],
            "band": ["wise_w4"],
            "status": ["detection"],
            "flux_jy": [2.0],
            "sigma_jy": [0.2],
            "threshold_nsigma": [3.0],
            "blend_flux_jy": [np.nan],
            "blend_sigma_jy": [np.nan],
        }
    )
    long, ready = assemble_provisional(
        _long(), sources, meas, k_w4=1.5, w3_nsigma=3.0, w4_nsigma=3.0
    )
    w3 = long[long["band"] == "wise_w3"].iloc[0]
    w4 = long[long["band"] == "wise_w4"].iloc[0]
    assert w3["kind"] == "upper_limit"
    assert w3["limit_nsigma"] == 3.0
    assert w4["kind"] == "gaussian"
    assert w4["fnu_jy"] == pytest.approx(3.0)
    assert w4["sigma_stat_jy"] == pytest.approx(0.3)
    assert bool(ready["w34_ready"].iloc[0])
    optical = long[long["band"] == "sdss_g"].iloc[0]
    assert optical["fnu_jy"] == 1.0

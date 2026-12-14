"""The SED driver fails a source that is missing W3 or W4."""

import numpy as np
from astropy.cosmology import Planck15
from qsokit.sed.linear import BandMeasurement, SourcePhotometry

from hotdust_clock.sample.sed import fit_sources


def test_missing_w4_is_not_fit_with_the_band_omitted():
    optical = BandMeasurement(
        band="sdss_g",
        fnu_jy=1.0,
        sigma_stat_jy=0.1,
        cal_version="t",
        source="sdss_photo",
    )
    w3 = BandMeasurement(
        band="wise_w3",
        fnu_jy=1.0,
        sigma_stat_jy=0.1,
        cal_version="t",
        source="ls_dr9_tractor",
    )
    record = SourcePhotometry(source_id="sdss:1-52000-1", z=1.0, bands=(optical, w3))
    out = fit_sources([record], cosmo=Planck15, include_cal=True, require_w34=True)
    assert out.loc[0, "source_id"] == "sdss:1-52000-1"
    assert out.loc[0, "status"] == "w34_missing"
    assert not bool(out.loc[0, "success"])
    assert np.isnan(out.loc[0, "log_cf"])

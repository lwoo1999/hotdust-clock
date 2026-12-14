"""Radio-quiet and duplicate flags on a synthetic catalog."""

from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import fits

from hotdust_clock.sample.flags import compute_quality_flags, duplicate_mask

ARCSEC = 1.0 / 3600.0


def _catalog(path: Path, *, snr: bool) -> None:
    ra = np.array([ARCSEC])
    dec = np.array([0.0])
    columns = [
        fits.Column(name="RA", array=ra, format="D"),
        fits.Column(name="DEC", array=dec, format="D"),
    ]
    if snr:
        columns.append(fits.Column(name="SNR", array=np.array([10.0]), format="D"))
    table = fits.BinTableHDU.from_columns(columns)
    fits.HDUList([fits.PrimaryHDU(), table]).writeto(path)


def _frame():
    return pd.DataFrame(
        {
            "source_id": ["sdss:1-52000-1", "desi:10", "desi:11"],
            "survey": ["sdss", "desi", "desi"],
            "ra": [10.0, 0.0, 5.0],
            "dec": [10.0, 0.0, 0.0],
            "first_rq": [True, True, True],
            "vlass_rq": [True, True, True],
            "in_hatlas": [False, False, False],
            "is_sdss_duplicate": [False, False, False],
        }
    )


def test_duplicate_mask_is_strictly_inside_the_radius():
    near = duplicate_mask([0.0], [0.0], [ARCSEC], [0.0], radius_arcsec=2.0)
    far = duplicate_mask([0.0], [0.0], [3 * ARCSEC], [0.0], radius_arcsec=2.0)
    assert near[0]
    assert not far[0]


def test_quality_flags_call_the_radio_catalogs(tmp_path):
    first = tmp_path / "first.fits"
    vlass = tmp_path / "vlass.fits"
    _catalog(first, snr=False)
    _catalog(vlass, snr=True)
    out = compute_quality_flags(
        _frame(),
        sdss_ref_ra=np.array([0.0]),
        sdss_ref_dec=np.array([0.0]),
        duplicate_radius_arcsec=2.0,
        first_catalog=first,
        first_radius_arcsec=2.0,
        vlass_catalog=vlass,
        vlass_radius_arcsec=3.0,
        vlass_snr_min=5.0,
        in_hatlas=np.array([True, False, True]),
        hatlas_maps=None,
        stamp_arcmin=None,
        nan_max_frac=None,
        zero_max_frac=None,
        n_proc=1,
    )
    assert out["flags_computed"].all()
    # SDSS keeps its catalog flag and is never a duplicate. DESI at the
    # origin matches both radio catalogs and the SDSS reference.
    assert bool(out.loc[0, "first_rq"])
    assert bool(out.loc[0, "vlass_rq"])
    assert not bool(out.loc[0, "is_sdss_duplicate"])
    assert not bool(out.loc[1, "first_rq"])
    assert not bool(out.loc[1, "vlass_rq"])
    assert bool(out.loc[1, "is_sdss_duplicate"])
    assert bool(out.loc[2, "first_rq"])
    assert bool(out.loc[2, "vlass_rq"])
    assert not bool(out.loc[2, "is_sdss_duplicate"])
    np.testing.assert_array_equal(out["in_hatlas"].to_numpy(), [True, False, True])

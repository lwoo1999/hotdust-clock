import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

from hotdust_clock.fir.stacking import (
    HATLAS_FIELD_ORDER,
    load_hatlas_maps,
    stack_bin,
    stack_bin_fields,
)


def _wcs(ra=150.0, dec=2.0):
    wcs = WCS(naxis=2)
    wcs.wcs.crpix = [100, 100]
    wcs.wcs.cdelt = [-3.0 / 3600.0, 3.0 / 3600.0]
    wcs.wcs.crval = [ra, dec]
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    return wcs


def _stack_kwargs():
    return {
        "bin_index": 1,
        "stamp_arcmin": 5.0,
        "blank_max_frac": 0.5,
        "estimator": "B",
        "n_bootstrap": 10,
    }


def test_load_hatlas_maps_reads_in_field_order_and_scales_gama_spire(tmp_path):
    for field, value in (("NGP_DR2", 3.0), ("GAMA12_DR1", 2.0)):
        path = tmp_path / f"HATLAS_{field}_BACKSUB250.FITS"
        fits.PrimaryHDU(data=np.full((3, 3), value), header=_wcs().to_header()).writeto(
            path
        )
    maps = load_hatlas_maps(
        tmp_path,
        "250um",
        gama_spire_to_dr2=True,
        fields=("NGP_DR2", "GAMA12_DR1", "GAMA9_DR1"),
    )
    assert HATLAS_FIELD_ORDER == ("GAMA9_DR1", "GAMA12_DR1", "GAMA15_DR1", "NGP_DR2")
    assert len(maps) == 2
    np.testing.assert_array_equal(maps[0][0], np.full((3, 3), 3.0))
    np.testing.assert_array_equal(maps[1][0], np.full((3, 3), 2.0 * 1.025))


def test_stack_bin_fields_first_field_wins_without_duplicates():
    first_wcs, second_wcs = _wcs(150.0), _wcs(151.0)
    first = np.ones((201, 201))
    second = np.full((201, 201), 2.0)
    duplicate = np.full((201, 201), 100.0)
    world = np.array(
        [
            first_wcs.all_pix2world([[80, 80]], 0)[0],
            second_wcs.all_pix2world([[100, 100]], 0)[0],
            first_wcs.all_pix2world([[90, 90]], 0)[0],
            [0.0, 0.0],
        ]
    )
    maps = [(first, first_wcs), (second, second_wcs), (duplicate, first_wcs)]
    row, used, stacked = stack_bin_fields(
        maps,
        "100um",
        world[:, 0],
        world[:, 1],
        np.array([1.0, 2.0, 3.0, 4.0]),
        np.ones(4),
        **_stack_kwargs(),
    )
    assert used.tolist() == [0, 2, 1]
    assert row.n_used == 3
    np.testing.assert_array_equal(stacked, np.ones((101, 101)))

    _row, reversed_used, reversed_stack = stack_bin_fields(
        list(reversed(maps)),
        "100um",
        world[:, 0],
        world[:, 1],
        np.array([1.0, 2.0, 3.0, 4.0]),
        np.ones(4),
        **_stack_kwargs(),
    )
    assert reversed_used.tolist() == [0, 2, 1]
    np.testing.assert_array_equal(reversed_stack, np.full((101, 101), 100.0))


def test_stack_bin_fields_single_field_is_bit_identical():
    size = 201
    yy, xx = np.mgrid[0:size, 0:size]
    grid = 1e-3 + np.exp(-((xx - 100) ** 2 + (yy - 100) ** 2) / 4.5)
    wcs = _wcs()
    world = wcs.all_pix2world([[100, 100], [90, 90]], 0)
    args = (
        "100um",
        world[:, 0],
        world[:, 1],
        np.array([1.0, 2.0]),
        np.array([2.0, 1.0]),
    )
    direct = stack_bin(*args, grid, wcs, **_stack_kwargs())
    fields = stack_bin_fields([(grid, wcs)], *args, **_stack_kwargs())
    assert direct[0] == fields[0]
    np.testing.assert_array_equal(direct[1], fields[1])
    np.testing.assert_array_equal(direct[2], fields[2])

"""Level-2 code of Figure 9 on synthetic inputs.

The comparison with production (every library template of the eight bins)
runs on the computing node; see docs/pipeline.md.
"""

from __future__ import annotations

import io
import tarfile
import zipfile

import numpy as np
import pytest

from hotdust_clock.robustness import agn_sed_models as models

numba = pytest.importorskip("numba")


def test_shape_is_normalized_at_6um_and_refuses_extrapolation():
    wave = np.array([1.0, 6.0, 30.0, 300.0])
    shape = models.Shape(wave, [5.0, 2.0, 4.0, 0.5], "test")
    assert shape(6.0) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        shape(400.0)
    with pytest.raises(ValueError):
        shape(0.5)
    extended = models.Shape(wave[1:], [2.0, 4.0, 0.5], "test", short_extrap=True)
    slope = np.log(2.0) / np.log(5.0)
    assert extended(3.0) == pytest.approx((3.0 / 6.0) ** slope)


def test_extra_templates_are_removed_afterwards():
    from qsokit.sed.models import dust_models

    n = len(dust_models)
    shape = models.Shape([1.0, 6.0, 300.0], [1.0, 1.0, 1.0], "flat")
    with models.extra_templates([shape, shape]) as indices:
        assert indices == [n, n + 1]
        assert dust_models[n] is shape
    assert len(dust_models) == n


def test_symeonidis_table_reader(tmp_path):
    rows = "\n".join(
        f"  {w:g} & {11 - 0.01 * i:.2f} & 11.1 & 10.9\\\\"
        for i, w in enumerate(np.geomspace(0.4, 1000, 120))
    )
    path = tmp_path / "supplement.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("table2.txt", rows)
    table = models.symeonidis2016(path)
    assert table.shape == (120, 2)
    assert table[0, 1] == pytest.approx(11.0)


def test_mullaney_reader_rejects_a_wrong_table(tmp_path):
    path = tmp_path / "src.tar.gz"
    with tarfile.open(path, "w:gz") as archive:
        for name, text in (("table3.tex", "6.0 & 1 & 1 & 1\\\\"), ("figure7.eps", "")):
            data = text.encode()
            info = tarfile.TarInfo(name)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    with pytest.raises(ValueError):
        models.mullaney2011(path)


def test_groups_follow_the_type1_inclination_limits():
    assert "combined type 1" in models.groups("CLUMPY", None)
    assert "combined type 1" in models.groups("SKIRTOR", 40.0)
    assert "combined type 1" not in models.groups("SKIRTOR", 50.0)
    assert "CAT3D-WIND type 1" in models.groups("CAT3D-WIND", 45.0)


def _synthetic(rng, sizes):
    offsets = np.r_[0, np.cumsum(sizes)]
    n = offsets[-1]
    xs = rng.uniform(5.0, 400.0, n)
    cs = rng.uniform(1e-9, 1e-8, n)
    agn = rng.uniform(0.5, 2.0, n)
    obs = rng.uniform(1.0, 50.0, len(sizes))
    return offsets, xs, cs, agn, obs


def test_exact_model_is_the_member_median_and_its_jacobian():
    from hotdust_clock.robustness import agn_sed_fits as F

    F.compile_model()
    rng = np.random.default_rng(1)
    offsets, xs, cs, agn, obs = _synthetic(rng, [7, 8, 5, 6, 9, 4, 10, 3, 2])
    p = np.array([27.0, 8.2, 45.3])
    r, jac = F.exact(offsets, xs, cs, agn, obs, 2, p)
    md, amp = 10 ** p[1], 10 ** (p[2] - 45)
    expected = []
    for band in range(2, 9):
        lo, hi = offsets[band], offsets[band + 1]
        values = md * cs[lo:hi] / np.expm1(xs[lo:hi] / p[0]) + amp * agn[lo:hi]
        expected.append(np.median(values) - obs[band])
    np.testing.assert_allclose(r, expected, rtol=1e-12)
    step = 1e-6
    for k in range(3):
        dp = np.zeros(3)
        dp[k] = step
        up, _ = F.exact(offsets, xs, cs, agn, obs, 2, p + dp)
        down, _ = F.exact(offsets, xs, cs, agn, obs, 2, p - dp)
        np.testing.assert_allclose(
            jac[:, k], (up - down) / (2 * step), rtol=1e-5, atol=1e-8
        )


def test_reference_ceilings_round_trip(tmp_path):
    from hotdust_clock.robustness import agn_sed_fits as F

    path = tmp_path / "references.csv"
    F._write_csv(
        path,
        [
            dict(
                bin=0,
                bands=7,
                reference="Mullaney high Lx",
                chi2_ref=8.0,
                s=np.sqrt(2.0),
                ceiling_4=16.0,
                ceiling_9=26.0,
            )
        ],
    )
    assert F.read_references(path) == {0: {4: 16.0, 9: 26.0}}

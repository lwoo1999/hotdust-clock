"""Block B readers on the derived products, against frozen production values.

The products are computed on Linux with numpy 1.24; recomputing them on
another platform changes the last bits of floating-point results, hence
``rtol=1e-12`` wherever arithmetic is involved. Arrays that are pure
selections or medians of stored values are compared bit for bit through
their sha256. Each test is skipped when its product has not been exported
(most block B inputs exist only on the compute nodes).
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from hotdust_clock.config import load_paper_config
from hotdust_clock.oii import derived as B

FIXTURE = json.loads(
    (Path(__file__).parent / "fixtures/p2_b_production.json").read_text()
)
RTOL = 1e-12  # products made on Linux / numpy 1.24; platform differences


def need(d, *files):
    listed = d.json("MANIFEST.json")["files"]
    absent = [f for f in files if f not in listed]
    if absent:
        pytest.skip(f"block B product not exported: {absent}")


def need_fir(d):
    try:
        from hotdust_clock.fir.derived import fir_sequence  # noqa: F401
    except ImportError:
        pytest.skip("FIR readers not available")


def digest(a) -> str:
    return hashlib.sha256(
        np.ascontiguousarray(a, dtype=np.float64).tobytes()
    ).hexdigest()


def test_sequence(derived):
    need(derived, B.SEQUENCE, B.SEQUENCE_META, "sources.parquet")
    f = FIXTURE["sequence"]
    seq = B.oii_sequence(derived, ratio="fiducial")
    for key in ("sfr", "lo", "hi", "log_cf"):
        np.testing.assert_allclose(getattr(seq, key), f[key], rtol=RTOL)
    table = derived.table(B.SEQUENCE)
    np.testing.assert_array_equal(table["n"], f["n"])
    np.testing.assert_allclose(table["l3000"], f["l3000"], rtol=RTOL)
    for q in ("flux_oii", "flux_nevn", "flux_nevb", "oii0"):
        np.testing.assert_allclose(B._percentiles(table, q), f[q], rtol=RTOL)
    for ratio, ref in FIXTURE["ratio"].items():
        got = B.oii_ratio_sequence(derived, ratio=ratio)
        np.testing.assert_allclose(got.sfr, ref["sfr"], rtol=RTOL)
        np.testing.assert_allclose(got.lo, ref["sigma"], rtol=RTOL)
    meta = derived.json(B.SEQUENCE_META)
    assert meta["chain_shapes"] == [[1000, 2240, 10]] * 10
    assert meta["n_nonfinite_chains"] == [0] * 10


def test_fig6(derived):
    need(derived, B.LINE_FITS, B.SEQUENCE, "sources.parquet")
    f = FIXTURE["line_fits"]
    a = derived.arrays(B.LINE_FITS)
    assert a["draws"].shape == (10, 100, 10)
    assert digest(a["wave"]) == f["wave_sha256"]
    for i in range(10):
        assert digest(a["flux"][i]) == f["flux_sha256"][i]
        assert digest(a["err"][i]) == f["err_sha256"][i]
        assert digest(a["draws"][i]) == f["draws_sha256"][i]
        assert a["draw_index"][i][:5].tolist() == f["draw_index"][i]
    payload = B.fig6_payload(derived)
    assert len(payload["bins"]) == 10
    np.testing.assert_allclose(payload["cf"], FIXTURE["sequence"]["log_cf"], rtol=RTOL)


def test_fig4(derived):
    need(derived, B.REFERENCE_SED, B.REFERENCE_SED_META)
    f = FIXTURE["reference_sed"]
    got = B.fig4_inputs(derived)
    np.testing.assert_allclose(got["wave"][::30], f["wave_every_30th"], rtol=RTOL)
    for k, ref in f["every_30th"].items():
        np.testing.assert_allclose(got["components"][k][::30], ref, rtol=RTOL)
    for k, ref in f["photometry"].items():
        np.testing.assert_allclose(
            np.asarray(got["photometry"][k], dtype=float), ref, rtol=RTOL
        )
    meta = derived.json(B.REFERENCE_SED_META)
    assert meta["source_id"] == "sdss:7584-56957-24" and meta["n_detected"] == 8


def test_aperture(derived):
    need(derived, B.APERTURE, B.APERTURE_DRAWS)
    f = FIXTURE["aperture"]
    s = B.aperture_summary(derived, load_paper_config())
    meta = derived.json(B.APERTURE)
    groups = meta["groups"]
    assert [meta["counts_full_sample"][g] for g in groups] == f["counts_full_sample"]
    assert [meta["counts_matched"][g] for g in groups] == f["counts_matched"]
    assert s["n_samples"] == f["n_samples"] and s["n_invalid"] == f["n_invalid"]
    assert s["redshift"] == pytest.approx(f["redshift"], rel=RTOL)
    assert s["kpc_per_arcsec"] == pytest.approx(f["kpc_per_arcsec"], rel=RTOL)
    np.testing.assert_allclose(
        s["ratio_p16_p50_p84"], f["ratio_p16_p50_p84"], rtol=RTOL
    )
    np.testing.assert_allclose(s["covariance"], f["covariance"], rtol=RTOL)
    # Least-squares optimum: the optimiser path may differ beyond 1e-12.
    assert s["fit"]["n"] == pytest.approx(f["n"], rel=1e-9)
    assert s["fit"]["re_kpc"] == pytest.approx(f["re_kpc"], rel=1e-9)
    assert s["missing_fraction"] == pytest.approx(f["missing_fraction"], rel=1e-9)
    assert s["missing_dex"] == pytest.approx(f["missing_dex"], rel=1e-9)


def test_host_starlight(derived):
    need(derived, B.HOST, B.SEQUENCE, "sources.parquet")
    need_fir(derived)
    f = FIXTURE["host"]
    data = derived.json(B.HOST)
    rows = data["oii_mass_bins"]
    assert [r["n_members"] for r in rows] == f["n_members"]
    np.testing.assert_allclose(
        [r["median_log_mstar"] for r in rows], f["median_log_mstar"], rtol=RTOL
    )
    oii = B.oii_sequence(derived, ratio="fiducial")
    fir = B._fir_sequence(derived, "main8", shifted=True)
    s = B.host_starlight_summary(derived, load_paper_config(), oii=oii, fir=fir)
    np.testing.assert_allclose(s["delta"], f["delta_av"], rtol=RTOL)
    np.testing.assert_allclose(s["av_mean"], f["av_mean"], rtol=RTOL)
    np.testing.assert_allclose(s["av_grey"], f["av_grey"], rtol=RTOL)
    # Provisional: the retention fractions are known to 1e-4 until the node
    # export provides the counts.
    for pop, value in f["retention_report"].items():
        assert s["retention"][pop] == pytest.approx(value, abs=5e-5)


def _matches_print(value, printed):
    text = printed.lstrip("+")
    scale = 100.0 if text.endswith("%") else 1.0
    text = text.rstrip("%")
    decimals = len(text.split(".")[1]) if "." in text else 0
    return round(value * scale, decimals) == float(text)


def test_numbers(derived):
    need(
        derived,
        B.SEQUENCE,
        B.APERTURE,
        B.APERTURE_DRAWS,
        B.HOST,
        "sources.parquet",
    )
    need_fir(derived)
    got = {n.key: n for n in B.numbers(derived, load_paper_config())}
    expected = FIXTURE["numbers"]
    assert set(got) == set(expected)
    loose = {
        "oii.aperture_missing_fraction": 1e-9,
        "oii.aperture_missing_dex": 1e-9,
    }
    for key, number in got.items():
        assert _matches_print(number.value, number.printed), key
        assert number.value == pytest.approx(expected[key], rel=loose.get(key, RTOL)), (
            key
        )


def test_fig4_and_ed2_render(derived, tmp_path):
    from hotdust_clock.figures.fig4 import render_fig4
    from hotdust_clock.figures.fig6 import render_fig6

    if B.REFERENCE_SED in derived.json("MANIFEST.json")["files"]:
        e = B.fig4_inputs(derived)
        ylim = load_paper_config().get("reference_sed.ylim_lo")
        path = render_fig4(
            e["wave"],
            e["components"],
            e["photometry"],
            tmp_path / "fig4.pdf",
            usetex=False,
            ylim_lo=ylim,
        )
        assert path.is_file()
    need(derived, B.LINE_FITS, B.SEQUENCE, "sources.parquet")
    assert render_fig6(B.fig6_payload(derived), tmp_path / "fig6.pdf", usetex=False)

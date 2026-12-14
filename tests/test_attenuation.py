import json
from pathlib import Path

import numpy as np
from qsokit.constants import LSUN_TO_ERGS, SFR_IR_CAL

from hotdust_clock.attenuation import (
    Sequence,
    av_with_linear_ends,
    garn_best_av,
    reference_log_mstar,
)
from hotdust_clock.config import load_paper_config

FIXTURE = json.loads(
    (Path(__file__).parent / "fixtures" / "sequences_production.json").read_text()
)


def _sequences():
    o = FIXTURE["oii"]
    oii = Sequence(
        *(np.asarray(o[k], dtype=float) for k in ("log_cf", "sfr", "lo", "hi"))
    )
    f = FIXTURE["fir_main8"]
    fac = SFR_IR_CAL * LSUN_TO_ERGS * 10.0 ** f["delta_log_sfr"]
    fir = Sequence(
        np.asarray(f["log_cf"]),
        fac * np.asarray(f["lir"]),
        fac * np.asarray(f["lir_err_lo"]),
        fac * np.asarray(f["lir_err_hi"]),
    )
    return oii, fir


def _ref_mass():
    rm = load_paper_config().section("attenuation.reference_mass")
    return reference_log_mstar(
        rm.get("log_mstar_local"),
        gamma=rm.get("evolution.gamma"),
        z_ref=rm.get("evolution.z_ref"),
        slope=rm.get("evolution.slope"),
    )


def test_reference_mass():
    assert np.isclose(_ref_mass(), 10.966641572541647, rtol=0, atol=1e-12)


def test_fir_sequence_matches_production():
    _, fir = _sequences()
    np.testing.assert_allclose(fir.sfr, FIXTURE["expected"]["fir_sfr"], rtol=1e-14)
    assert round(fir.sfr[0], 1) == 25.7
    assert round(fir.sfr[-1] / fir.sfr[0]) == 6


def test_av_matches_production():
    oii, fir = _sequences()
    _, av, lo, hi = av_with_linear_ends(oii, fir)
    exp = FIXTURE["expected"]
    np.testing.assert_allclose(av, exp["av"], rtol=1e-13)
    np.testing.assert_allclose(lo, exp["av_lo"], rtol=1e-13)
    np.testing.assert_allclose(hi, exp["av_hi"], rtol=1e-13)
    assert round(av[0], 2) == 0.83


def test_garn_best_matches_production():
    _, fir = _sequences()
    ref, scatter = garn_best_av(fir.sfr, log_mstar=_ref_mass())
    exp = FIXTURE["expected"]
    np.testing.assert_allclose(ref, exp["garn_best_av"], rtol=1e-13)
    assert np.isclose(scatter, exp["garn_best_scatter"], rtol=1e-13)
    oii, _ = _sequences()
    _, av, _, _ = av_with_linear_ends(oii, fir)
    np.testing.assert_allclose(ref - av, exp["deficit"], rtol=1e-12)
    assert round(float(ref[0] - av[0]), 1) == 1.3
    assert round(float(ref[-1] - ref[0]), 1) == 0.1


def test_mass_evolution_lowers_reference():
    sfr = np.array([10.0, 100.0])
    local, _ = garn_best_av(sfr, log_mstar=11.18)
    evolved, _ = garn_best_av(sfr, log_mstar=_ref_mass())
    shift = evolved - local
    assert np.allclose(shift, shift[0])  # independent of SFR
    assert round(float(shift[0]), 2) == -0.18

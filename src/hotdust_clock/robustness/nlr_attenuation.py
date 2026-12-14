"""Dust attenuation of the AGN [O II]/[Ne V] ratio (Section 3, [O II] SFRs).

The star-forming [O II] flux is ``F_[O II] - r F_[Ne V],narrow`` with the
intrinsic AGN ratio ``r = 0.5``. Dust in or in front of the narrow-line region
raises the observed ratio, because [Ne V] 3426 A is bluer than [O II] 3727 A:

    r_obs = r * 10**(0.4 * [k(3426) - k(3727)] * A_V),   k = A_lambda / A_V.

The two lines are close in wavelength, so the change is small. This module
evaluates ``k(3426) - k(3727)`` for the Milky Way (Cardelli et al. 1989,
R_V = 3.1), Calzetti et al. (2000) and SMC (Gordon et al. 2003) curves, the
largest change of the per-bin [O II] SFR for a given A_V, and the A_V that
would raise the ratio to the top of the tested range (1.5).
"""

from __future__ import annotations

from importlib import resources

import numpy as np
from qsokit.constants import CALZETTI_RV, calzetti_k

from hotdust_clock.config import Config
from hotdust_clock.derived import DerivedDir, Number

LAMBDA_NEV_UM = 0.3426
LAMBDA_OII_UM = 0.3727


def ccm89(lam_um: float, rv: float = 3.1) -> float:
    """Cardelli, Clayton & Mathis (1989) A_lambda / A_V, optical/UV branch."""
    x = 1.0 / lam_um
    if not 1.1 <= x < 3.3:
        raise ValueError("only the optical branch (0.30-0.91 um) is implemented")
    y = x - 1.82
    a = (
        1
        + 0.17699 * y
        - 0.50447 * y**2
        - 0.02427 * y**3
        + 0.72085 * y**4
        + 0.01979 * y**5
        - 0.77530 * y**6
        + 0.32999 * y**7
    )
    b = (
        1.41338 * y
        + 2.28305 * y**2
        + 1.07233 * y**3
        - 5.38434 * y**4
        - 0.62251 * y**5
        + 5.30260 * y**6
        - 2.09002 * y**7
    )
    return float(a + b / rv)


def calzetti00(lam_um: float) -> float:
    """Calzetti et al. (2000) A_lambda / A_V."""
    return float(calzetti_k(lam_um) / CALZETTI_RV)


def smc(lam_um: float) -> float:
    """SMC bar curve (Gordon et al. 2003) as used in the quasar SED fits."""
    path = resources.files("qsokit") / "assets" / "model" / "smc"
    with resources.as_file(path) as p:
        table = np.loadtxt(p)
    return float(np.interp(1.0 / lam_um, table[:, 0], table[:, 1]))


CURVES = {"ccm89": ccm89, "calzetti00": calzetti00, "smc": smc}


def delta_k(curve) -> float:
    """k(3426 A) - k(3727 A)."""
    return curve(LAMBDA_NEV_UM) - curve(LAMBDA_OII_UM)


def observed_ratio(r: float, dk: float, av: float) -> float:
    return float(r * 10.0 ** (0.4 * dk * av))


def av_for_ratio(r_target: float, r: float, dk: float) -> float:
    """A_V that raises the intrinsic ratio ``r`` to ``r_target``."""
    return float(np.log10(r_target / r) / (0.4 * dk))


def max_sfr_change(d: DerivedDir, r_obs: float) -> float:
    """Largest fractional change of the per-bin [O II] SFR when r -> r_obs."""
    from hotdust_clock.oii.analysis import sfr_at_ratio
    from hotdust_clock.oii.derived import SEQUENCE, SEQUENCE_META, _percentiles

    table = d.table(SEQUENCE)
    r_fid = d.json(SEQUENCE_META)["narrow_line_ratio"]["fiducial"]
    args = (
        _percentiles(table, "flux_oii"),
        _percentiles(table, "flux_nevn"),
        _percentiles(table, "oii0"),
        table["l3000"].to_numpy(dtype=float),
    )
    sfr_fid, _ = sfr_at_ratio(*args, ratio=r_fid, r_fid=r_fid)
    sfr_obs, _ = sfr_at_ratio(*args, ratio=r_obs, r_fid=r_fid)
    return float(np.max(np.abs(sfr_obs / sfr_fid - 1.0)))


def numbers(d: DerivedDir, cfg: Config) -> list[Number]:
    where = "robustness.nlr_attenuation"
    settings = cfg.section("robustness.nlr_attenuation")
    av = settings.get("av_test")
    from hotdust_clock.oii.derived import SEQUENCE_META

    ratios = d.json(SEQUENCE_META)["narrow_line_ratio"]
    r_fid, r_high = ratios["fiducial"], ratios["high"]
    dks = {name: delta_k(curve) for name, curve in CURVES.items()}
    changes = {
        name: max_sfr_change(d, observed_ratio(r_fid, dk, av))
        for name, dk in dks.items()
    }
    av_high = {name: av_for_ratio(r_high, r_fid, dk) for name, dk in dks.items()}
    return [
        Number("nlr_attenuation.delta_k_min", min(dks.values()), "0.07", where),
        Number("nlr_attenuation.delta_k_max", max(dks.values()), "0.14", where),
        Number(
            "nlr_attenuation.max_oii_sfr_change", max(changes.values()), "< 4%", where
        ),
        Number(
            "nlr_attenuation.av_for_high_ratio_min", min(av_high.values()), "≈8", where
        ),
        Number(
            "nlr_attenuation.av_for_high_ratio_max", max(av_high.values()), "≈17", where
        ),
    ]

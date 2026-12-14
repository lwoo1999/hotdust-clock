"""Dust energy balance: solve intrinsic SFR and attenuation from two tracers."""

from __future__ import annotations

import numpy as np
from qsokit.constants import CALZETTI_RV, calzetti_k
from scipy.optimize import brentq

# Calzetti k(3727 A) / R_V, the visual attenuation per unit A_[O II].
R_OII = calzetti_k(0.3727) / CALZETTI_RV


def absorbed_fraction(av, c: float):
    """Fraction of the stellar emission absorbed by dust, 1 - 10^(-0.4 c A_V)."""
    return 1.0 - 10.0 ** (-0.4 * float(c) * np.asarray(av, dtype=float))


def solve_av(q, c: float, *, r: float = R_OII) -> float:
    """Attenuation that reproduces the observed FIR-to-[O II] SFR ratio.

    ``q`` is SFR_FIR / SFR_[O II]; ``c`` is the bolometric-to-visual
    attenuation ratio.
    """
    q = float(q)
    if not q > 0:
        raise ValueError(f"SFR ratio must be positive, got {q}")

    def residual(av: float) -> float:
        return float(absorbed_fraction(av, c) * 10.0 ** (0.4 * r * av) - q)

    return float(brentq(residual, 1e-6, 30.0, xtol=1e-12))


def compute_eb(sfr_fir, sfr_oii, *, c: float, r: float = R_OII) -> dict:
    """Solve the intrinsic SFR and A_V of every bin.

    Both tracers are modelled with one intrinsic SFR: the FIR luminosity is
    dimmed by ``absorbed_fraction`` while [O II] is dimmed by
    ``10^(-0.4 r A_V)``. Returns ``av``, ``sfr``, ``q``, ``r`` and ``c``.
    """
    fir = np.asarray(sfr_fir, dtype=float)
    oii = np.asarray(sfr_oii, dtype=float)
    if fir.shape != oii.shape:
        raise ValueError(f"shapes {fir.shape} and {oii.shape} differ")
    q = fir / oii
    av = np.array([solve_av(float(value), c, r=r) for value in np.atleast_1d(q)])
    return {
        "av": av,
        "sfr": fir / absorbed_fraction(av, c),
        "q": q,
        "r": float(r),
        "c": float(c),
    }

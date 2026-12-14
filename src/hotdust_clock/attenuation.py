"""Per-bin SFR sequences, effective attenuation and the Garn & Best relation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from qsokit.constants import (
    AOII_TO_AV,
    CALZETTI_RV,
    IMF_SALPETER_TO_KROUPA,
    calzetti_k,
)
from qsokit.physics.extinction import interp_linear_ends

# Garn & Best (2010) work in A_Halpha; Calzetti converts to A_V.
AHA_TO_AV = CALZETTI_RV / calzetti_k(0.6563)
GARN_BEST_SCATTER_MAG = 0.28


@dataclass(frozen=True)
class Sequence:
    """SFR per hot-dust bin with asymmetric 16th-84th percentile errors."""

    log_cf: np.ndarray
    sfr: np.ndarray
    lo: np.ndarray
    hi: np.ndarray


def av_with_linear_ends(oii: Sequence, fir: Sequence) -> tuple[np.ndarray, ...]:
    """A_V^eff on the FIR CF grid.

    log [O II] SFR and its log errors are interpolated onto the FIR bin
    coordinates, linearly extrapolated beyond the [O II] range. Returns
    ``(log_cf, av, av_lo, av_hi)`` with errors added in quadrature in log space.
    """
    order = np.argsort(oii.log_cf)
    xo = oii.log_cf[order]
    cf = np.asarray(fir.log_cf)
    log_o = np.log10(oii.sfr[order])
    o_log_lo = log_o - np.log10(oii.sfr[order] - oii.lo[order])
    o_log_hi = np.log10(oii.sfr[order] + oii.hi[order]) - log_o
    log_oii = interp_linear_ends(cf, xo, log_o)
    o_lo = interp_linear_ends(cf, xo, o_log_lo)
    o_hi = interp_linear_ends(cf, xo, o_log_hi)
    log_f = np.log10(fir.sfr)
    f_lo = log_f - np.log10(fir.sfr - fir.lo)
    f_hi = np.log10(fir.sfr + fir.hi) - log_f
    aval = 2.5 * (log_f - log_oii) * AOII_TO_AV
    alo = 2.5 * np.sqrt(f_lo**2 + o_hi**2) * AOII_TO_AV
    ahi = 2.5 * np.sqrt(f_hi**2 + o_lo**2) * AOII_TO_AV
    return cf, aval, alo, ahi


def reference_log_mstar(
    log_mstar_local: float, *, gamma: float, z_ref: float, slope: float
) -> float:
    """Evolution-adjusted reference mass: the local value lowered by the assumed
    redshift evolution of the black-hole-to-stellar mass ratio."""
    return float(log_mstar_local - gamma * np.log10(1.0 + z_ref) / slope)


def garn_best_av(sfr, *, log_mstar: float) -> tuple[np.ndarray, float]:
    """Median A_V(SFR) of Garn & Best (2010) at ``log_mstar`` and its scatter.

    ``sfr`` is in the paper's Salpeter IMF; it is converted to Kroupa first.
    """
    sfr = np.asarray(sfr, dtype=float)
    mass_x = log_mstar - 10.0
    a_ha_mass = 0.91 + 0.77 * mass_x + 0.11 * mass_x**2 - 0.087 * mass_x**3
    a_ha = a_ha_mass - 0.09 + 0.13 * np.log10(IMF_SALPETER_TO_KROUPA * sfr)
    return AHA_TO_AV * a_ha, AHA_TO_AV * GARN_BEST_SCATTER_MAG

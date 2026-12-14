"""Residual log CF after a linear regression on one sample.

The regression, in this order, is log L_5100, log10(1+z) and log M_BH,
plus an intercept. Coefficients are ``(k1, k2, k3, b)``. The residual is
aligned to the input and is NaN off the finite rows of ``mask``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from qsokit.cf import residual_cf_k
from qsokit.errors import ContractError


@dataclass(frozen=True)
class CfkFit:
    """Residual and the coefficients that produced it.

    ``coefficients`` is None when ``mask`` is empty. A non-empty mask with
    fewer than four finite rows raises.
    """

    residual: np.ndarray
    coefficients: np.ndarray | None


def _finite(mask, log_cf, log_l5100, z, log_mbh) -> np.ndarray:
    return (
        np.asarray(mask, dtype=bool)
        & np.isfinite(log_cf)
        & np.isfinite(log_l5100)
        & np.isfinite(z)
        & np.isfinite(log_mbh)
    )


def fit_cf_k(log_cf, log_l5100, z, log_mbh, *, mask: np.ndarray) -> CfkFit:
    """Fit the residual on ``mask`` and return it aligned to the inputs."""
    log_cf = np.asarray(log_cf, dtype=float)
    log_l5100 = np.asarray(log_l5100, dtype=float)
    z = np.asarray(z, dtype=float)
    log_mbh = np.asarray(log_mbh, dtype=float)
    mask = np.asarray(mask)
    shapes = {log_cf.shape, log_l5100.shape, z.shape, log_mbh.shape, mask.shape}
    if len(shapes) != 1 or mask.dtype != bool:
        raise ContractError("CF_k inputs must be aligned and mask must be bool")
    finite = _finite(mask, log_cf, log_l5100, z, log_mbh)
    residual = np.full(log_cf.shape, np.nan)
    if int(finite.sum()) < 4:
        if int(mask.sum()) > 0:
            raise ContractError("need ≥4 finite rows to fit CF_k")
        return CfkFit(residual, None)
    fitted, coef = residual_cf_k(
        log_cf[finite], log_l5100[finite], z[finite], log_mbh[finite]
    )
    residual[finite] = fitted
    return CfkFit(residual, np.asarray(coef, dtype=float))

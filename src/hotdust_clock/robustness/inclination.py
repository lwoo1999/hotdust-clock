"""Orientation scatter of log CF from an anisotropic optical continuum.

The hot-dust emission is taken as isotropic and the 5100 A continuum as
``L(theta) ~ cos(theta) (1 + 2 cos(theta))``. For sightlines uniform in solid
angle inside a cone of half-opening angle ``theta_max`` (``mu = cos(theta)``
uniform on ``[cos(theta_max), 1]``), the inferred ratio is multiplied by
``m(mu) = 1 / A(mu)`` with ``A = g / <g>``, ``g = mu (2 mu + 1)``, ``<g> = 7/6``.
``m`` decreases monotonically in ``mu``, so its percentiles are analytic.
"""

from __future__ import annotations

import numpy as np

G_MEAN = 7.0 / 6.0  # integral of mu (2 mu + 1) over mu in [0, 1]


def angular_factor(mu) -> np.ndarray:
    """Normalised continuum factor ``A(mu) = mu (2 mu + 1) / <g>``."""
    mu = np.asarray(mu, dtype=float)
    return mu * (2.0 * mu + 1.0) / G_MEAN


def multiplier_percentile(theta_max_deg: float, p: float) -> float:
    """The ``p`` quantile (0-1) of ``m = C_obs / C_int`` inside the cone."""
    c = np.cos(np.deg2rad(theta_max_deg))
    mu_q = c + (1.0 - c) * (1.0 - p)
    return float(1.0 / angular_factor(mu_q))


def central_half_width_dex(theta_max_deg: float, *, coverage: float) -> float:
    """Half-width in dex of the central ``coverage`` interval of log CF."""
    lo = multiplier_percentile(theta_max_deg, 0.5 - coverage / 2.0)
    hi = multiplier_percentile(theta_max_deg, 0.5 + coverage / 2.0)
    return float(0.5 * np.log10(hi / lo))

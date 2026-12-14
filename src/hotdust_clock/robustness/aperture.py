"""Sersic aperture-growth sensitivity model."""

from __future__ import annotations

import numpy as np
from scipy.special import gamma, gammainc, gammaincinv, roots_genlaguerre
from scipy.stats import ncx2


def enclosed_fraction(diameter, re_arcsec, *, n, seeing, order):
    """Fraction of a circular Sersic profile enclosed by a circular fiber."""
    d = np.asarray(diameter, dtype=float)
    if n <= 0 or re_arcsec <= 0 or seeing < 0 or np.any(d < 0):
        raise ValueError("invalid Sersic profile or aperture")
    bn = gammaincinv(2.0 * n, 0.5)
    if seeing == 0:
        return gammainc(2.0 * n, bn * (d / (2.0 * re_arcsec)) ** (1.0 / n))
    sigma = seeing / np.sqrt(8.0 * np.log(2.0))
    nodes, weights = roots_genlaguerre(order, 2.0 * n - 1.0)
    weights = weights / gamma(2.0 * n)
    radius = re_arcsec * (nodes / bn) ** n
    return (
        ncx2.cdf((d[..., None] / (2.0 * sigma)) ** 2, 2, (radius / sigma) ** 2)
        @ weights
    )


def missing_fraction(diameter, counts, *, re_arcsec, n, seeing, order):
    """Count-weighted missing light and logarithmic correction."""
    counts = np.asarray(counts, dtype=float)
    if np.any(counts < 0) or counts.sum() <= 0:
        raise ValueError("counts must be nonnegative and nonzero")
    fractions = enclosed_fraction(diameter, re_arcsec, n=n, seeing=seeing, order=order)
    if fractions.shape != counts.shape:
        raise ValueError("counts and diameters must align")
    captured = np.average(fractions, weights=counts)
    return 1.0 - captured, -np.log10(captured)


def fit_profile(
    diameter, observed_ratio, covariance, *, scale, initial, bounds, seeing, order
):
    """Fit a Sersic profile to relative line strengths with their covariance."""
    from scipy.optimize import least_squares

    diameter = np.asarray(diameter, dtype=float)
    observed = np.asarray(observed_ratio, dtype=float)
    chol = np.linalg.cholesky(covariance)

    def residual(log_parameters):
        n, re_kpc = np.exp(log_parameters)
        profile = enclosed_fraction(
            diameter, re_kpc / scale, n=n, seeing=seeing, order=order
        )
        if seeing > 0:
            sigma = seeing / np.sqrt(8 * np.log(2))
            profile /= -np.expm1(-((diameter / 2) ** 2) / (2 * sigma**2))
        return np.linalg.solve(
            chol, np.log10(profile[1:] / profile[0]) - np.log10(observed[1:])
        )

    fits = [
        least_squares(
            residual,
            np.log(start),
            bounds=(np.log(bounds[0]), np.log(bounds[1])),
            diff_step=1e-4,
        )
        for start in initial
    ]
    best = min(fits, key=lambda fit: float(fit.fun @ fit.fun))
    n, re_kpc = np.exp(best.x)
    return {"n": float(n), "re_kpc": float(re_kpc), "chi2": float(best.fun @ best.fun)}


def contrast_draws(oii0, *, n_draws, seed):
    """Equal-weight mean log line contrasts of several fibre groups.

    ``oii0[b][g]`` holds the bootstrap line strengths of bin ``b`` and fibre
    group ``g``. For every (bin, group), in order, ``n_draws`` values are
    resampled with replacement from one ``numpy.random.default_rng(seed)``
    stream; the draw of the first (reference) group is shared by all
    contrasts of that bin. Non-positive and non-finite values become NaN and
    never enter as flux. The log contrasts are averaged over bins with equal
    weight. Returns the finite rows ``(n_valid, n_groups)`` and the number of
    rows dropped.
    """
    if not len(oii0) or not len(oii0[0]):
        raise ValueError("at least one bin and one group are required")
    rng = np.random.default_rng(seed)
    n_bins, n_groups = len(oii0), len(oii0[0])
    log_draws = np.zeros((n_draws, n_groups))
    for per_bin in oii0:
        if len(per_bin) != n_groups:
            raise ValueError("every bin must hold all groups")
        sampled = []
        for values in per_bin:
            values = np.asarray(values)
            v = values[rng.integers(0, len(values), size=n_draws)]
            sampled.append(np.where((v > 0) & np.isfinite(v), v, np.nan))
        sampled = np.column_stack(sampled)
        log_draws += np.log10(sampled / sampled[:, [0]]) / float(n_bins)
    valid = np.all(np.isfinite(log_draws), axis=1)
    return log_draws[valid], int((~valid).sum())


def aperture_estimate(
    oii0,
    *,
    z,
    counts,
    diameter,
    cosmology,
    n_draws,
    seed,
    initial,
    bounds,
    seeing,
    order,
):
    """Missing line fraction of the full sample from survey contrasts.

    The bootstrap contrasts of each fibre group against the reference group
    give the median ratios and the covariance of the two log contrasts; a
    circular Sersic profile with free ``n`` and ``R_e`` is fitted to them at
    the angular scale of redshift ``z``, and the enclosed fraction is averaged
    over the fibre diameters with the sample ``counts`` as weights. Returns
    the missing fraction, its logarithmic correction and the fit inputs.
    """
    samples, n_invalid = contrast_draws(oii0, n_draws=n_draws, seed=seed)
    ratios = np.percentile(10**samples, [16, 50, 84], axis=0)
    covariance = np.cov(samples[:, 1:], rowvar=False)
    scale = float(cosmology.kpc_proper_per_arcmin(z).value / 60.0)
    fit = fit_profile(
        diameter,
        ratios[1],
        covariance,
        scale=scale,
        initial=initial,
        bounds=bounds,
        seeing=seeing,
        order=order,
    )
    missing, dex = missing_fraction(
        diameter,
        counts,
        re_arcsec=fit["re_kpc"] / scale,
        n=fit["n"],
        seeing=seeing,
        order=order,
    )
    return {
        "missing_fraction": float(missing),
        "missing_dex": float(dex),
        "fit": fit,
        "kpc_per_arcsec": scale,
        "ratio_p16_p50_p84": ratios,
        "covariance": covariance,
        "n_samples": int(len(samples)),
        "n_invalid": n_invalid,
    }

"""Sample diagnostics: repeat offsets, band rates, A_V and paired deltas.

Positional matches use a unique nearest neighbor. The redshift test is
``|z_desi - z_sdss| / (1 + z_sdss)``, strict. W3/W4 rates count rows whose
status is an upper limit or a blend upper limit; status strings come from
``qsokit.sed.censoring``.
"""

from __future__ import annotations

import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord, search_around_sky
from qsokit.errors import ContractError
from qsokit.sed.censoring import BLEND_UPPER, UPPER_LIMIT

from hotdust_clock.sample.chi2 import chi2_mask
from hotdust_clock.sample.gates import cf_floor_mask


def finite_percentiles(values) -> dict:
    """Median and 16th/84th percentiles of the finite values."""
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return {"n": 0, "median": None, "p16": None, "p84": None}
    return {
        "n": int(x.size),
        "median": float(np.median(x)),
        "p16": float(np.percentile(x, 16)),
        "p84": float(np.percentile(x, 84)),
    }


def one_to_one_match(
    ra_desi,
    dec_desi,
    ra_sdss,
    dec_sdss,
    *,
    radius_arcsec: float,
) -> np.ndarray:
    """SDSS index for each DESI row, or -1 when the pair is not unique.

    The nearest SDSS source must lie at or within ``radius_arcsec``, that
    DESI source must have exactly one SDSS neighbor inside the radius, and
    that SDSS source must have exactly one DESI neighbor inside the radius.
    """
    ra_desi = np.asarray(ra_desi, dtype=float)
    dec_desi = np.asarray(dec_desi, dtype=float)
    ra_sdss = np.asarray(ra_sdss, dtype=float)
    dec_sdss = np.asarray(dec_sdss, dtype=float)
    n_desi = ra_desi.size
    out = np.full(n_desi, -1, dtype=np.int32)
    if n_desi == 0 or ra_sdss.size == 0:
        return out
    desi = SkyCoord(ra_desi * u.deg, dec_desi * u.deg)
    sdss = SkyCoord(ra_sdss * u.deg, dec_sdss * u.deg)
    nearest, separation, _ = desi.match_to_catalog_sky(sdss)
    link_desi, link_sdss, _, _ = search_around_sky(desi, sdss, radius_arcsec * u.arcsec)
    n_sdss_for_desi = np.bincount(link_desi, minlength=n_desi)
    n_desi_for_sdss = np.bincount(link_sdss, minlength=ra_sdss.size)
    within = separation.arcsec <= float(radius_arcsec)
    unique = within & (n_sdss_for_desi == 1) & (n_desi_for_sdss[nearest] == 1)
    out[unique] = nearest[unique].astype(np.int32)
    return out


def repeat_redshift_ok(z_desi, z_sdss, *, dz_norm_max: float) -> np.ndarray:
    """Strict ``|z_desi - z_sdss| / (1 + z_sdss) < dz_norm_max``."""
    z_desi = np.asarray(z_desi, dtype=float)
    z_sdss = np.asarray(z_sdss, dtype=float)
    return np.abs(z_desi - z_sdss) / (1.0 + z_sdss) < float(dz_norm_max)


def repeat_offsets(delta_log_l5100, delta_log_cf, delta_log_mbh, *, keep) -> dict:
    """Percentiles of DESI-minus-SDSS offsets on the rows ``keep`` selects."""
    keep = np.asarray(keep, dtype=bool)
    l5100 = np.asarray(delta_log_l5100, dtype=float)[keep]
    cf = np.asarray(delta_log_cf, dtype=float)[keep]
    mbh = np.asarray(delta_log_mbh, dtype=float)[keep]
    return {
        "n": int(keep.sum()),
        "delta_log_l5100": finite_percentiles(l5100),
        "delta_log_cf": finite_percentiles(cf),
        "delta_log_mbh": finite_percentiles(mbh),
    }


def censored_fraction(status, mask) -> dict:
    """Fraction of ``mask`` whose status is an upper limit or a blend upper limit."""
    labels = np.asarray(status)
    keep = np.asarray(mask, dtype=bool)
    if labels.shape != keep.shape:
        raise ContractError(
            f"status shape {labels.shape} does not match mask shape {keep.shape}"
        )
    censored = keep & np.isin(labels, (UPPER_LIMIT, BLEND_UPPER))
    n = int(keep.sum())
    n_censored = int(censored.sum())
    return {
        "n": n,
        "n_censored": n_censored,
        "n_upper_limit": int((keep & (labels == UPPER_LIMIT)).sum()),
        "n_blend_upper": int((keep & (labels == BLEND_UPPER)).sum()),
        "fraction": (n_censored / n) if n else None,
    }


def successful_fit_mask(success, chi2, nband, av, l_dust) -> np.ndarray:
    """Successful fit with finite chi-squared, band count, A_V and dust luminosity."""
    return (
        np.asarray(success, dtype=bool)
        & np.isfinite(chi2)
        & np.isfinite(nband)
        & (np.asarray(nband, dtype=float) > 0)
        & np.isfinite(av)
        & np.isfinite(l_dust)
        & (np.asarray(l_dust, dtype=float) > 0)
    )


def av_exclusion_rate(av, eligible, *, av_max: float) -> dict:
    """Fraction of ``eligible`` rows with ``av >= av_max``.

    ``eligible`` is the comparison sample before the A_V cut. Equality fails
    the strict ``av < av_max`` gate.
    """
    values = np.asarray(av, dtype=float)
    keep = np.asarray(eligible, dtype=bool)
    excluded = keep & (values >= float(av_max))
    n = int(keep.sum())
    n_excluded = int(excluded.sum())
    return {
        "n_eligible": n,
        "n_excluded": n_excluded,
        "fraction": (n_excluded / n) if n else None,
    }


def quality_pass(
    success,
    av,
    chi2,
    log_cf,
    survey,
    *,
    av_max: float,
    log_cf_min: float,
    chi2_thresholds,
) -> np.ndarray:
    """SED quality and the covering-factor floor, the paired-diagnostic pass."""
    av = np.asarray(av, dtype=float)
    chi2 = np.asarray(chi2, dtype=float)
    return (
        np.asarray(success, dtype=bool)
        & np.isfinite(av)
        & (av < float(av_max))
        & chi2_mask(chi2, survey, thresholds=chi2_thresholds)
        & cf_floor_mask(log_cf, log_cf_min=log_cf_min)
    )


def quality_reject_counts(
    success,
    av,
    chi2,
    log_cf,
    survey,
    *,
    av_max: float,
    log_cf_min: float,
    chi2_thresholds,
) -> dict[str, int]:
    """Sequential reject counts: success, then A_V, then chi-squared, then CF.

    A row is counted at the first gate it fails.
    """
    ok_success = np.asarray(success, dtype=bool)
    av = np.asarray(av, dtype=float)
    chi2 = np.asarray(chi2, dtype=float)
    log_cf = np.asarray(log_cf, dtype=float)
    out = {"not_success": int((~ok_success).sum())}
    av_ok = np.isfinite(av) & (av < float(av_max))
    rest = ok_success
    out["av_ge_max"] = int((rest & ~av_ok).sum())
    rest = rest & av_ok
    chi_ok = chi2_mask(chi2, survey, thresholds=chi2_thresholds)
    out["chi2_gate"] = int((rest & ~chi_ok).sum())
    rest = rest & chi_ok
    cf_ok = cf_floor_mask(log_cf, log_cf_min=log_cf_min)
    out["cf_floor"] = int((rest & ~cf_ok).sum())
    return out


def paired_delta_stats(delta) -> dict:
    """Median, 16th/84th percentiles, mean and standard deviation."""
    x = np.asarray(delta, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return {"n": 0}
    return {
        "n": int(x.size),
        "median": float(np.median(x)),
        "p16": float(np.percentile(x, 16)),
        "p84": float(np.percentile(x, 84)),
        "mean": float(np.mean(x)),
        "std": float(np.std(x)),
    }


def both_pass_delta(delta_x, delta_y, pass_x, pass_y) -> dict:
    """Paired-delta percentiles on rows where both sides pass."""
    both = np.asarray(pass_x, dtype=bool) & np.asarray(pass_y, dtype=bool)
    y = np.asarray(delta_y, dtype=float)[both]
    x = np.asarray(delta_x, dtype=float)[both]
    stats = paired_delta_stats(y - x)
    stats["n_pass_x_not_y"] = int(
        (np.asarray(pass_x, dtype=bool) & ~np.asarray(pass_y, dtype=bool)).sum()
    )
    return stats

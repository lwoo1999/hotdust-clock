"""Composite spectra and emission-line star-formation estimates."""

from __future__ import annotations

import numpy as np
from qsokit.constants import SFR_OII_CAL
from qsokit.spectra.composite import (
    median_composite_from_indices,
    sigma_pix_from_bootstraps,
)
from qsokit.spectra.lines import (
    fluxes_from_params,
    get_line_args,
    initial_fit,
    run_mcmc,
)


def bootstrap_composites(spectra, *, n_bootstrap: int, bin_id: int, seed_offset: int):
    """Return the full median, resampled medians and per-pixel uncertainty."""
    spectra = np.asarray(spectra)
    n = spectra.shape[0]
    if n < 2 or n_bootstrap < 2:
        raise ValueError("at least two spectra and bootstrap samples are required")
    rng = np.random.default_rng(bin_id + seed_offset)
    draws = [rng.choice(n, size=n, replace=True) for _ in range(n_bootstrap)]
    composites = np.array(
        [np.nanmedian(spectra[idx, 0], axis=0) for idx in draws], dtype=np.float32
    )
    sigma, valid, floor, n_floored = sigma_pix_from_bootstraps(composites)
    full = median_composite_from_indices(spectra, np.arange(n))
    return full, composites, sigma, valid, floor, n_floored


def fit_composite(flux, err, p0s, *, n_walkers, n_steps, discard, thin):
    """Fit one bootstrap composite using the shared emission-line model."""
    line_args = get_line_args(flux, err)
    p0 = initial_fit(line_args, p0s)
    return run_mcmc(
        line_args, p0, n_walkers=n_walkers, n_steps=n_steps, discard=discard, thin=thin
    )


def summarize_chains(chains, log_cf, l3000, n, *, r_fid):
    """Reduce chains by posterior median followed by bootstrap percentiles.

    ``chains`` is ``(n_bins, n_bootstrap, n_samples, 10)``. Each line flux and
    the SFR are evaluated per posterior sample, reduced to the median of each
    bootstrap chain, then summarized by the 16th/50th/84th percentiles across
    bootstraps (``sfr_percentiles``; ``sfr``, ``lo`` and ``hi`` are the
    median and the distances to the outer percentiles).
    """
    from qsokit.spectra.lines import process_mcmc_chain

    chains = np.asarray(chains)
    flux_oii, flux_nevn, flux_nevb, oii0 = process_mcmc_chain(chains, nlr_r_fid=r_fid)
    samples = fluxes_from_params(chains, nlr_r_fid=r_fid)[3]
    sfr_samples = SFR_OII_CAL * samples * np.asarray(l3000)[:, None, None]
    percs = np.nanpercentile(
        np.nanmedian(sfr_samples, axis=-1), [16, 50, 84], axis=-1
    ).T
    sfr = percs[:, 1]
    return dict(
        log_cf=np.asarray(log_cf),
        l3000=np.asarray(l3000),
        n=np.asarray(n),
        flux_oii=flux_oii,
        flux_nevn=flux_nevn,
        flux_nevb=flux_nevb,
        oii0=oii0,
        sfr=sfr,
        lo=sfr - percs[:, 0],
        hi=percs[:, 2] - sfr,
        sfr_percentiles=percs,
    )


def line_figure_draws(chain, *, n_draws, seed):
    """Posterior draws shown in the line-decomposition figure.

    The chain of one bin is flattened over bootstraps and samples; ``n_draws``
    rows (or all of them, if fewer) are taken without replacement with
    ``numpy.random.default_rng(seed)``. Returns the flat indices and the rows.
    """
    chain = np.asarray(chain)
    flat = np.reshape(chain, (-1, chain.shape[-1]))
    n = int(flat.shape[0])
    idx = np.random.default_rng(seed).choice(n, min(int(n_draws), n), replace=False)
    return idx, np.asarray(flat[idx])


def sfr_at_ratio(flux_oii, flux_nevn, oii0_fid, l3000, *, ratio, r_fid):
    """Re-evaluate the line-subtraction ratio using saved flux percentiles."""
    fo, fn, f0 = [np.asarray(x, dtype=float) for x in (flux_oii, flux_nevn, oii0_fid)]
    so = 0.5 * (fo[:, 2] - fo[:, 0])
    sn = 0.5 * (fn[:, 2] - fn[:, 0])
    s0 = 0.5 * (f0[:, 2] - f0[:, 0])
    cov = so**2 + r_fid**2 * sn**2 - s0**2
    med = f0[:, 1] + (r_fid - ratio) * fn[:, 1]
    var = np.clip(so**2 + ratio**2 * sn**2 - 2.0 * ratio * cov, 1e-30, None)
    scale = SFR_OII_CAL * np.asarray(l3000, dtype=float)
    return scale * med, scale * np.sqrt(var)


def bootstrap_members(bundle, source_ids, *, n_bootstrap, bin_id, seed_offset):
    """Bootstrap the explicitly identified members of one spectral bin."""
    ids = list(source_ids)
    if len(ids) != len(set(ids)) or len(bundle.ids) != len(set(bundle.ids)):
        raise ValueError("source identifiers must be unique")
    selected = bundle.restrict(ids)
    return bootstrap_composites(
        selected.data, n_bootstrap=n_bootstrap, bin_id=bin_id, seed_offset=seed_offset
    )


def fit_bootstraps(
    composites, sigma, p0s, *, n_walkers, n_steps, discard, thin, map_function
):
    """Fit valid bootstrap composites through a caller-supplied map executor."""
    from functools import partial

    composites = np.asarray(composites)
    valid = np.isfinite(composites).all(axis=1)
    effective_discard = discard if n_steps > discard else max(0, n_steps // 3)
    n_flat = n_walkers * max(n_steps - effective_discard, 1) // thin
    worker = partial(
        _fit_bootstrap,
        sigma=sigma,
        p0s=p0s,
        n_walkers=n_walkers,
        n_steps=n_steps,
        discard=discard,
        thin=thin,
        n_flat=n_flat,
    )
    chains = np.full((len(composites), n_flat, 10), np.nan)
    chains[valid] = list(map_function(worker, composites[valid]))
    return chains


def _fit_bootstrap(flux, *, sigma, p0s, n_walkers, n_steps, discard, thin, n_flat):
    try:
        return fit_composite(
            np.asarray(flux, dtype=np.float64),
            sigma,
            p0s,
            n_walkers=n_walkers,
            n_steps=n_steps,
            discard=discard,
            thin=thin,
        )
    except Exception:
        return np.full((n_flat, 10), np.nan)

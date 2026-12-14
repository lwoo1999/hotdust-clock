"""Host stellar mass perturbations and mass-conditioned attenuation."""

from __future__ import annotations

import hashlib

import numpy as np
from qsokit.physics.extinction import interp_linear_ends
from qsokit.sed.linear import BandMeasurement

from hotdust_clock.attenuation import garn_best_av


def mass_center(log_mbh, z, *, anchor_mass, anchor_mbh, gamma, slope, mass_offset):
    """Stellar-mass center on the injection scale."""
    x = np.asarray(log_mbh, dtype=float)
    z = np.asarray(z, dtype=float)
    if not (np.isfinite(x).all() and np.isfinite(z).all()) or np.any(z < 0):
        raise ValueError("finite mass and nonnegative redshift required")
    return (
        anchor_mass + (x - anchor_mbh - gamma * np.log10(1 + z)) / slope + mass_offset
    )


def source_normal(source_id: str, draw_id: int, *, seed: int) -> float:
    """Stable Gaussian perturbation keyed by source and draw."""
    if not source_id or draw_id < 0:
        raise ValueError("source_id and nonnegative draw_id required")
    payload = f"host-injection-v1|{seed}|{source_id}|{draw_id}".encode()
    entropy = int.from_bytes(hashlib.sha256(payload).digest()[:16], "big")
    return float(np.random.Generator(np.random.PCG64(entropy)).standard_normal())


def mass_to_reference(log_mstar, z, *, gamma, slope, z_ref):
    """Standardize stellar masses to a common redshift."""
    mass, z = np.asarray(log_mstar, dtype=float), np.asarray(z, dtype=float)
    if (
        not (np.isfinite(mass).all() and np.isfinite(z).all())
        or np.any(z < 0)
        or z_ref < 0
    ):
        raise ValueError("finite mass and nonnegative redshift required")
    return mass + (gamma / slope) * (np.log10(1 + z) - np.log10(1 + z_ref))


def mapped_reference(median_masses, optical_cf, fir_cf, fir_sfr, *, reference_mass):
    """Map per-draw bin masses to fixed FIR coordinates and average attenuation."""
    masses = np.asarray(median_masses, dtype=float)
    if masses.ndim != 2 or masses.shape[1] != len(optical_cf):
        raise ValueError("mass draws must align with the optical bins")
    mapped = np.asarray([interp_linear_ends(fir_cf, optical_cf, row) for row in masses])
    av = np.asarray([garn_best_av(fir_sfr, log_mstar=row)[0] for row in mapped])
    mean_av = np.mean(av, axis=0)
    grey = garn_best_av(fir_sfr, log_mstar=reference_mass)[0]
    return {
        "mapped_mass": mapped,
        "av_draws": av,
        "av_mean": mean_av,
        "av_grey": grey,
        "delta": mean_av - grey,
    }


class ShiftedBandMeasurement(BandMeasurement):
    """A censored measurement with a signed shifted threshold."""

    def __post_init__(self):
        if self.kind != "upper_limit":
            super().__post_init__()
            return
        if self.limit_nsigma is None or not np.isfinite(self.limit_nsigma):
            raise ValueError("shifted threshold must be finite")
        BandMeasurement(
            band=self.band,
            fnu_jy=self.fnu_jy,
            sigma_stat_jy=self.sigma_stat_jy,
            cal_version=self.cal_version,
            source=self.source,
            kind=self.kind,
            cal_frac=self.cal_frac,
            ph_qual=self.ph_qual,
            cc_flag=self.cc_flag,
            limit_nsigma=3.0,
        )


def inject_photometry(phot, host_jy):
    """Add a signed host fluctuation without changing photometry classifications."""
    import dataclasses

    from qsokit.sed.linear import SourcePhotometry

    host = np.asarray(host_jy, dtype=float)
    if host.shape != (len(phot.bands),) or not np.isfinite(host).all():
        raise ValueError("host fluxes must be finite and aligned to bands")
    if not host.any():
        return phot
    bands = []
    for band, delta in zip(phot.bands, host, strict=True):
        updates = {"fnu_jy": float(band.fnu_jy + delta)}
        if band.kind == "upper_limit":
            bands.append(
                ShiftedBandMeasurement(
                    band=band.band,
                    fnu_jy=updates["fnu_jy"],
                    sigma_stat_jy=band.sigma_stat_jy,
                    cal_version=band.cal_version,
                    source=band.source,
                    kind=band.kind,
                    cal_frac=band.cal_frac,
                    ph_qual=band.ph_qual,
                    cc_flag=band.cc_flag,
                    limit_nsigma=float(
                        (band.limit_nsigma * band.sigma_stat_jy + delta)
                        / band.sigma_stat_jy
                    ),
                )
            )
            continue
        elif band.kind not in ("gaussian", "blend_upper"):
            raise ValueError(f"unsupported measurement kind {band.kind}")
        bands.append(dataclasses.replace(band, **updates))
    return SourcePhotometry(source_id=phot.source_id, z=phot.z, bands=tuple(bands))


def _refit_one(item, *, fit_one):
    source, flux = item
    return source.source_id, fit_one(inject_photometry(source, flux))


def refit_sources(sources, host_fluxes, fit_one, *, map_function):
    """Yield source-keyed fits from a caller-supplied checkpointable executor."""
    from functools import partial

    ids = [source.source_id for source in sources]
    if len(ids) != len(set(ids)) or set(ids) != set(host_fluxes):
        raise ValueError("host fluxes must match unique source identifiers")
    items = ((source, host_fluxes[source.source_id]) for source in sources)
    yield from map_function(partial(_refit_one, fit_one=fit_one), items)


def perturbed_host_flux(
    expected_flux, source_id, draw_id, *, seed, sigma_dex, multiplier
):
    """Return the signed photometric perturbation for a host-mass draw."""
    expected = np.asarray(expected_flux, dtype=float)
    if not np.isfinite(expected).all() or np.any(expected < 0) or multiplier < 0:
        raise ValueError("host reference and multiplier must be finite and nonnegative")
    latent = 0.0 if draw_id is None else source_normal(source_id, draw_id, seed=seed)
    factor = multiplier * 10.0 ** (sigma_dex * latent)
    return (factor - 1.0) * expected


def template_per_mass(
    wave_um,
    native_wave_a,
    native_flux,
    *,
    g_kernel,
    r_kernel,
    bell_a,
    bell_b,
    solar_lnu_r,
    c_cm_s,
):
    """Normalize an SSP template using synthetic g-r color and r-band mass-to-light."""
    wave = np.asarray(native_wave_a, dtype=float)
    flux = np.asarray(native_flux, dtype=float)
    native_um = wave / 1e4
    fnu = flux * wave**2
    g = g_kernel.mean_fnu(native_um, fnu)
    r = r_kernel.mean_fnu(native_um, fnu)
    color = float(-2.5 * np.log10(g) + 2.5 * np.log10(r))
    ml = float(10.0 ** (bell_a + bell_b * color))
    target = np.asarray(wave_um, dtype=float)
    interpolated = np.exp(
        np.interp(np.log(target), np.log(native_um), np.log(np.clip(fnu, 1e-300, None)))
    )
    return interpolated / r * (solar_lnu_r / ml) * (c_cm_s / (target * 1e-4))


def host_band_flux(template, z, kernels, *, cosmology):
    """Evaluate per-mass rest-frame luminosity in observed photometric bands."""
    from qsokit.sed.photon import fnu_jy_from_lambda_l_lambda

    values = []
    for kernel in kernels:
        wavelength = kernel.wavelength_um
        luminosity = template(wavelength / (1.0 + z))
        fnu = fnu_jy_from_lambda_l_lambda(luminosity, z, wavelength, cosmo=cosmology)
        values.append(kernel.mean_fnu(wavelength, fnu))
    return np.asarray(values)


def mass_bin_medians(
    draw_tables, *, mass_column, n_bins, gamma, slope, z_ref, mass_offset
):
    """Re-rank each source-keyed draw and return reference-scale bin medians."""
    from hotdust_clock.sample.bins import assign_oii
    from hotdust_clock.sample.table import SOURCE_ID, Z

    reference_ids = None
    medians = []
    for frame in draw_tables:
        ids = frame[SOURCE_ID]
        if ids.duplicated().any():
            raise ValueError("each draw must have unique source identifiers")
        current = frozenset(ids)
        if reference_ids is not None and current != reference_ids:
            raise ValueError("draws must contain the same source identifiers")
        reference_ids = current
        labels = assign_oii(frame, mask=np.ones(len(frame), dtype=bool), n_bins=n_bins)
        mass = (
            mass_to_reference(
                frame[mass_column].to_numpy(),
                frame[Z].to_numpy(),
                gamma=gamma,
                slope=slope,
                z_ref=z_ref,
            )
            - mass_offset
        )
        if any(not np.any(labels == i) for i in range(n_bins)):
            raise ValueError("each ranked bin must contain a source")
        medians.append([float(np.median(mass[labels == i])) for i in range(n_bins)])
    if not medians:
        raise ValueError("at least one draw is required")
    return np.asarray(medians)


# One parsec in cm; the template normalisation uses this exact value.
PC_CM = 3.0856775814913673e18


def read_ssp_template(path):
    """Read a gzipped two-column SSP spectrum: wavelength (Angstrom), flux.

    Lines starting with ``#`` are comments. The flux normalisation is
    arbitrary; ``template_per_mass`` fixes it.
    """
    import gzip

    with gzip.open(path, "rt") as fh:
        lines = [line for line in fh if not line.startswith("#")]
    table = np.array([line.split() for line in lines], dtype=float)
    if table.ndim != 2 or table.shape[1] < 2 or len(table) < 2:
        raise ValueError(f"{path}: not a two-column spectrum")
    return table[:, 0], table[:, 1]


def solar_lnu(abs_mag_ab):
    """Solar luminosity density (erg/s/Hz) for an AB absolute magnitude."""
    flux_10pc = 3631.0e-23 * 10.0 ** (-0.4 * abs_mag_ab)
    return 4.0 * np.pi * (10.0 * PC_CM) ** 2 * flux_10pc


def refit_ranks(baseline, refits, *, bin_column, n_bins):
    """Re-rank one population with host-injected SED refits.

    ``baseline`` has one row per member: ``source_id``, ``z``, ``log_mbh``
    and the original bin ``bin_column``. ``refits`` holds one draw:
    ``source_id``, ``status``, ``log_cf``, ``log_l5100``. A member enters the
    new ranking when its refit has ``status == "ok"`` and finite ``log_cf``
    and ``log_l5100``; the CF_k regression is refitted on exactly those rows,
    with the refitted L5100, and they are split into ``n_bins`` equal-count
    bins. Returns the joined table (baseline order; ``log_cf_k`` and ``rank``
    are NaN / -1 for other rows) and the retention of the original top bin.
    """
    from qsokit.binning import bin_equal_n
    from qsokit.cf import residual_cf_k
    from qsokit.table import SourceTable

    from hotdust_clock.sample.table import LOG_MBH, SOURCE_ID, Z

    if baseline[SOURCE_ID].duplicated().any() or refits[SOURCE_ID].duplicated().any():
        raise ValueError("source identifiers must be unique")
    labels = baseline[bin_column].to_numpy()
    if np.any((labels < 0) | (labels >= n_bins)):
        raise ValueError("baseline rows must all carry a bin")
    new = refits.loc[
        refits[SOURCE_ID].isin(set(baseline[SOURCE_ID])),
        [SOURCE_ID, "status", "log_cf", "log_l5100"],
    ]
    joined = baseline[[SOURCE_ID, Z, LOG_MBH, bin_column]].merge(
        new.rename(columns={"log_cf": "refit_log_cf", "log_l5100": "refit_log_l5100"}),
        on=SOURCE_ID,
        how="left",
        validate="1:1",
    )
    y = joined["refit_log_cf"].to_numpy(dtype=float)
    x = joined["refit_log_l5100"].to_numpy(dtype=float)
    finite = np.isfinite(y) & np.isfinite(x) & joined["status"].eq("ok").to_numpy()
    if finite.sum() < 4:
        raise ValueError("too few successful refits to regress CF_k")
    log_cf_k = np.full(len(joined), np.nan)
    log_cf_k[finite], _ = residual_cf_k(
        y[finite],
        x[finite],
        joined[Z].to_numpy(dtype=float)[finite],
        joined[LOG_MBH].to_numpy(dtype=float)[finite],
    )
    joined["refit_finite"] = finite
    joined["log_cf_k"] = log_cf_k
    joined["rank"] = bin_equal_n(
        SourceTable(joined), mask=finite, key="log_cf_k", n_bins=n_bins
    )
    top = labels == n_bins - 1
    retained = top & (joined["rank"].to_numpy() == n_bins - 1)
    return joined, {
        "n_members": int(len(joined)),
        "n_finite": int(finite.sum()),
        "n_original_top": int(top.sum()),
        "n_top_retained": int(retained.sum()),
    }

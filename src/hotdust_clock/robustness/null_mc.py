"""Garn & Best null: a synthetic [O II] sequence on the reference relation.

The [O II] values are constructed so that the production interpolation and
SFR ratio recover the reference A_V exactly before noise is added; the FIR
values keep the measured luminosities and their Monte Carlo draws. The
simulated sequences then show how much of the observed offset from the
reference relation measurement noise alone can produce.

The archived experiments draw one random stream shared by three blocks: the
propagation of both measured tracers, a zero-centred sensitivity of the
redshift shift, and the null itself. ``run_experiments`` replays them in that
order, because the null draws are part of the archived output.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from qsokit.constants import AOII_TO_AV
from qsokit.physics.extinction import interp_linear_ends

from hotdust_clock.attenuation import Sequence, av_with_linear_ends, garn_best_av

K = 2.5 * AOII_TO_AV
CLOSURE_TOL = 1e-9


@dataclass(frozen=True)
class NullExperiment:
    """Simulated draws and the frequencies of the pre-registered statistics."""

    log_sfr_fir: np.ndarray
    av: np.ndarray
    log_sfr_oii_fake: np.ndarray
    observed_residual: np.ndarray
    frequencies: dict[str, float]


@dataclass(frozen=True)
class Propagation:
    """Draws of both measured tracers through the same operator."""

    log_sfr_fir: np.ndarray
    av: np.ndarray


@dataclass(frozen=True)
class NullExperiments:
    """Everything one seeded run produces, in the archived draw order."""

    propagation: dict[str, Propagation]
    zshift_draws: np.ndarray
    null: dict[str, NullExperiment]


def log_errors(seq: Sequence) -> tuple[np.ndarray, np.ndarray]:
    """Lower and upper 16th-84th errors of a sequence in dex."""
    log_sfr = np.log10(np.asarray(seq.sfr, dtype=float))
    lo = log_sfr - np.log10(seq.sfr - seq.lo)
    hi = np.log10(seq.sfr + seq.hi) - log_sfr
    return lo, hi


def fir_ratios(lir_mc: np.ndarray, nominal_lir) -> np.ndarray:
    """Per-draw luminosity over the nominal value, one row per bin."""
    lir = np.asarray(lir_mc, dtype=float)
    nominal = np.asarray(nominal_lir, dtype=float)
    if lir.ndim != 2:
        raise ValueError("Monte Carlo luminosities must be (n_bins, n_draws)")
    if nominal.size != lir.shape[0]:
        raise ValueError("nominal luminosity count does not match the draws")
    return lir / nominal[:, None]


def resample_fir(
    ratios: np.ndarray, nominal_sfr, *, n_draws: int, rng: np.random.Generator
) -> np.ndarray:
    """Independent per-bin resampling of the saved marginal draws.

    The index matrix is drawn in one call, ``(n_draws, n_bins)``, and each
    column resamples its own bin: the draw sequence of the production
    experiment is part of its frozen output.
    """
    nominal = np.asarray(nominal_sfr, dtype=float)
    draws = int(n_draws)
    index = rng.integers(0, ratios.shape[1], size=(draws, ratios.shape[0]))
    out = np.empty((draws, ratios.shape[0]))
    for b in range(ratios.shape[0]):
        out[:, b] = nominal[b] * ratios[b, index[:, b]]
    return out


def sample_log_oii(
    log_sfr,
    lo,
    hi,
    *,
    n_draws: int,
    rng: np.random.Generator,
    coherent: bool,
) -> np.ndarray:
    """Piecewise-normal draws on the log-space left and right widths."""
    log_sfr = np.asarray(log_sfr, dtype=float)
    lo = np.asarray(lo, dtype=float)
    hi = np.asarray(hi, dtype=float)
    if coherent:
        deviate = np.repeat(rng.standard_normal((n_draws, 1)), log_sfr.size, axis=1)
    else:
        deviate = rng.standard_normal((n_draws, log_sfr.size))
    return log_sfr[None, :] + np.where(deviate < 0, lo[None, :], hi[None, :]) * deviate


def interpolation_matrix(cf_fir, cf_oii) -> np.ndarray:
    """The production operator as a matrix: [O II] grid onto the FIR grid."""
    cf_f = np.asarray(cf_fir, dtype=float)
    cf_o = np.asarray(cf_oii, dtype=float)
    matrix = np.empty((cf_f.size, cf_o.size))
    for j in range(cf_o.size):
        unit = np.zeros(cf_o.size)
        unit[j] = 1.0
        matrix[:, j] = interp_linear_ends(cf_f, cf_o, unit)
    return matrix


def null_oii_log_sequence(
    fir_sfr, cf_fir, cf_oii, *, log_mstar: float, rng_tol: float = CLOSURE_TOL
) -> tuple[np.ndarray, np.ndarray]:
    """log [O II] SFR values that put the sequence exactly on the reference.

    The map from the ten [O II] values to the eight FIR values is not
    invertible; the solution returned is the smallest correction of a smooth
    initial guess, and its zero-noise closure is asserted.
    """
    log_f = np.log10(np.asarray(fir_sfr, dtype=float))
    a_ref, _ = garn_best_av(np.asarray(fir_sfr, dtype=float), log_mstar=log_mstar)
    target = log_f - a_ref / K
    matrix = interpolation_matrix(cf_fir, cf_oii)
    cf_f = np.asarray(cf_fir, dtype=float)
    cf_o = np.asarray(cf_oii, dtype=float)
    guess = np.interp(cf_o, cf_f, target)
    correction = matrix.T @ np.linalg.solve(matrix @ matrix.T, matrix @ guess - target)
    solution = guess - correction
    closure = float(np.max(np.abs(K * (log_f - matrix @ solution) - a_ref)))
    if closure > rng_tol:
        raise RuntimeError(f"zero-noise closure failed: {closure:.3e}")
    return solution, matrix


def av_from_log_sfr(log_fir, log_oii, cf_fir, cf_oii) -> np.ndarray:
    """A_V from the interpolated [O II] SFR, one column per FIR bin."""
    log_fir = np.atleast_2d(np.asarray(log_fir, dtype=float))
    log_oii = np.atleast_2d(np.asarray(log_oii, dtype=float))
    cf_f = np.asarray(cf_fir, dtype=float)
    cf_o = np.asarray(cf_oii, dtype=float)
    return np.array(
        [
            K * (log_fir[m] - interp_linear_ends(cf_f, cf_o, log_oii[m]))
            for m in range(log_fir.shape[0])
        ]
    )


def residual_frequencies(
    residual: np.ndarray, observed: np.ndarray
) -> dict[str, float]:
    """Frequencies of the pre-registered statistics of the residual pattern."""
    resid = np.asarray(residual, dtype=float)
    obs = np.asarray(observed, dtype=float)
    obs_range = float(obs.max() - obs.min())
    all_negative = (resid < 0).all(axis=1)
    wide = (resid.max(axis=1) - resid.min(axis=1)) >= obs_range
    return {
        "lowest_bin_at_most_observed": float(np.mean(resid[:, 0] <= obs[0])),
        "all_negative": float(np.mean(all_negative)),
        "range_at_least_observed": float(np.mean(wide)),
        "mean_at_most_observed": float(np.mean(resid.mean(axis=1) <= obs.mean())),
        "all_negative_and_wide": float(np.mean(all_negative & wide)),
    }


def observed_residual(oii: Sequence, fir: Sequence, *, log_mstar: float) -> np.ndarray:
    """Measured A_V^eff minus the reference relation at the same FIR SFR."""
    _, av_observed, _, _ = av_with_linear_ends(oii, fir)
    reference, _ = garn_best_av(np.asarray(fir.sfr, dtype=float), log_mstar=log_mstar)
    return np.asarray(av_observed, dtype=float) - reference


def _propagate(
    oii: Sequence, fir: Sequence, log_oii_draws, log_fir_draws, cf_order
) -> np.ndarray:
    """A_V of every draw, with the [O II] grid interpolated onto the FIR one."""
    cf_f = np.asarray(fir.log_cf, dtype=float)
    cf_o = np.asarray(oii.log_cf, dtype=float)[cf_order]
    return av_from_log_sfr(log_fir_draws, log_oii_draws, cf_f, cf_o)


def _oii_axes(oii: Sequence):
    """[O II] CF coordinates, log SFR and its two log-space widths, ascending."""
    order = np.argsort(np.asarray(oii.log_cf, dtype=float))
    lo, hi = log_errors(oii)
    log_sfr = np.log10(np.asarray(oii.sfr, dtype=float))
    return order, log_sfr[order], lo[order], hi[order]


def run_propagation(
    oii: Sequence,
    fir: Sequence,
    lir_mc: np.ndarray,
    nominal_lir,
    *,
    n_draws: int,
    rng: np.random.Generator,
    coherent: bool,
) -> Propagation:
    """Propagate the measured FIR and [O II] sequences through the operator."""
    order, log_o, lo, hi = _oii_axes(oii)
    ratio_matrix = fir_ratios(lir_mc, nominal_lir)
    fir_draws = resample_fir(
        ratio_matrix, np.asarray(fir.sfr, dtype=float), n_draws=n_draws, rng=rng
    )
    oii_draws = sample_log_oii(
        log_o, lo, hi, n_draws=n_draws, rng=rng, coherent=coherent
    )
    log_f = np.log10(fir_draws)
    return Propagation(
        log_sfr_fir=log_f, av=_propagate(oii, fir, oii_draws, log_f, order)
    )


def zshift_sensitivity(interval, *, n_draws: int, rng: np.random.Generator):
    """Zero-centred piecewise-normal draws of the vertical shift, in dex."""
    p16, p50, p84 = (float(v) for v in interval)
    deviate = rng.standard_normal(int(n_draws))
    return np.where(deviate < 0, (p50 - p16) * deviate, (p84 - p50) * deviate)


def run_null(
    oii: Sequence,
    fir: Sequence,
    lir_mc: np.ndarray,
    nominal_lir,
    *,
    n_draws: int,
    rng: np.random.Generator,
    log_mstar: float,
    coherent: bool = False,
) -> NullExperiment:
    """Propagate both tracers under the null hypothesis."""
    cf_f = np.asarray(fir.log_cf, dtype=float)
    order, log_o, lo, hi = _oii_axes(oii)
    cf_o = np.asarray(oii.log_cf, dtype=float)[order]
    fake_log_o, _ = null_oii_log_sequence(fir.sfr, cf_f, cf_o, log_mstar=log_mstar)
    ratio_matrix = fir_ratios(lir_mc, nominal_lir)
    fir_draws = resample_fir(
        ratio_matrix, np.asarray(fir.sfr, dtype=float), n_draws=n_draws, rng=rng
    )
    oii_draws = sample_log_oii(
        fake_log_o, lo, hi, n_draws=n_draws, rng=rng, coherent=coherent
    )
    log_f_draws = np.log10(fir_draws)
    av = av_from_log_sfr(log_f_draws, oii_draws, cf_f, cf_o)
    reference, _ = garn_best_av(fir_draws, log_mstar=log_mstar)
    residual = av - reference
    observed = observed_residual(oii, fir, log_mstar=log_mstar)
    return NullExperiment(
        log_sfr_fir=log_f_draws,
        av=av,
        log_sfr_oii_fake=fake_log_o,
        observed_residual=observed,
        frequencies=residual_frequencies(residual, observed),
    )


def run_experiments(
    oii: Sequence,
    fir: Sequence,
    lir_mc: np.ndarray,
    nominal_lir,
    *,
    n_draws: int,
    seed: int,
    log_mstar: float,
    zshift_interval,
) -> NullExperiments:
    """The archived draw sequence: propagation, shift sensitivity, then null.

    One generator feeds all three blocks, in this order, because the archived
    null draws are the outcome of that sequence. The shift sensitivity is an
    accepted sensitivity of the vertical shift, kept in the stream so that the
    null draws are the archived ones.
    """
    rng = np.random.default_rng(int(seed))
    propagation = {}
    for case in ("independent", "coherent"):
        propagation[case] = run_propagation(
            oii,
            fir,
            lir_mc,
            nominal_lir,
            n_draws=n_draws,
            rng=rng,
            coherent=case == "coherent",
        )
    shift = zshift_sensitivity(zshift_interval, n_draws=n_draws, rng=rng)
    order, log_o, lo, hi = _oii_axes(oii)
    ratio_matrix = fir_ratios(lir_mc, nominal_lir)
    fir_draws = resample_fir(
        ratio_matrix,
        np.asarray(fir.sfr, dtype=float),
        n_draws=n_draws,
        rng=rng,
    ) * np.power(10.0, shift[:, None])
    oii_draws = sample_log_oii(log_o, lo, hi, n_draws=n_draws, rng=rng, coherent=False)
    _propagate(oii, fir, oii_draws, np.log10(fir_draws), order)
    null = {}
    for case in ("independent", "coherent"):
        null[case] = run_null(
            oii,
            fir,
            lir_mc,
            nominal_lir,
            n_draws=n_draws,
            rng=rng,
            log_mstar=log_mstar,
            coherent=case == "coherent",
        )
    return NullExperiments(propagation=propagation, zshift_draws=shift, null=null)


def joint_regions(av: np.ndarray, log_sfr_fir: np.ndarray, *, level: float = 0.68):
    """68 per cent joint regions of the null clouds, one per bin.

    Each region is the covariance of the draws and the empirical Mahalanobis
    radius at ``level``; the figure draws it as an ellipse.
    """
    log_f = np.asarray(log_sfr_fir, dtype=float)
    av = np.asarray(av, dtype=float)
    if log_f.shape != av.shape:
        raise ValueError("draw arrays disagree")
    out = []
    for b in range(log_f.shape[1]):
        draws = np.column_stack([log_f[:, b], av[:, b]])
        center = np.median(draws, axis=0)
        cov = np.cov(draws, rowvar=False)
        delta = draws - center
        d2 = np.einsum("ni,ij,nj->n", delta, np.linalg.inv(cov), delta)
        out.append(
            {
                "bin": b,
                "center": center,
                "covariance": cov,
                "radius_squared": float(np.quantile(d2, level)),
            }
        )
    return out

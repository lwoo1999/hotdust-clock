"""Modified-blackbody plus AGN-template fits of the stacked FIR photometry."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from qsokit.fir.estimators import bolometric_flux_from_inverse_lbol, estimate_B
from qsokit.fir.mbb import (
    ALL_BANDS_9,
    band_ok,
    fit_one_bin_9band_agn_template_zmix,
    luminosities,
    sed_flux_mjy_members,
)

from hotdust_clock.fir.bands import (
    BAND_INDEX,
    HATLAS_BANDS,
    N_BANDS,
    WISE_BANDS,
    BandSample,
    bin_flux_err,
)

MBB_COLUMNS = (
    "bin",
    "n",
    "Td",
    "logMd",
    "log10_A_agn",
    "LIR",
    "LFIR",
    "LIR_err_lo",
    "LIR_err_hi",
    "chi2",
    "dof",
    "n_ok",
)


@dataclass(frozen=True)
class MbbRow:
    """Best-fit cold dust of one bin; luminosities in solar units."""

    bin: int
    n: int
    td: float
    log_md: float
    log10_a_agn: float
    lir: float
    lfir: float
    lir_err_lo: float
    lir_err_hi: float
    chi2: float
    dof: int
    n_ok: int


@dataclass(frozen=True)
class CampaignFit:
    rows: tuple[MbbRow, ...]
    lir_mc: np.ndarray  # (n_bins, n_mc), NaN where a draw failed


@dataclass(frozen=True)
class BinInputs:
    """Nine-band stacked photometry of one bin and its per-band members.

    ``flux``/``err`` in mJy (masked bands are NaN); ``samples``, ``weights``
    and ``w_bol`` hold, per band, the member redshifts, inverse-bolometric
    weights and bolometric-flux weights of estimator B.
    """

    flux: np.ndarray
    err: np.ndarray
    fit_err: np.ndarray
    samples: list
    weights: list
    w_bol: list


def bin_inputs(
    phot_rows: list[dict],
    wise_band,
    pacs_sample: tuple[BandSample, ...],
    b: int,
    *,
    cosmo,
    estimator: str,
    mask_bands: tuple[str, ...] = (),
) -> BinInputs:
    """Assemble the fit inputs of bin ``b`` from the stacking products."""
    flux, err = bin_flux_err(phot_rows, b)
    fit_err = err.copy()
    if wise_band.w4_estimator != f"unwise_stack_{estimator}":
        raise ValueError(
            f"bin {b}: W4 estimator {wise_band.w4_estimator!r} is not the requested "
            f"{estimator!r}"
        )
    flux[:4] = wise_band.flux4
    err[:4] = wise_band.err4
    fit_err[:4] = wise_band.err4
    samples = list(wise_band.z_lists) + [s.z for s in pacs_sample]
    weights = list(wise_band.w_lists) + [s.weight for s in pacs_sample]
    if len(samples) != N_BANDS:
        raise ValueError(f"bin {b}: {len(samples)} band samples, expected {N_BANDS}")
    for name in mask_bands:
        index = BAND_INDEX[name]
        flux[index] = np.nan
        err[index] = np.nan
        fit_err[index] = np.nan
    ok = band_ok(flux, err) & band_ok(flux, fit_err)
    if ok.sum() < 4:
        raise ValueError(f"bin {b}: only {int(ok.sum())} usable bands")
    w_bol = [
        bolometric_flux_from_inverse_lbol(
            np.asarray(weights[band], dtype=float),
            np.asarray(samples[band]),
            cosmo=cosmo,
        )
        for band in range(N_BANDS)
    ]
    return BinInputs(flux, err, fit_err, samples, weights, w_bol)


def fit_bin(
    inputs: BinInputs,
    *,
    beta: float,
    template_idx: int,
    n_mc: int,
    cosmo,
    seed: int,
    estimator: str,
    n_proc: int = 1,
    pool=None,
) -> dict:
    """Cold-dust MBB plus AGN template fit of one bin (``qsokit`` result dict)."""
    return fit_one_bin_9band_agn_template_zmix(
        inputs.flux,
        inputs.err,
        inputs.samples,
        inputs.weights,
        fit_err_9_mjy=inputs.fit_err,
        beta_cold=beta,
        template_idx=template_idx,
        n_mc=n_mc,
        cosmo=cosmo,
        seed=seed,
        pool=pool,
        n_proc=n_proc,
        estimator=estimator,
        w_bol_list=inputs.w_bol,
    )


def fit_campaign(
    phot_rows: list[dict],
    wise_bands,
    pacs_samples: list[tuple[BandSample, ...]],
    n_source: list[int],
    *,
    beta: float,
    template_idx: int,
    n_mc: int,
    cosmo,
    seed: int,
    estimator: str,
    n_proc: int = 1,
    pool=None,
    mask_bands: tuple[str, ...] = (),
) -> CampaignFit:
    """Fit every bin of one campaign.

    ``wise_bands`` and ``pacs_samples`` are per bin; the H-ATLAS samples are in
    ``HATLAS_BANDS`` order. The fit errors are the source-bootstrap errors of
    every band and stay fixed in the Monte Carlo refits.
    """
    n_bins = len(wise_bands)
    if len(pacs_samples) != n_bins or len(n_source) != n_bins:
        raise ValueError("wise bands, H-ATLAS samples and bin sizes disagree")
    rows: list[MbbRow] = []
    mc: list[np.ndarray] = []
    for b in range(n_bins):
        inputs = bin_inputs(
            phot_rows,
            wise_bands[b],
            pacs_samples[b],
            b,
            cosmo=cosmo,
            estimator=estimator,
            mask_bands=mask_bands,
        )
        res = fit_bin(
            inputs,
            beta=beta,
            template_idx=template_idx,
            n_mc=n_mc,
            cosmo=cosmo,
            seed=seed,
            estimator=estimator,
            n_proc=n_proc,
            pool=pool,
        )
        rows.append(
            MbbRow(
                bin=b,
                n=int(n_source[b]),
                td=float(res["Td"]),
                log_md=float(res["logMd"]),
                log10_a_agn=float(res["log10_A_agn"]),
                lir=float(res["LIR"]),
                lfir=float(res["LFIR"]),
                lir_err_lo=float(res["LIR_err"][0]),
                lir_err_hi=float(res["LIR_err"][1]),
                chi2=float(res["chi2"]),
                dof=int(res["dof"]),
                n_ok=int(res["n_ok"]),
            )
        )
        draws = np.asarray(res["mc"], dtype=float)
        mc.append(
            np.array(
                [luminosities(tc, lm, beta)[0] for tc, lm, _ in draws],
                dtype=float,
            )
            if draws.size
            else np.empty(0)
        )
    return CampaignFit(rows=tuple(rows), lir_mc=_stack_mc(mc))


def _stack_mc(per_bin: list[np.ndarray]) -> np.ndarray:
    """(n_bins, n_draws) L_IR draws, NaN padded to the widest bin."""
    width = max((v.size for v in per_bin), default=0)
    out = np.full((len(per_bin), width), np.nan)
    for b, values in enumerate(per_bin):
        out[b, : values.size] = values
    return out


def model_curves(
    row: MbbRow,
    lam_um: np.ndarray,
    members: BandSample,
    *,
    beta: float,
    template_idx: int,
    cosmo,
):
    """Total, cold and AGN SED curves of one bin, in mJy (Figure 8).

    Each member is evaluated at its own redshift, and the total model is
    reduced over the bin members with the estimator of the stacked photometry
    and of the fit (estimator B, bolometric-flux weights). That reduction is
    not additive, so the cold and AGN curves are the total split in
    proportion to the separately reduced components; the two then add up to
    the total.
    """
    z = np.asarray(members.z, dtype=float)
    total, cold, nuclear = sed_flux_mjy_members(
        lam_um,
        row.td,
        row.log_md,
        row.log10_a_agn,
        z,
        beta_cold=beta,
        template_idx=template_idx,
        cosmo=cosmo,
    )
    w_bol = bolometric_flux_from_inverse_lbol(
        np.asarray(members.weight, dtype=float), z, cosmo=cosmo
    )
    b_total = estimate_B(total, w_bol)
    b_cold = estimate_B(cold, w_bol)
    b_nuclear = estimate_B(nuclear, w_bol)
    cold_fraction = b_cold / (b_cold + b_nuclear)
    return b_total, b_total * cold_fraction, b_total * (1.0 - cold_fraction)


def write_mbb_csv(path: str | Path, rows: list[MbbRow]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(MBB_COLUMNS))
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "bin": row.bin,
                    "n": row.n,
                    "Td": row.td,
                    "logMd": row.log_md,
                    "log10_A_agn": row.log10_a_agn,
                    "LIR": row.lir,
                    "LFIR": row.lfir,
                    "LIR_err_lo": row.lir_err_lo,
                    "LIR_err_hi": row.lir_err_hi,
                    "chi2": row.chi2,
                    "dof": row.dof,
                    "n_ok": row.n_ok,
                }
            )


def read_mbb_csv(path: str | Path) -> list[MbbRow]:
    with Path(path).open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    return [
        MbbRow(
            bin=int(r["bin"]),
            n=int(r["n"]),
            td=float(r["Td"]),
            log_md=float(r["logMd"]),
            log10_a_agn=float(r["log10_A_agn"]),
            lir=float(r["LIR"]),
            lfir=float(r["LFIR"]),
            lir_err_lo=float(r["LIR_err_lo"]),
            lir_err_hi=float(r["LIR_err_hi"]),
            chi2=float(r["chi2"]),
            dof=int(r["dof"]),
            n_ok=int(r["n_ok"]),
        )
        for r in rows
    ]


__all__ = [
    "ALL_BANDS_9",
    "HATLAS_BANDS",
    "WISE_BANDS",
    "BinInputs",
    "CampaignFit",
    "bin_inputs",
    "fit_bin",
    "MbbRow",
    "fit_campaign",
    "model_curves",
    "read_mbb_csv",
    "write_mbb_csv",
]

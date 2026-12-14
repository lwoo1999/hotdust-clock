"""Derived products of the FIR branch and its robustness tests (level-1 input).

The export refits every campaign from the stacked nine-band photometry, so the
modified-blackbody tables are computed here rather than copied. Level-1 readers
turn the products into the inputs of Figures 7, 8 and 11 and into the
manuscript numbers.

Products
--------
``fir/photometry.parquet``
    Nine-band stacked flux densities and errors of every campaign's bins.
``fir/fits.parquet``
    One modified-blackbody fit per campaign and bin.
``fir/lir_mc.npz``
    Per-draw cold-dust luminosities of every campaign, ``(n_bins, n_draws)``.
``fir/zshift.json``
    Whole-sample vertical shift of the FIR sequence.
``fir/stamps.npz``
    The 40 stacked H-ATLAS images of the main sequence.
``robustness/band_omission.parquet``
    Refits with W1/W2 and with W1-W3 removed.
``robustness/alternative.parquet``
    The three factor-of-three alternative sequences.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from qsokit.physics.extinction import interp_linear_ends

from hotdust_clock.attenuation import (
    Sequence,
    av_with_linear_ends,
    reference_log_mstar,
)
from hotdust_clock.config import Config, ConfigError
from hotdust_clock.derived import DerivedDir, Number, sha256
from hotdust_clock.fir.bands import (
    BAND_INDEX,
    HATLAS_BANDS,
    N_BANDS,
    band_sample,
    bin_flux_err,
    bin_member_sample,
    read_band_members,
    read_photometry_csv,
)
from hotdust_clock.fir.mbb import MbbRow, fit_campaign, model_curves
from hotdust_clock.fir.sequence import log_sfr_ratio, sequence_from_fit
from hotdust_clock.fir.wise import (
    assemble_wise_bands,
    read_persource,
    read_stack_table,
    read_stamp_audit,
    read_wise_table,
)
from hotdust_clock.fir.zshift import (
    offset_draws,
    offset_interval,
    shift_sequence,
    whole_sample_offset,
)
from hotdust_clock.robustness.alternative_sequences import (
    AlternativeSequence,
    alternative_labels,
    alternatives_from_table,
    endpoint_changes,
    read_alternatives,
)
from hotdust_clock.robustness.band_omission import fractional_change, omit_band_fit
from hotdust_clock.robustness.energy_balance import compute_eb
from hotdust_clock.robustness.null_mc import joint_regions, run_experiments
from hotdust_clock.sample.bins import bin_log_cf_median
from hotdust_clock.sample.table import (
    FIR_BIN_MAIN8,
    FIR_BIN_ZMATCH,
    FIR_BIN_ZSPLIT,
    LOG_CF,
    LOG_LBOL,
    SOURCE_ID,
    Z,
)

FIR = "fir"
WISE = "wise"
CAMPAIGNS = ("main8", "zmatch", "z2cf4", "aggfull1", "agglowz1")
AGGREGATES = ("aggfull1", "agglowz1")
STAMP_CAMPAIGN = "main8"
EXPORT_STEPS = ("fits", "stamps", "robustness")
BIN_COLUMNS = {
    "main8": FIR_BIN_MAIN8,
    "zmatch": FIR_BIN_ZMATCH,
    "z2cf4": FIR_BIN_ZSPLIT,
}
OMISSION_SETS = {"drop_W1W2": ("W1", "W2"), "drop_W1W2W3": ("W1", "W2", "W3")}
BAND_NAMES = tuple(BAND_INDEX)


# --------------------------------------------------------------------------
# export
# --------------------------------------------------------------------------


class _Recorder:
    """Every input file of one export run, with its sha256."""

    def __init__(self, root: Path):
        self.root = root
        self.files: dict[str, dict] = {}

    def __call__(self, path) -> Path:
        path = Path(path)
        rel = (
            path.relative_to(self.root).as_posix()
            if self.root in path.parents
            else path.name
        )
        self.files.setdefault(rel, {"path": rel, "sha256": sha256(path)})
        return path


def _optional(config: Config, key: str, default):
    try:
        return config.get(key)
    except ConfigError:
        return default


def _fit_kwargs(cfg: Config, *, n_mc: int | None = None) -> dict:
    return {
        "beta": cfg.get("fir.mbb.beta"),
        "template_idx": cfg.get("fir.mbb.agn_template"),
        "n_mc": cfg.get("fir.mbb.n_mc") if n_mc is None else int(n_mc),
        "cosmo": cfg.cosmology("cosmology.mbb"),
        "seed": cfg.get("fir.mbb.seed"),
        "estimator": cfg.get("fir.estimator"),
    }


def _stack_factors(table: list[dict]) -> dict[str, float]:
    """The W3 and W4 stack calibration, which one campaign shares across bins."""
    out = {}
    for band in ("w3", "w4"):
        values = {float(row[f"{band}_cal"]) for row in table}
        if len(values) != 1:
            raise ValueError(f"per-bin {band} stack factors differ within a campaign")
        out[band] = values.pop()
    return out


def campaign_inputs(run: Path, campaign: str, cfg: Config, rec: _Recorder) -> dict:
    """Everything the nine-band fit of one campaign needs, read from the run."""
    phot = read_photometry_csv(rec(run / FIR / f"photometry_{campaign}.csv"))
    table = read_wise_table(rec(run / WISE / f"bands_{campaign}.csv"))
    stack = read_stack_table(rec(run / WISE / f"stack_w34_{campaign}.csv"))
    persource = read_persource(rec(run / "wise" / f"persource_{campaign}.npz"))
    audits = []
    for b in range(len(persource)):
        audits.append(
            {
                band: read_stamp_audit(
                    rec(
                        run
                        / WISE
                        / "stamps"
                        / campaign
                        / f"bin{b}"
                        / f"{band}_members.parquet"
                    )
                )
                for band in ("w3", "w4")
            }
        )
    wise = assemble_wise_bands(
        persource,
        stack,
        _stack_factors(table),
        estimator=cfg.get("fir.estimator"),
        n_bootstrap=cfg.get("fir.n_bootstrap"),
        cosmo=cfg.cosmology("cosmology.mbb"),
        audits=audits,
    )
    z_by_source: dict[str, float] = {}
    for rows in persource:
        for source_id, z in zip(rows["source_id"], rows["z"], strict=True):
            z_by_source[str(source_id)] = float(z)
    samples = []
    for b in range(len(persource)):
        samples.append(
            tuple(
                band_sample(
                    *read_band_members(
                        rec(
                            run
                            / FIR
                            / "stamps"
                            / campaign
                            / f"bin{b}"
                            / f"{band}_members.parquet"
                        )
                    ),
                    z_by_source,
                )
                for band in HATLAS_BANDS
            )
        )
    return {
        "phot": phot,
        "wise": wise,
        "samples": samples,
        "n_source": [len(rows["source_id"]) for rows in persource],
    }


def _photometry_rows(campaign: str, phot: list[dict], wise) -> list[dict]:
    """The nine-band photometry a fit sees, in band order."""
    rows = []
    for b, band in enumerate(wise):
        flux, err = bin_flux_err(phot, b)
        flux[:4] = band.flux4
        err[:4] = band.err4
        for j, name in enumerate(BAND_NAMES):
            rows.append(
                {
                    "campaign": campaign,
                    "bin": b,
                    "band": name,
                    "flux_mJy": float(flux[j]),
                    "err_mJy": float(err[j]),
                }
            )
    return rows


def _fit_rows(campaign: str, rows) -> list[dict]:
    return [
        {
            "campaign": campaign,
            "bin": row.bin,
            "n": row.n,
            "td": row.td,
            "log_md": row.log_md,
            "log10_a_agn": row.log10_a_agn,
            "lir": row.lir,
            "lfir": row.lfir,
            "lir_err_lo": row.lir_err_lo,
            "lir_err_hi": row.lir_err_hi,
            "chi2": row.chi2,
            "dof": row.dof,
            "n_ok": row.n_ok,
        }
        for row in rows
    ]


def _export_fits(run, campaigns, out, cfg, rec) -> list[str]:
    photometry: list[dict] = []
    fits: list[dict] = []
    rows_by_campaign: dict[str, list[MbbRow]] = {}
    draws: dict[str, np.ndarray] = {}
    for campaign in campaigns:
        bundle = campaign_inputs(run, campaign, cfg, rec)
        fit = fit_campaign(
            bundle["phot"],
            bundle["wise"],
            bundle["samples"],
            bundle["n_source"],
            **_fit_kwargs(cfg),
        )
        photometry.extend(_photometry_rows(campaign, bundle["phot"], bundle["wise"]))
        fits.extend(_fit_rows(campaign, fit.rows))
        rows_by_campaign[campaign] = list(fit.rows)
        draws[campaign] = fit.lir_mc
    out.write_table("fir/photometry.parquet", pd.DataFrame(photometry))
    out.write_table("fir/fits.parquet", pd.DataFrame(fits))
    out.write_arrays("fir/lir_mc.npz", **draws)
    if set(AGGREGATES) <= set(campaigns):
        out.write_json("fir/zshift.json", _zshift(rows_by_campaign, draws, cfg))
    return [
        f"{len(campaigns)} campaigns refitted from the stacked photometry",
        f"{len(fits)} bins; {cfg.get('fir.mbb.n_mc')} Monte Carlo draws each",
    ]


def _zshift(row_sets: dict[str, list[MbbRow]], draws, cfg: Config) -> dict:
    """One vertical shift from the two whole-sample aggregates."""
    by_campaign = {name: row_sets[name][0] for name in AGGREGATES}
    delta = whole_sample_offset(by_campaign["aggfull1"], by_campaign["agglowz1"])
    values = offset_draws(
        draws["aggfull1"][0],
        draws["agglowz1"][0],
        n_draws=cfg.get("fir.mbb.n_mc"),
        seed=cfg.get("fir.zshift.seed"),
    )
    p16, p50, p84 = offset_interval(values)
    return {
        "delta_log_sfr": delta,
        "campaigns": list(AGGREGATES),
        "interval": {"p16": p16, "p50": p50, "p84": p84, "n": int(values.size)},
        "method": (
            "log10 L(low-z aggregate) - log10 L(full aggregate); the interval "
            "combines the two Monte Carlo sets as independent, an approximation "
            "because the low-z aggregate is a subset of the full one"
        ),
        "aggregates": {
            name: {"lir": row.lir, "n": row.n} for name, row in by_campaign.items()
        },
    }


def _export_stamps(run, out, rec) -> list[str]:
    arrays = {}
    for bin_dir in sorted(
        (run / FIR / "stamps" / STAMP_CAMPAIGN).glob("bin*"),
        key=lambda p: int(p.name[3:]),
    ):
        b = int(bin_dir.name[3:])
        for band in HATLAS_BANDS:
            path = bin_dir / f"{band}.npy"
            if not path.is_file():
                raise FileNotFoundError(f"missing stacked image {path}")
            arrays[f"{band}_bin{b}"] = np.load(rec(path))
    if not arrays:
        raise FileNotFoundError(f"no stacked images under {run / FIR / 'stamps'}")
    out.write_arrays("fir/stamps.npz", **arrays)
    return [f"{len(arrays)} stacked images of {STAMP_CAMPAIGN} exported"]


def _export_band_omission(run, out, cfg, rec) -> None:
    reference = _rows(out, "main8")
    bundle = campaign_inputs(run, "main8", cfg, rec)
    rows: list[dict] = []
    for name, bands in (("all", ()), *OMISSION_SETS.items()):
        if bands:
            fit = omit_band_fit(
                bundle["phot"],
                bundle["wise"],
                bundle["samples"],
                bundle["n_source"],
                bands,
                **_fit_kwargs(cfg, n_mc=0),
            )
            values = fit.rows
            change = fractional_change(values, reference)
        else:
            values = reference
            change = np.zeros(len(values))
        for row, frac in zip(values, change, strict=True):
            rows.append(
                {
                    "bands": name,
                    "bin": row.bin,
                    "lir": row.lir,
                    "td": row.td,
                    "log_md": row.log_md,
                    "chi2": row.chi2,
                    "n_ok": row.n_ok,
                    "frac_lir": float(frac),
                }
            )
    out.write_table("robustness/band_omission.parquet", pd.DataFrame(rows))


def _export_alternatives(inputs, out, cfg, rec) -> int:
    directory = Path(inputs.get("alternatives"))
    scenarios = tuple(cfg.get("robustness.alternative_sequences.scenarios"))
    alternatives = read_alternatives(
        rec(directory / "fir_nodes_final.csv"),
        rec(directory / "oii_bins_final.csv"),
        scenarios=scenarios,
    )
    out.write_table(
        "robustness/alternative.parquet",
        pd.DataFrame(_alternative_rows(alternatives)),
    )
    return len(alternatives)


def _alternative_rows(alternatives: dict[str, AlternativeSequence]) -> list[dict]:
    rows = []
    for name, alt in alternatives.items():
        for tracer, seq in (("fir", alt.fir), ("oii", alt.oii)):
            for b in range(seq.sfr.size):
                rows.append(
                    {
                        "scenario": name,
                        "tracer": tracer,
                        "bin": b,
                        "n": int(alt.n[b]) if tracer == "fir" else -1,
                        "log_cf": float(seq.log_cf[b]),
                        "sfr": float(seq.sfr[b]),
                        "lo": float(seq.lo[b]),
                        "hi": float(seq.hi[b]),
                        "mean_log_lbol": (
                            float(alt.mean_log_lbol[b]) if tracer == "fir" else np.nan
                        ),
                        "mean_log_mbh": (
                            float(alt.mean_log_mbh[b]) if tracer == "fir" else np.nan
                        ),
                    }
                )
    return rows


def export(inputs: Config, out: DerivedDir, cfg: Config) -> dict:
    """Write the FIR and FIR-robustness derived products."""
    run = Path(inputs.get("run"))
    steps = tuple(_optional(inputs, "steps", EXPORT_STEPS))
    unknown = set(steps) - set(EXPORT_STEPS)
    if unknown:
        raise ValueError(f"unknown fir export steps {sorted(unknown)}")
    campaigns = tuple(_optional(inputs, "campaigns", CAMPAIGNS))
    rec = _Recorder(run)
    notes: list[str] = []
    if "fits" in steps:
        notes += _export_fits(run, campaigns, out, cfg, rec)
    if "stamps" in steps:
        notes += _export_stamps(run, out, rec)
    if "robustness" in steps:
        _export_band_omission(run, out, cfg, rec)
        count = _export_alternatives(inputs, out, cfg, rec)
        notes.append(
            "band omission refits use fixed photometric errors and no Monte Carlo"
        )
        notes.append(f"{count} alternative sequences read from the experiment tables")
    return {"inputs": rec.files, "notes": notes}


# --------------------------------------------------------------------------
# readers
# --------------------------------------------------------------------------


def _sources(d: DerivedDir) -> pd.DataFrame:
    from hotdust_clock.sample.derived import load_sources

    return load_sources(d)


def _rows(d: DerivedDir, campaign: str) -> list[MbbRow]:
    """The fitted bins of one campaign, in bin order."""
    frame = d.table("fir/fits.parquet")
    frame = frame[frame["campaign"] == campaign].sort_values("bin")
    if frame.empty:
        raise ValueError(f"no fitted bins for campaign {campaign!r}")
    return [
        MbbRow(
            bin=int(row.bin),
            n=int(row.n),
            td=float(row.td),
            log_md=float(row.log_md),
            log10_a_agn=float(row.log10_a_agn),
            lir=float(row.lir),
            lfir=float(row.lfir),
            lir_err_lo=float(row.lir_err_lo),
            lir_err_hi=float(row.lir_err_hi),
            chi2=float(row.chi2),
            dof=int(row.dof),
            n_ok=int(row.n_ok),
        )
        for row in frame.itertuples()
    ]


def _bin_cf(d: DerivedDir, campaign: str, *, n_bins: int) -> np.ndarray:
    """Median physical log CF of each bin, from the per-source table."""
    sources = _sources(d)
    return bin_log_cf_median(
        sources[LOG_CF].to_numpy(dtype=float),
        sources[BIN_COLUMNS[campaign]].to_numpy(),
        n_bins=n_bins,
    )


def _split(campaign: str, n_bins: int) -> slice:
    """The bins of one redshift half of the split campaign.

    The two halves hold the same number of bins by construction, so the split
    follows from the fitted table itself.
    """
    if n_bins % 2:
        raise ValueError(f"redshift split holds {n_bins} bins, not two halves")
    half = n_bins // 2
    if campaign == "zsplit_low":
        return slice(0, half)
    if campaign == "zsplit_high":
        return slice(half, n_bins)
    raise ValueError(f"campaign {campaign!r} is not a redshift split")


def fir_sequence(d: DerivedDir, campaign: str, *, shifted: bool) -> Sequence:
    """SFR of one FIR campaign against its bin covering factors.

    ``campaign`` is a fitted campaign name; ``zsplit_low`` and ``zsplit_high``
    return the two halves of the redshift split. ``shifted`` applies the
    whole-sample vertical shift stored with the products.
    """
    base = campaign if campaign in BIN_COLUMNS else "z2cf4"
    rows = list(_rows(d, base))
    window = slice(None) if base == campaign else _split(campaign, len(rows))
    cf = _bin_cf(d, base, n_bins=len(rows))[window]
    seq = sequence_from_fit(rows[window], cf)
    if shifted:
        seq = shift_sequence(seq, float(d.json("fir/zshift.json")["delta_log_sfr"]))
    return seq


def _zshift_interval(d: DerivedDir) -> tuple[float, float, float]:
    block = d.json("fir/zshift.json")["interval"]
    return block["p16"], block["p50"], block["p84"]


def fig7_inputs(d: DerivedDir) -> dict:
    """Stacked images and bin labels of Figure 7."""
    stamps = {}
    for key, value in d.arrays("fir/stamps.npz").items():
        band, _, index = key.rpartition("_bin")
        stamps[(int(index), band)] = value
    bins = sorted({b for b, _ in stamps})
    return {
        "stamps": stamps,
        "log_cf": _bin_cf(d, "main8", n_bins=max(bins) + 1),
    }


def _member_sample(sources: pd.DataFrame, bin_id: int, column: str):
    """Redshifts and inverse-bolometric weights of one bin's members."""
    block = sources[sources[column].to_numpy() == bin_id]
    z_by_source = dict(zip(block[SOURCE_ID], block[Z], strict=True))
    return bin_member_sample(
        block[SOURCE_ID].to_numpy(),
        z_by_source,
        log_lbol=block[LOG_LBOL].to_numpy(dtype=float),
    )


def fig8_inputs(d: DerivedDir, cfg: Config) -> dict:
    """Stacked photometry, model curves and member redshifts of Figure 8."""
    rows = _rows(d, "main8")
    photometry = d.table("fir/photometry.parquet")
    photometry = photometry[photometry["campaign"] == "main8"]
    flux = np.full((len(rows), N_BANDS), np.nan)
    err = np.full_like(flux, np.nan)
    for row in photometry.itertuples():
        j = BAND_INDEX[row.band]
        flux[int(row.bin), j] = float(row.flux_mJy)
        err[int(row.bin), j] = float(row.err_mJy)
    lam = np.logspace(
        np.log10(cfg.get("fir.sed_grid.lo_um")),
        np.log10(cfg.get("fir.sed_grid.hi_um")),
        int(cfg.get("fir.sed_grid.n")),
    )
    total = np.full((len(rows), lam.size), np.nan)
    cold = np.full_like(total, np.nan)
    nuclear = np.full_like(total, np.nan)
    z_median = np.full(len(rows), np.nan)
    sources = _sources(d)
    for i, row in enumerate(rows):
        members = _member_sample(sources, row.bin, FIR_BIN_MAIN8)
        if members.z.size == 0:
            raise ValueError(f"bin {row.bin} has no members")
        z_median[i] = float(np.median(members.z))
        total[i], cold[i], nuclear[i] = model_curves(
            row,
            lam,
            members,
            beta=cfg.get("fir.mbb.beta"),
            template_idx=cfg.get("fir.mbb.agn_template"),
            cosmo=cfg.cosmology("cosmology.mbb"),
        )
    return {
        "flux": flux,
        "err": err,
        "total": total,
        "cold": cold,
        "nuclear": nuclear,
        "lam_um": lam,
        "z_median": z_median,
        "log_cf": _bin_cf(d, "main8", n_bins=len(rows)),
    }


def reference_mass(cfg: Config) -> float:
    """Evolution-adjusted reference stellar mass of the Garn & Best relation."""
    mass = cfg.section("attenuation.reference_mass")
    return reference_log_mstar(
        mass.get("log_mstar_local"),
        gamma=mass.get("evolution.gamma"),
        z_ref=mass.get("evolution.z_ref"),
        slope=mass.get("evolution.slope"),
    )


def oii_on_fir(oii: Sequence, fir: Sequence) -> np.ndarray:
    """[O II] SFR interpolated onto the FIR covering-factor grid."""
    order = np.argsort(np.asarray(oii.log_cf, dtype=float))
    return 10.0 ** interp_linear_ends(
        np.asarray(fir.log_cf, dtype=float),
        np.asarray(oii.log_cf, dtype=float)[order],
        np.log10(np.asarray(oii.sfr, dtype=float)[order]),
    )


def energy_balance(d: DerivedDir, fir: Sequence, cfg: Config) -> dict[str, dict]:
    """Energy-balance solutions at the fiducial, c-range and r-range settings.

    The [O II] side is the narrow-line re-evaluation of the ratio (including at
    the fiducial r = 0.5), which is the sequence the energy-balance products of
    the full pipeline use; the posterior sequence would differ at 1e-15.
    """
    from hotdust_clock.oii.derived import oii_ratio_sequence

    settings = cfg.section("attenuation.energy_balance")
    c_fiducial = settings.get("c_fiducial")
    out = {}
    for name, c, ratio in (
        ("fiducial", c_fiducial, "fiducial"),
        ("c_low", settings.get("c_low"), "fiducial"),
        ("c_high", settings.get("c_high"), "fiducial"),
        ("r_low", c_fiducial, "low"),
        ("r_high", c_fiducial, "high"),
    ):
        oii = oii_ratio_sequence(d, ratio=ratio)
        out[name] = compute_eb(fir.sfr, oii_on_fir(oii, fir), c=c)
    return out


def _ordered(result: dict, order) -> tuple[np.ndarray, np.ndarray]:
    return result["sfr"][order], result["av"][order]


def fig11_data(d: DerivedDir, cfg: Config):
    """Everything Figure 11 draws."""
    from hotdust_clock.figures.fig11 import Fig11Data, Track
    from hotdust_clock.oii.derived import oii_sequence

    fir = fir_sequence(d, "main8", shifted=True)
    oii = oii_sequence(d, ratio="fiducial")
    order = np.argsort(np.asarray(fir.log_cf, dtype=float))[::-1]
    _, av, av_lo, av_hi = av_with_linear_ends(oii, fir)
    canonical = Track(
        x=fir.sfr[order],
        y=av[order],
        xlo=fir.lo[order],
        xhi=fir.hi[order],
        ylo=av_lo[order],
        yhi=av_hi[order],
    )
    balance = energy_balance(d, fir, cfg)
    tracks = {}
    for name, result in balance.items():
        x, y = _ordered(result, order)
        tracks[name] = Track(x=x, y=y)

    null = _null(d, cfg, fir, oii)
    alternatives = _alternatives(d, cfg)

    return Fig11Data(
        canonical=canonical,
        energy=tracks["fiducial"],
        c_low=tracks["c_low"],
        c_high=tracks["c_high"],
        r_low=tracks["r_low"],
        r_high=tracks["r_high"],
        null_log_sfr=null.null["independent"].log_sfr_fir,
        null_av=null.null["independent"].av,
        null_regions=joint_regions(
            null.null["independent"].av,
            null.null["independent"].log_sfr_fir,
        ),
        alternatives=alternatives,
    )


def _null(d: DerivedDir, cfg: Config, fir: Sequence, oii: Sequence):
    """The null Monte Carlo of Figure 11 panel A."""
    rows = _rows(d, "main8")
    draws = d.arrays("fir/lir_mc.npz")["main8"]
    return run_experiments(
        oii,
        fir,
        draws,
        np.array([row.lir for row in rows], dtype=float),
        n_draws=cfg.get("robustness.null_mc.n_draws"),
        seed=cfg.get("robustness.null_mc.seed"),
        log_mstar=reference_mass(cfg),
        zshift_interval=_zshift_interval(d),
    )


def _alternatives(d: DerivedDir, cfg: Config) -> tuple:
    """The three alternative sequences, ordered like the canonical track."""
    from hotdust_clock.figures.fig11 import Track

    settings = cfg.section("robustness.alternative_sequences")
    scenarios = tuple(settings.get("scenarios"))
    table = d.table("robustness/alternative.parquet")
    alternatives = alternatives_from_table(table, scenarios=scenarios)
    labels = alternative_labels(alternatives, target_factor=settings.get("factor"))
    out = []
    for name in scenarios:
        alt = alternatives[name]
        alt_order = np.argsort(np.asarray(alt.fir.log_cf, dtype=float))[::-1]
        _, av, av_lo, av_hi = av_with_linear_ends(alt.oii, alt.fir)
        out.append(
            (
                labels[name],
                Track(
                    x=alt.fir.sfr[alt_order],
                    y=av[alt_order],
                    xlo=alt.fir.lo[alt_order],
                    xhi=alt.fir.hi[alt_order],
                    ylo=av_lo[alt_order],
                    yhi=av_hi[alt_order],
                ),
            )
        )
    return tuple(out)


# --------------------------------------------------------------------------
# manuscript numbers
# --------------------------------------------------------------------------


def numbers(d: DerivedDir, cfg: Config) -> list[Number]:
    """Every FIR-branch number the manuscript quotes, recomputed."""
    from hotdust_clock.oii.derived import oii_sequence

    fir = fir_sequence(d, "main8", shifted=True)
    oii = oii_sequence(d, ratio="fiducial")
    rows = _rows(d, "main8")
    out: list[Number] = []

    decline = float(10.0 ** log_sfr_ratio(fir))
    out += [
        Number(
            "fir.sfr_lowest_cf",
            float(fir.sfr[0]),
            "25.7",
            "fir.derived.numbers (fir_sequence, main8, shifted)",
        ),
        Number(
            "fir.sfr_highest_cf",
            float(fir.sfr[-1]),
            None,
            "fir.derived.numbers (fir_sequence, main8, shifted)",
        ),
        Number(
            "fir.sfr_decline",
            decline,
            "6",
            "fir.derived.numbers (ratio of the FIR sequence endpoints)",
        ),
        Number(
            "fir.lir_suppression",
            1.0 - 1.0 / decline,
            "83%",
            "fir.derived.numbers (1 - 1/decline)",
        ),
        Number(
            "fir.log_dust_mass_min",
            float(min(row.log_md for row in rows)),
            None,
            "fir.derived.numbers (fits.parquet, main8)",
        ),
        Number(
            "fir.log_dust_mass_max",
            float(max(row.log_md for row in rows)),
            None,
            "fir.derived.numbers (fits.parquet, main8)",
        ),
        Number(
            "fir.dust_mass_max_msun",
            float(10.0 ** max(row.log_md for row in rows)),
            "10^8",
            "fir.derived.numbers (10**log M_d of the highest-CF bin)",
        ),
        Number(
            "fir.zshift_delta",
            float(d.json("fir/zshift.json")["delta_log_sfr"]),
            "0.008",
            "fir.derived.numbers (zshift.json)",
        ),
    ]

    balance = energy_balance(d, fir, cfg)
    out += [
        Number(
            "fir.eb_sfr_lowest_cf",
            float(balance["fiducial"]["sfr"][0]),
            "31.0",
            "fir.derived.numbers (compute_eb at c=2, r=0.5)",
        ),
        Number(
            "fir.eb_av_lowest_cf",
            float(balance["fiducial"]["av"][0]),
            "0.96",
            "fir.derived.numbers (compute_eb at c=2, r=0.5)",
        ),
        Number(
            "fir.av_lowest_cf",
            float(av_with_linear_ends(oii, fir)[1][0]),
            "0.83",
            "fir.derived.numbers (av_with_linear_ends)",
        ),
    ]

    null = _null(d, cfg, fir, oii)
    propagation = null.propagation["independent"].av
    nominal = av_with_linear_ends(oii, fir)[1]
    offset = np.median(propagation, axis=0) - np.asarray(nominal, dtype=float)
    out += [
        Number(
            "fir.null_offset_min",
            float(np.min(offset)),
            "-0.005",
            "fir.derived.numbers (propagation of both tracers)",
        ),
        Number(
            "fir.null_offset_max",
            float(np.max(offset)),
            "+0.032",
            "fir.derived.numbers (propagation of both tracers)",
        ),
        Number(
            "fir.null_frequency_morphology",
            float(null.null["independent"].frequencies["all_negative_and_wide"]),
            "0",
            "fir.derived.numbers (null Monte Carlo, 1000 draws)",
        ),
    ]

    settings = cfg.section("robustness.alternative_sequences")
    scenarios = tuple(settings.get("scenarios"))
    alternatives = alternatives_from_table(
        d.table("robustness/alternative.parquet"), scenarios=scenarios
    )
    changes = {name: endpoint_changes(alternatives[name]) for name in scenarios}
    target = float(settings.get("factor"))
    out += [
        Number(
            "fir.alternative_factor",
            target,
            "3",
            "fir.derived.numbers (robustness.alternative_sequences.factor)",
        ),
        Number(
            "fir.alternative_dex",
            float(np.log10(target)),
            "0.48",
            "fir.derived.numbers (log10 of the constructed factor)",
        ),
    ]
    for name in scenarios:
        for quantity, key in (
            ("log_lbol_change", "lbol"),
            ("log_mbh_change", "mbh"),
        ):
            out.append(
                Number(
                    f"fir.alternative_{name}_{key}_change",
                    changes[name][quantity],
                    None,
                    "fir.derived.numbers (endpoint bin means)",
                )
            )

    omission = d.table("robustness/band_omission.parquet")
    for name, key, printed in (
        ("drop_W1W2", "fir.band_omission_w12", "7.9%"),
        ("drop_W1W2W3", "fir.band_omission_w123", "6.1%"),
    ):
        block = omission[omission["bands"] == name]
        out.append(
            Number(
                key,
                float(np.abs(block["frac_lir"]).max()),
                printed,
                "fir.derived.numbers (largest fractional L_IR change over the bins)",
            )
        )

    zmatch = _rows(d, "zmatch")
    out += [
        Number(
            "fir.n_zmatch",
            float(sum(row.n for row in zmatch)),
            "733",
            "fir.derived.numbers (fits.parquet, zmatch)",
        ),
        Number(
            "fir.z_split",
            float(z_split(d)),
            "1.63",
            "fir.derived.numbers (median redshift of the FIR sample)",
        ),
    ]
    return out


def z_split(d: DerivedDir) -> float:
    """Median redshift of the FIR sample, where the two halves are cut."""
    sources = _sources(d)
    fir = sources[sources[FIR_BIN_ZSPLIT].to_numpy() >= 0]
    return float(np.median(fir[Z].to_numpy(dtype=float)))

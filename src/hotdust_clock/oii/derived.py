"""Derived products of the [O II], attenuation, aperture and host-starlight tests.

``export`` computes the files below from the level-2 outputs; the readers
turn them into the inputs of the figure functions and into the manuscript
numbers. Everything that takes less than a second from these files (CF
coordinates, ratio re-evaluations, A_V^eff, the line fit, Garn & Best curves,
the aperture fit, the host-mass mapping) is computed by the readers.

=====================================  ==========================================
file                                   content
=====================================  ==========================================
``oii/sequence.parquet``               per bin: members, L3000 and the 16/50/84th
                                       percentiles (over bootstraps) of the
                                       posterior-median line fluxes and SFR
``oii/sequence.json``                  ratios, chain shapes and reduction rule
``oii/ed2.npz``                        composite spectra, their bootstrap errors
                                       and the posterior draws shown in Fig. 6
``ed1/reference_sed.npz``, ``.json``   curves and band points of Fig. 4
``robustness/aperture_draws.npz``,     bootstrap line strengths per bin and
``robustness/aperture.json``           fibre group; redshift and group counts
``robustness/host_starlight.json``     top-bin retention and re-ranked host
                                       masses for each host-injection draw
=====================================  ==========================================

Bin membership is read from the per-source table of the derived directory
(``sample.derived.load_sources``), so the ``sample`` step must run first.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from hotdust_clock.attenuation import (
    Sequence,
    av_with_linear_ends,
    garn_best_av,
    reference_log_mstar,
)
from hotdust_clock.derived import DerivedDir, Number, sha256
from hotdust_clock.sample.table import (
    FIR_BIN_MAIN8,
    LOG_CF,
    LOG_L3000,
    LOG_MBH,
    OII_BIN,
    SOURCE_ID,
    Z,
)

STEPS = ("sequence", "line_fits", "reference_sed", "aperture", "host_starlight")

SEQUENCE = "oii/sequence.parquet"
SEQUENCE_META = "oii/sequence.json"
LINE_FITS = "oii/ed2.npz"
REFERENCE_SED = "ed1/reference_sed.npz"
REFERENCE_SED_META = "ed1/reference_sed.json"
APERTURE_DRAWS = "robustness/aperture_draws.npz"
APERTURE = "robustness/aperture.json"
HOST = "robustness/host_starlight.json"

QUANTITIES = ("flux_oii", "flux_nevn", "flux_nevb", "oii0", "sfr")
PERCENTILES = ("p16", "p50", "p84")
RATIOS = ("fiducial", "low", "high")
CURVES = ("total", "disk", "hot", "cool", "host")
POINTS = ("wave", "value", "error", "detected", "model")
HOST_POPULATIONS = {"oii": (OII_BIN, "bins.oii"), "fir": (FIR_BIN_MAIN8, "bins.fir")}
APERTURE_DRAW_FILE = "stacks/joint/draws_joint_bin{b}_{g}.npz"
APERTURE_MEMBERS = "membership.parquet"


class ExportInputError(FileNotFoundError):
    """An input of the export is missing (most are only on the compute nodes)."""


# ---------------------------------------------------------------- interfaces


def _sources(d: DerivedDir) -> pd.DataFrame:
    from hotdust_clock.sample.derived import load_sources

    return load_sources(d)


def _fir_sequence(d: DerivedDir, campaign: str, *, shifted: bool) -> Sequence:
    from hotdust_clock.fir.derived import fir_sequence

    return fir_sequence(d, campaign, shifted=shifted)


# ---------------------------------------------------------------- input paths


def _existing(path: Path, key: str) -> Path:
    if not path.exists():
        raise ExportInputError(
            f"oii export input {key!r}: {path} does not exist; this input is "
            "produced by the full pipeline (see config/export.example.yaml)"
        )
    return path


def _input(inputs, key: str) -> Path:
    return _existing(Path(inputs.get(key)), key)


def _entry(path: Path, root: Path | None) -> dict:
    """Provenance entry: path relative to ``root`` (or the file name) + sha256."""
    try:
        rel = path.resolve().relative_to(root.resolve()).as_posix() if root else None
    except ValueError:
        rel = None
    return {"path": rel or path.name, "sha256": sha256(path)}


def _require_steps(inputs) -> tuple[str, ...]:
    steps = tuple(inputs.get("steps"))
    unknown = sorted(set(steps) - set(STEPS))
    if not steps or unknown:
        raise ValueError(f"oii export steps must be a subset of {STEPS}: {unknown}")
    return steps


# ---------------------------------------------------------------- export


def export(inputs, out: DerivedDir, cfg) -> dict:
    """Write the products of the requested ``steps`` (see the module table).

    All inputs of all requested steps are located first; a missing one raises
    ``ExportInputError`` before anything is written.
    """
    steps = _require_steps(inputs)
    run = _existing(Path(inputs.get("run")), "run")
    resolved = {s: _RESOLVE[s](inputs, run, cfg) for s in STEPS if s in steps}
    record: dict = {"inputs": {}, "notes": {"steps": list(steps)}}
    for step in STEPS:
        if step not in steps:
            continue
        paths, roots = resolved[step]
        for name, path in paths.items():
            if isinstance(path, Path) and path.is_file():
                record["inputs"][f"{step}.{name}"] = _entry(path, roots.get(name))
        note = _COMPUTE[step](paths, out, cfg)
        if note:
            record["notes"][step] = note
    return record


# --- sequence


def _resolve_sequence(inputs, run, cfg):
    n = int(cfg.get("bins.oii"))
    paths = {"bins": _existing(run / "oii/bins.parquet", "run:oii/bins.parquet")}
    for i in range(n):
        rel = f"oii/mcmc_bin{i}.npy"
        paths[f"chain_bin{i}"] = _existing(run / rel, f"run:{rel}")
    return paths, dict.fromkeys(paths, run)


def _members(sources: pd.DataFrame, *, n_bins: int) -> pd.DataFrame:
    frame = sources.loc[sources[OII_BIN] >= 0, [SOURCE_ID, OII_BIN, LOG_CF, LOG_L3000]]
    if frame[SOURCE_ID].duplicated().any():
        raise ValueError("source identifiers must be unique")
    if set(frame[OII_BIN]) != set(range(n_bins)):
        raise ValueError(f"[O II] bins of the per-source table are not 0..{n_bins - 1}")
    return frame.reset_index(drop=True)


def check_membership(members: pd.DataFrame, bins_path: Path) -> None:
    """Refuse members that differ from those the line fits were made with."""
    saved = pd.read_parquet(bins_path, columns=[SOURCE_ID, OII_BIN])
    saved = saved.loc[saved[OII_BIN] >= 0]
    ours = {b: set(g[SOURCE_ID]) for b, g in members.groupby(OII_BIN)}
    theirs = {b: set(g[SOURCE_ID]) for b, g in saved.groupby(OII_BIN)}
    if ours != theirs:
        raise ValueError("[O II] bin membership differs from the line-fit membership")


def reduce_chains(chains, l3000, n, *, r_fid) -> pd.DataFrame:
    """Per-bin percentiles of the posterior-median line fluxes and SFR.

    ``chains`` is a list with one ``(n_bootstrap, n_samples, 10)`` array per
    bin; all bins are truncated to the shortest ``n_samples``. Every
    bootstrap chain is reduced to its posterior median before the
    16/50/84th percentiles are taken across bootstraps.
    """
    from hotdust_clock.oii.analysis import summarize_chains

    n_flat = min(int(np.shape(c)[1]) for c in chains)
    rows = []
    for i, chain in enumerate(chains):
        part = np.asarray(chain)[:, :n_flat, :]
        s = summarize_chains(part[None], [np.nan], [l3000[i]], [n[i]], r_fid=r_fid)
        row = {"bin": i, "n": int(n[i]), "l3000": float(l3000[i])}
        values = {
            "flux_oii": s["flux_oii"][0],
            "flux_nevn": s["flux_nevn"][0],
            "flux_nevb": s["flux_nevb"][0],
            "oii0": s["oii0"][0],
            "sfr": s["sfr_percentiles"][0],
        }
        for q in QUANTITIES:
            for j, p in enumerate(PERCENTILES):
                row[f"{q}_{p}"] = float(values[q][j])
        rows.append(row)
    return pd.DataFrame(rows)


def _compute_sequence(paths, out: DerivedDir, cfg):
    from hotdust_clock.oii.members import bin_records

    n_bins = int(cfg.get("bins.oii"))
    members = _members(_sources(out), n_bins=n_bins)
    check_membership(members, paths["bins"])
    records = bin_records(members, n_bins=n_bins)
    chains, shapes, nonfinite = [], [], []
    for i in range(n_bins):
        chain = np.load(paths[f"chain_bin{i}"], mmap_mode="r", allow_pickle=False)
        if chain.ndim != 3 or chain.shape[-1] != 10:
            raise ValueError(f"bin {i}: chain shape {chain.shape}")
        chains.append(chain)
        shapes.append(list(chain.shape))
        nonfinite.append(int((~np.isfinite(chain).all(axis=(1, 2))).sum()))
    ratios = {k: float(cfg.get(f"oii.narrow_line_ratio.{k}")) for k in RATIOS}
    table = reduce_chains(
        chains,
        [r["l3000"] for r in records],
        [r["n"] for r in records],
        r_fid=ratios["fiducial"],
    )
    out.write_table(SEQUENCE, table)
    out.write_json(
        SEQUENCE_META,
        {
            "narrow_line_ratio": ratios,
            "n_bins": n_bins,
            "chain_shapes": shapes,
            "n_nonfinite_chains": nonfinite,
            "n_samples_used": min(s[1] for s in shapes),
            "reduction": "line fluxes and SFR per posterior sample; median per "
            "bootstrap chain; 16/50/84th percentiles across bootstraps",
            "l3000": "median of the linear L3000 of the members (erg/s)",
        },
    )
    return {"n_bins": n_bins, "n_members": int(sum(r["n"] for r in records))}


# --- Fig. 6


def _resolve_line_fits(inputs, run, cfg):
    n = int(cfg.get("bins.oii"))
    paths = {}
    for rel in ("oii/specm.npy", "oii/specm_ids.parquet", "oii/bins.parquet"):
        paths[rel.split("/")[1].split(".")[0]] = _existing(run / rel, f"run:{rel}")
    for i in range(n):
        for name, rel in (
            (f"chain_bin{i}", f"oii/mcmc_bin{i}.npy"),
            (f"bootstrap_composites_bin{i}", f"oii/median_composites_bin{i}.npy"),
        ):
            paths[name] = _existing(run / rel, f"run:{rel}")
    return paths, dict.fromkeys(paths, run)


def bin_composite(spectra, rows, bootstrap_composites):
    """Median composite of the given rows and its bootstrap pixel error."""
    from qsokit.spectra.composite import (
        median_composite_from_indices,
        sigma_pix_from_bootstraps,
    )

    flux = median_composite_from_indices(spectra, np.asarray(rows, dtype=int))
    err = sigma_pix_from_bootstraps(np.asarray(bootstrap_composites))[0]
    return flux, err


def _compute_line_fits(paths, out: DerivedDir, cfg):
    from qsokit.spectra.composite import WW

    from hotdust_clock.oii.analysis import line_figure_draws

    n_bins = int(cfg.get("bins.oii"))
    n_draws = int(cfg.get("oii.line_figure_draws.n"))
    offset = int(cfg.get("oii.line_figure_draws.seed_offset"))
    members = _members(_sources(out), n_bins=n_bins)
    check_membership(members, paths["bins"])
    ids = pd.read_parquet(paths["specm_ids"], columns=[SOURCE_ID])[SOURCE_ID]
    if ids.duplicated().any():
        raise ValueError("spectrum identifiers must be unique")
    position = {sid: i for i, sid in enumerate(ids)}
    missing = set(members[SOURCE_ID]) - set(position)
    if missing:
        raise ValueError(
            f"{len(missing)} members have no spectrum, e.g. {min(missing)}"
        )
    spectra = np.load(paths["specm"], mmap_mode="r", allow_pickle=False)
    flux, err, draws, idx = [], [], [], []
    for i in range(n_bins):
        rows = [position[s] for s in members.loc[members[OII_BIN] == i, SOURCE_ID]]
        boots = np.load(paths[f"bootstrap_composites_bin{i}"], allow_pickle=False)
        f, e = bin_composite(spectra, sorted(rows), boots)
        flux.append(f)
        err.append(e)
        chain = np.load(paths[f"chain_bin{i}"], mmap_mode="r", allow_pickle=False)
        k, rows_drawn = line_figure_draws(chain, n_draws=n_draws, seed=i + offset)
        idx.append(k)
        draws.append(rows_drawn)
    out.write_arrays(
        LINE_FITS,
        wave=np.asarray(WW),
        flux=np.asarray(flux),
        err=np.asarray(err),
        draws=np.asarray(draws),
        draw_index=np.asarray(idx),
    )
    return {"n_draws": n_draws, "draw_seed": f"bin + {offset}"}


# --- Fig. 4


def _resolve_reference_sed(inputs, run, cfg):
    keys = ("fit_table", "photometry_long", "parents", "stellar_template")
    paths = {k: _input(inputs, k) for k in keys}
    return paths, dict.fromkeys(paths, run)


def _one_row(path: Path, source_id: str, columns=None) -> pd.DataFrame:
    import pyarrow.parquet as pq

    table = pq.read_table(path, columns=columns, filters=[(SOURCE_ID, "=", source_id)])
    return table.to_pandas()


def reference_sed_inputs(fit, photometry, log_mbh, template_path, cfg):
    """Curves and band points of the reference SED of one source.

    ``fit`` is the source's SED-fit row, ``photometry`` its band rows in
    table order, ``log_mbh`` its black-hole mass. The stellar curve is the
    SSP template normalised per solar mass and scaled to the host mass on
    the injection scale.
    """
    from qsokit.constants import C_CM_S
    from qsokit.sed.photon import nonir_kernel_map, sdss_ugriz_kernels

    from hotdust_clock.figures.fig4 import prepare_reference_sed
    from hotdust_clock.robustness.host_starlight import (
        mass_center,
        read_ssp_template,
        solar_lnu,
        template_per_mass,
    )

    m = cfg.section("attenuation.reference_mass")
    h = cfg.section("robustness.host_starlight")
    bell = h.section("bell_mass_to_light")
    grid = cfg.section("reference_sed.wave_um")
    wave = np.logspace(
        np.log10(grid.get("lo")), np.log10(grid.get("hi")), int(grid.get("n"))
    )
    native_wave, native_flux = read_ssp_template(template_path)
    g_kernel, r_kernel = sdss_ugriz_kernels()[1:3]
    lnu_r = solar_lnu(bell.get("solar_r_ab_mag"))

    def template(w):
        return template_per_mass(
            w,
            native_wave,
            native_flux,
            g_kernel=g_kernel,
            r_kernel=r_kernel,
            bell_a=bell.get("intercept"),
            bell_b=bell.get("slope"),
            solar_lnu_r=lnu_r,
            c_cm_s=C_CM_S,
        )

    log_mass = float(
        mass_center(
            log_mbh,
            float(fit["z"]),
            anchor_mass=m.get("log_mstar_local"),
            anchor_mbh=m.get("log_mbh"),
            gamma=m.get("evolution.gamma"),
            slope=m.get("evolution.slope"),
            mass_offset=h.get("injection_mass_offset"),
        )
    )
    curves, points = prepare_reference_sed(
        wave,
        fit,
        photometry,
        template,
        log_host_mass=log_mass,
        kernels=nonir_kernel_map(),
        cosmology=cfg.cosmology("cosmology.sed"),
    )
    return wave, curves, points, log_mass


def _compute_reference_sed(paths, out: DerivedDir, cfg):
    sid = cfg.get("reference_sed.source_id")
    fits = _one_row(paths["fit_table"], sid)
    if len(fits) != 1:
        raise ValueError(f"{sid}: expected one SED-fit row, found {len(fits)}")
    fit = fits.iloc[0].to_dict()
    phot = _one_row(paths["photometry_long"], sid)
    if phot.empty:
        raise ValueError(f"{sid}: no photometry")
    parents = _one_row(paths["parents"], sid, columns=[SOURCE_ID, LOG_MBH])
    if len(parents) != 1:
        raise ValueError(f"{sid}: expected one parent row, found {len(parents)}")
    log_mbh = float(parents[LOG_MBH].iloc[0])
    wave, curves, points, log_mass = reference_sed_inputs(
        fit, phot.to_dict(orient="records"), log_mbh, paths["stellar_template"], cfg
    )
    out.write_arrays(
        REFERENCE_SED,
        wave=wave,
        **{f"curve_{k}": curves[k] for k in CURVES},
        **{f"band_{k}": points[k] for k in POINTS},
    )
    out.write_json(
        REFERENCE_SED_META,
        {
            "source_id": sid,
            "z": float(fit["z"]),
            "log_mbh": log_mbh,
            "log_host_mass_injection_scale": log_mass,
            "bands": phot["band"].tolist(),
            "kinds": phot["kind"].tolist(),
            "chi2": float(fit["chi2"]),
            "n_detected": int(np.sum(points["detected"])),
            "units": "lambda L_lambda in erg/s; band wavelengths in rest-frame um",
        },
    )
    return {"source_id": sid}


# --- aperture


def _resolve_aperture(inputs, run, cfg):
    root = _input(inputs, "aperture_stacks")
    groups = cfg.get("robustness.aperture.groups")
    paths = {"members": _existing(root / APERTURE_MEMBERS, "aperture_stacks:members")}
    for b in range(int(cfg.get("bins.oii"))):
        for g in groups:
            rel = APERTURE_DRAW_FILE.format(b=b, g=g)
            paths[f"bin{b}_{g}"] = _existing(root / rel, f"aperture_stacks:{rel}")
    return paths, dict.fromkeys(paths, root)


def _compute_aperture(paths, out: DerivedDir, cfg):
    groups = list(cfg.get("robustness.aperture.groups"))
    n_bins = int(cfg.get("bins.oii"))
    oii0 = []
    for b in range(n_bins):
        per_bin = []
        for g in groups:
            with np.load(paths[f"bin{b}_{g}"], allow_pickle=False) as stored:
                per_bin.append(np.asarray(stored["oii0"]))
        oii0.append(per_bin)
    lengths = {len(v) for per_bin in oii0 for v in per_bin}
    if len(lengths) != 1:
        raise ValueError(f"unequal numbers of bootstrap line strengths: {lengths}")
    members = pd.read_parquet(
        paths["members"], columns=[SOURCE_ID, Z, "fiber_group", "matched_joint_main"]
    )
    if members[SOURCE_ID].duplicated().any():
        raise ValueError("aperture membership has duplicate sources")
    oii_ids = set(_members(_sources(out), n_bins=n_bins)[SOURCE_ID])
    if set(members[SOURCE_ID]) != oii_ids:
        raise ValueError("aperture membership differs from the [O II] sample")
    counts = members["fiber_group"].value_counts()
    if set(counts.index) != set(groups):
        raise ValueError(f"unexpected fibre groups {sorted(counts.index)}")
    matched = members.loc[members["matched_joint_main"].astype(bool)]
    out.write_arrays(APERTURE_DRAWS, oii0=np.asarray(oii0))
    out.write_json(
        APERTURE,
        {
            "groups": groups,
            "matched_redshift_median": float(matched[Z].median()),
            "counts_full_sample": {g: int(counts[g]) for g in groups},
            "counts_matched": {
                g: int((matched["fiber_group"] == g).sum()) for g in groups
            },
            "oii0": "bootstrap AGN-subtracted [O II] strength of the matched "
            "composite of each (bin, fibre group); axes (bin, group, bootstrap)",
        },
    )
    return {"n_bootstrap": lengths.pop()}


# --- host starlight


def _resolve_host(inputs, run, cfg):
    paths = {"refits": _input(inputs, "host_refits")}
    return paths, {"refits": None}


def host_refit_draws(frame: pd.DataFrame, *, n_draws: int) -> dict[int, pd.DataFrame]:
    """Split the refit table into the random host-mass draws.

    The table has one row per source and scenario; ``scenario_id`` of the
    random draws is ``scatter_d<k>``. Returns ``{k: rows}`` for ``k <
    n_draws`` with ``source_id``, ``status``, ``log_cf``, ``log_l5100``,
    ``log_mstar_injected``.
    """
    columns = [SOURCE_ID, "status", "log_cf", "log_l5100", "log_mstar_injected"]
    draws = {}
    for k in range(n_draws):
        rows = frame.loc[frame["scenario_id"] == f"scatter_d{k}", columns]
        if rows.empty:
            raise ValueError(f"no refits for host draw {k}")
        if rows[SOURCE_ID].duplicated().any():
            raise ValueError(f"duplicate sources in host draw {k}")
        draws[k] = rows.reset_index(drop=True)
    return draws


def host_draw_summaries(sources: pd.DataFrame, draws, cfg) -> dict:
    """Top-bin retention of both samples and re-ranked [O II] host masses.

    For every draw both samples are re-ranked (``refit_ranks``). Host masses
    on the injection scale are moved to the reference redshift and shifted
    back by the injection offset; their median in each re-ranked [O II] bin
    is recorded.
    """
    from hotdust_clock.robustness.host_starlight import mass_to_reference, refit_ranks

    m = cfg.section("attenuation.reference_mass.evolution")
    offset = float(cfg.get("robustness.host_starlight.injection_mass_offset"))
    populations: dict = {}
    mass_bins = []
    for pop, (column, n_key) in HOST_POPULATIONS.items():
        n_bins = int(cfg.get(n_key))
        baseline = sources.loc[sources[column] >= 0, [SOURCE_ID, Z, LOG_MBH, column]]
        rows = []
        for k, refit in draws.items():
            joined, summary = refit_ranks(
                baseline.reset_index(drop=True),
                refit,
                bin_column=column,
                n_bins=n_bins,
            )
            rows.append({"draw": k, **summary})
            if pop != "oii":
                continue
            ok = joined.loc[joined["refit_finite"]].merge(
                refit[[SOURCE_ID, "log_mstar_injected"]], on=SOURCE_ID, validate="1:1"
            )
            mass = (
                mass_to_reference(
                    ok["log_mstar_injected"].to_numpy(dtype=float),
                    ok[Z].to_numpy(dtype=float),
                    gamma=m.get("gamma"),
                    slope=m.get("slope"),
                    z_ref=m.get("z_ref"),
                )
                - offset
            )
            rank = ok["rank"].to_numpy()
            mass_bins.append(
                {
                    "draw": k,
                    "n_members": [int((rank == b).sum()) for b in range(n_bins)],
                    "median_log_mstar": [
                        float(np.median(mass[rank == b])) for b in range(n_bins)
                    ],
                }
            )
        populations[pop] = {"n_bins": n_bins, "draws": rows}
    return {"populations": populations, "oii_mass_bins": mass_bins}


def _compute_host(paths, out: DerivedDir, cfg):
    import pyarrow.parquet as pq

    n_draws = int(cfg.get("robustness.host_starlight.n_draws"))
    columns = [
        SOURCE_ID,
        "scenario_id",
        "status",
        "log_cf",
        "log_l5100",
        "log_mstar_injected",
    ]
    frame = pq.read_table(paths["refits"], columns=columns).to_pandas()
    summary = host_draw_summaries(
        _sources(out), host_refit_draws(frame, n_draws=n_draws), cfg
    )
    summary["mass_scale"] = (
        "Garn & Best scale at the reference redshift: injected mass moved to "
        "z_ref with the assumed evolution, minus the injection offset"
    )
    out.write_json(HOST, summary)
    return {"n_draws": n_draws}


_RESOLVE = {
    "sequence": _resolve_sequence,
    "line_fits": _resolve_line_fits,
    "reference_sed": _resolve_reference_sed,
    "aperture": _resolve_aperture,
    "host_starlight": _resolve_host,
}
_COMPUTE = {
    "sequence": _compute_sequence,
    "line_fits": _compute_line_fits,
    "reference_sed": _compute_reference_sed,
    "aperture": _compute_aperture,
    "host_starlight": _compute_host,
}


# ---------------------------------------------------------------- readers


def oii_log_cf(d: DerivedDir) -> np.ndarray:
    """CF coordinate of each [O II] bin: median physical log CF of its members."""
    from hotdust_clock.sample.bins import bin_log_cf_median

    meta = d.json(SEQUENCE_META)
    n_bins = int(meta["n_bins"])
    members = _members(_sources(d), n_bins=n_bins)
    table = d.table(SEQUENCE)
    counts = members[OII_BIN].value_counts().sort_index().to_numpy()
    if not np.array_equal(counts, table["n"].to_numpy()):
        raise ValueError("per-source table and [O II] sequence disagree on bin sizes")
    return bin_log_cf_median(
        members[LOG_CF].to_numpy(dtype=float),
        members[OII_BIN].to_numpy(),
        n_bins=n_bins,
    )


def _percentiles(table: pd.DataFrame, quantity: str) -> np.ndarray:
    return table[[f"{quantity}_{p}" for p in PERCENTILES]].to_numpy(dtype=float)


def oii_ratio_sequence(d: DerivedDir, *, ratio: str) -> Sequence:
    """[O II] SFR re-evaluated at another narrow-[Ne V] ratio ``r``.

    ``oii0(r) = oii0(r_fid) + (r_fid - r) * flux_nevn`` on the saved
    percentiles, with a symmetric error from the percentile half-widths
    (``oii.analysis.sfr_at_ratio``). ``ratio`` is ``"fiducial"``, ``"low"`` or
    ``"high"``; at ``"fiducial"`` this is the re-evaluation, not the
    posterior sequence returned by ``oii_sequence``.
    """
    from hotdust_clock.oii.analysis import sfr_at_ratio

    if ratio not in RATIOS:
        raise ValueError(f"ratio must be one of {RATIOS}")
    table = d.table(SEQUENCE)
    ratios = d.json(SEQUENCE_META)["narrow_line_ratio"]
    sfr, sigma = sfr_at_ratio(
        _percentiles(table, "flux_oii"),
        _percentiles(table, "flux_nevn"),
        _percentiles(table, "oii0"),
        table["l3000"].to_numpy(dtype=float),
        ratio=ratios[ratio],
        r_fid=ratios["fiducial"],
    )
    return Sequence(oii_log_cf(d), sfr, sigma, sigma)


def oii_sequence(d: DerivedDir, *, ratio: str) -> Sequence:
    """[O II] SFR per hot-dust bin.

    ``"fiducial"`` (r = 0.5): the posterior median and the distances to the
    16th and 84th percentiles across bootstraps (Figs. 2, 3, 10 and 11).
    ``"low"`` / ``"high"`` (r = 0 / 1.5): ``oii_ratio_sequence``.
    """
    if ratio != "fiducial":
        return oii_ratio_sequence(d, ratio=ratio)
    table = d.table(SEQUENCE)
    p16, p50, p84 = _percentiles(table, "sfr").T
    return Sequence(oii_log_cf(d), p50, p50 - p16, p84 - p50)


def ratio_band(d: DerivedDir) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fig. 10 shaded band: CF and the lower/upper SFR over r = 0 ... 1.5."""
    low = oii_ratio_sequence(d, ratio="low")
    high = oii_ratio_sequence(d, ratio="high")
    return low.log_cf, np.minimum(low.sfr, high.sfr), np.maximum(low.sfr, high.sfr)


def fig6_payload(d: DerivedDir) -> dict:
    """Argument of ``figures.fig6.render_fig6``."""
    arrays = d.arrays(LINE_FITS)
    bins = [
        {
            "flux": arrays["flux"][i],
            "err": arrays["err"][i],
            "wave": arrays["wave"],
            "draws": arrays["draws"][i],
        }
        for i in range(len(arrays["flux"]))
    ]
    return {"cf": oii_log_cf(d), "bins": bins}


def fig4_inputs(d: DerivedDir) -> dict:
    """``wave``, ``components`` and ``photometry`` of ``render_fig4``."""
    a = d.arrays(REFERENCE_SED)
    return {
        "wave": a["wave"],
        "components": {k: a[f"curve_{k}"] for k in CURVES},
        "photometry": {k: a[f"band_{k}"] for k in POINTS},
    }


def aperture_summary(d: DerivedDir, cfg) -> dict:
    """Missing [O II] fraction of the full sample from the survey contrasts."""
    from hotdust_clock.robustness.aperture import aperture_estimate

    meta = d.json(APERTURE)
    a = cfg.section("robustness.aperture")
    fit = a.section("profile_fit")
    groups = list(a.get("groups"))
    if meta["groups"] != groups:
        raise ValueError("aperture groups differ from the configuration")
    (n_lo, n_hi), (re_lo, re_hi) = fit.get("n_bounds"), fit.get("re_kpc_bounds")
    result = aperture_estimate(
        d.arrays(APERTURE_DRAWS)["oii0"],
        z=meta["matched_redshift_median"],
        counts=[meta["counts_full_sample"][g] for g in groups],
        diameter=np.asarray(a.get("fiber_diameter_arcsec"), dtype=float),
        cosmology=cfg.cosmology("cosmology.sed"),
        n_draws=int(a.get("contrast_draws.n")),
        seed=int(a.get("contrast_draws.seed")),
        initial=[tuple(x) for x in fit.get("initial")],
        bounds=([n_lo, re_lo], [n_hi, re_hi]),
        seeing=float(fit.get("seeing_arcsec")),
        order=int(fit.get("quadrature_order")),
    )
    result["redshift"] = float(meta["matched_redshift_median"])
    return result


def host_starlight_summary(d: DerivedDir, cfg, *, oii: Sequence, fir: Sequence) -> dict:
    """Top-bin retention and the change of the Garn & Best reference.

    The re-ranked [O II] bin masses of each draw sit on the fixed [O II] CF
    coordinates, are interpolated to the FIR coordinates and evaluated at the
    FIR SFRs; the mean over draws is compared with the fixed reference mass.
    """
    from hotdust_clock.robustness.host_starlight import mapped_reference

    data = d.json(HOST)
    retention = {
        pop: float(
            np.mean([r["n_top_retained"] / r["n_original_top"] for r in rec["draws"]])
        )
        for pop, rec in data["populations"].items()
    }
    masses = [row["median_log_mstar"] for row in data["oii_mass_bins"]]
    mapped = mapped_reference(
        masses, oii.log_cf, fir.log_cf, fir.sfr, reference_mass=_reference_mass(cfg)
    )
    return {"retention": retention, **mapped}


def _reference_mass(cfg) -> float:
    m = cfg.section("attenuation.reference_mass")
    e = m.section("evolution")
    return reference_log_mstar(
        m.get("log_mstar_local"),
        gamma=e.get("gamma"),
        z_ref=e.get("z_ref"),
        slope=e.get("slope"),
    )


# ---------------------------------------------------------------- numbers


def numbers(d: DerivedDir, cfg) -> list[Number]:
    """Manuscript numbers of the [O II] and attenuation analysis."""
    from hotdust_clock.figures.fig2 import av_cf_fit

    here = "hotdust_clock.oii.derived"
    sed_meta = d.json(REFERENCE_SED_META)
    oii = oii_sequence(d, ratio="fiducial")
    fir = _fir_sequence(d, "main8", shifted=True)
    cf, av, av_lo, av_hi = av_with_linear_ends(oii, fir)
    fit = av_cf_fit(cf, av, av_lo, av_hi)
    ref = _reference_mass(cfg)
    local = float(cfg.get("attenuation.reference_mass.log_mstar_local"))
    ref_av = garn_best_av(fir.sfr, log_mstar=ref)[0]
    lowest_cf = int(np.argmin(fir.log_cf))
    sources = _sources(d)
    oii_rows = sources[OII_BIN] >= 0
    h = cfg.section("robustness.host_starlight")
    slope = float(cfg.get("attenuation.reference_mass.evolution.slope"))
    ap = aperture_summary(d, cfg)
    host = host_starlight_summary(d, cfg, oii=oii, fir=fir)
    fit_where = f"{here}.numbers: figures.fig2.av_cf_fit(av_with_linear_ends)"
    host_where = f"{here}.host_starlight_summary: host_starlight.mapped_reference"
    return [
        Number("oii.av_cf_slope", fit["slope"], "1.79", fit_where),
        Number("oii.av_cf_slope_se", fit["slope_se"], "0.18", fit_where),
        Number("oii.av_cf_intercept", fit["intercept"], "2.080", fit_where),
        Number("oii.av_cf_intercept_se", fit["intercept_se"], "0.035", fit_where),
        Number(
            "oii.reference_av_change",
            float(ref_av[np.argmax(fir.sfr)] - ref_av[np.argmin(fir.sfr)]),
            "0.1",
            f"{here}.numbers: garn_best_av at the highest minus lowest FIR SFR",
        ),
        Number(
            "oii.av_deficit_lowest_cf",
            float(ref_av[lowest_cf] - av[lowest_cf]),
            "1.3",
            f"{here}.numbers: garn_best_av minus A_V^eff in the lowest-CF FIR bin",
        ),
        Number(
            "oii.median_log_mbh",
            float(np.median(sources.loc[oii_rows, LOG_MBH].to_numpy(dtype=float))),
            "8.9",
            f"{here}.numbers: median log M_BH of the [O II] sample",
        ),
        Number(
            "oii.reference_log_mstar",
            ref,
            "10.97",
            "hotdust_clock.attenuation.reference_log_mstar",
        ),
        Number(
            "oii.mass_evolution_delta_av",
            float(
                garn_best_av(1.0, log_mstar=ref)[0]
                - garn_best_av(1.0, log_mstar=local)[0]
            ),
            "-0.18",
            f"{here}.numbers: garn_best_av at the evolved minus the local mass",
        ),
        Number(
            "oii.aperture_redshift",
            ap["redshift"],
            "1.178",
            f"{here}.aperture_summary",
        ),
        Number(
            "oii.aperture_missing_fraction",
            ap["missing_fraction"],
            "11%",
            f"{here}.aperture_summary: robustness.aperture.aperture_estimate",
        ),
        Number(
            "oii.aperture_missing_dex",
            ap["missing_dex"],
            "0.05",
            f"{here}.aperture_summary: robustness.aperture.aperture_estimate",
        ),
        Number(
            "oii.host_mass_scatter_dex",
            float(h.get("forward_scatter_dex")) / slope,
            "0.25",
            "config: robustness.host_starlight.forward_scatter_dex / slope",
        ),
        Number(
            "oii.host_top_retention_oii",
            host["retention"]["oii"],
            "96%",
            f"{here}.host_starlight_summary",
        ),
        Number(
            "oii.host_top_retention_fir",
            host["retention"]["fir"],
            "88%",
            f"{here}.host_starlight_summary",
        ),
        Number(
            "oii.host_delta_av_min",
            float(np.min(host["delta"])),
            "-0.03",
            host_where,
        ),
        Number(
            "oii.host_delta_av_max",
            float(np.max(host["delta"])),
            "+0.04",
            host_where,
        ),
        Number(
            "oii.reference_sed_chi2",
            float(sed_meta["chi2"]),
            "10.02",
            f"{here}.reference_sed (fit table)",
        ),
        Number(
            "oii.reference_sed_n_detected",
            int(sed_meta["n_detected"]),
            "8",
            f"{here}.reference_sed (bands)",
        ),
    ]

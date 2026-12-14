"""Restartable source-keyed host and alternative-torus fitting jobs.

Input products are explicit paths; use ``--help`` for the table contracts.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import qsokit.sed.censoring as censoring_module
import qsokit.sed.linear_fit as linear_fit_module
import qsokit.sed.models as models_module
import qsokit.sed.photon as photon_module
from qsokit.errors import QsoKitError
from qsokit.hashing import file_sha256
from qsokit.sed.linear_fit import fit_source
from qsokit.sed.photon import nonir_kernel_map
from qsokit.sed.resume_hash import build_sed_model_contract
from qsokit.sed.sample_photometry import source_photometry_from_products

from hotdust_clock.config import load_config
from hotdust_clock.oii.checkpoints import Unit, digest, run_units, scientific_signature
from hotdust_clock.robustness import cat3d, host_starlight
from hotdust_clock.sample.table import LOG_MBH, SOURCE_ID, Z


def _worker_state(kind, cosmology_name, cache_path, settings):
    from astropy import cosmology

    state = {
        "cosmology": getattr(cosmology, cosmology_name),
        "kernels": nonir_kernel_map(),
    }
    if kind == "cat3d":
        state["grid"] = cat3d.Grid(
            cache_path,
            inclinations=settings["inclinations_deg"],
            type1_indices=settings["type1_indices"],
            coarse_offsets=settings["coarse_offsets"],
            av_bound_atol=settings["av_bound_atol"],
        )
    return state


def _host_worker(payload, state):
    if "input_error" in payload:
        raise ValueError(payload["input_error"])
    phot = payload["phot"]
    settings = payload["settings"]
    center = host_starlight.mass_center(
        payload["log_mbh"],
        phot.z,
        anchor_mass=settings["anchor_mass"],
        anchor_mbh=settings["anchor_mbh"],
        gamma=settings["gamma"],
        slope=settings["slope"],
        mass_offset=settings["mass_offset"],
    )
    expected = np.asarray(payload["per_mass"], dtype=float) * 10.0 ** float(center)
    results = {}
    scenarios = [(f"draw:{i}", i, 1.0) for i in range(settings["n_draws"])]
    scenarios.extend(
        (f"coherent:{factor:g}", None, factor) for factor in settings["multipliers"]
    )
    for label, draw, factor in scenarios:
        delta = host_starlight.perturbed_host_flux(
            expected,
            phot.source_id,
            draw,
            seed=settings["seed"],
            sigma_dex=settings["scatter"] / settings["slope"],
            multiplier=factor,
        )
        shifted = host_starlight.inject_photometry(phot, delta)
        fitted = fit_source(
            shifted,
            include_cal=True,
            kernel_map=state["kernels"],
            cosmo=state["cosmology"],
        )
        if fitted.status != "ok":
            raise RuntimeError(f"{label}: fit returned {fitted.status}")
        latent = (
            0.0
            if draw is None
            else host_starlight.source_normal(
                phot.source_id, draw, seed=settings["seed"]
            )
        )
        residual = settings["scatter"] / settings["slope"] * latent
        injected_mass = (
            None if factor == 0 else float(center + residual + np.log10(factor))
        )
        results[label] = {
            "draw_id": draw,
            "host_mass_residual_dex": residual,
            "host_log_mass_injected": injected_mass,
            "effective_host_multiplier": factor * 10.0**residual,
            "fit": asdict(fitted),
            "delta_jy": delta,
            "host_log_mass_reference": float(center),
        }
    return results


def _cat3d_worker(payload, state):
    if "input_error" in payload:
        raise ValueError(payload["input_error"])
    settings = payload["settings"]
    result = cat3d.fit_one_nobb_fitsbase(
        state["grid"],
        payload["phot"],
        state["kernels"],
        SimpleNamespace(**payload["baseline"]),
        cosmo=state["cosmology"],
        refine_ns=settings["refine_ns"],
        main_n=settings["main_n"],
        coarse_slack=settings["coarse_slack"],
    )
    result.pop("timing_seconds", None)
    if result["best"] is None:
        raise RuntimeError("no accepted candidate")
    return result


def prepare_units(
    kind, long, sources, *, config, per_mass=None, fits=None, cache_path=None
):
    """Prepare complete input fingerprints and source-keyed work payloads."""
    if sources[SOURCE_ID].duplicated().any():
        raise ValueError("source identifiers must be unique")
    groups = {key: group for key, group in long.groupby(SOURCE_ID, sort=False)}
    source_rows = sources.set_index(SOURCE_ID)
    common = scientific_signature(
        [
            sys.modules[__name__],
            cat3d,
            host_starlight,
            linear_fit_module,
            censoring_module,
            models_module,
            photon_module,
        ]
    )
    common["cosmology"] = config.get("cosmology.sed")
    common["sed_contract"] = build_sed_model_contract(include_cal=True)
    if kind == "host":
        h = config.section("robustness.host_starlight")
        m = config.section("attenuation.reference_mass")
        settings = {
            "n_draws": h.get("n_draws"),
            "multipliers": h.get("coherent_multipliers"),
            "seed": h.get("seed"),
            "scatter": h.get("forward_scatter_dex"),
            "mass_offset": h.get("injection_mass_offset"),
            "anchor_mass": m.get("log_mstar_local"),
            "anchor_mbh": m.get("log_mbh"),
            "gamma": m.get("evolution.gamma"),
            "slope": m.get("evolution.slope"),
        }
        if per_mass is None:
            raise ValueError("host reference flux table is required")
        mass_rows = per_mass.set_index([SOURCE_ID, "band"])
    elif kind == "cat3d":
        c = config.section("robustness.cat3d")
        settings = {
            key: c.get(key)
            for key in (
                "inclinations_deg",
                "type1_indices",
                "coarse_offsets",
                "av_bound_atol",
                "refine_ns",
                "main_n",
                "coarse_slack",
            )
        }
        if fits is None or cache_path is None:
            raise ValueError(
                "one baseline fit per source and a model cache are required"
            )
        fit_rows = fits.set_index(SOURCE_ID)
        common["grid_sha256"] = file_sha256(Path(cache_path))
    else:
        raise ValueError("unknown job kind")
    units = []
    for _, source in sources.iterrows():
        sid = str(source[SOURCE_ID])
        source_frame = pd.DataFrame([{SOURCE_ID: sid, Z: source[Z]}])
        raw = groups.get(sid, long.iloc[0:0])
        try:
            if raw.empty:
                raise ValueError("source has no photometry")
            phot = source_photometry_from_products(raw, source_frame)[0]
            if kind == "host":
                flux = [
                    float(mass_rows.loc[(sid, band.band), "host_fnu_jy_per_msun"])
                    for band in phot.bands
                ]
                payload = {
                    "phot": phot,
                    "per_mass": flux,
                    "log_mbh": float(source_rows.loc[sid, LOG_MBH]),
                    "settings": settings,
                }
            else:
                row = fit_rows.loc[sid]
                names = (
                    "chi2",
                    "cens_deviance",
                    "log_cf",
                    "l_dust_1to3",
                    "log_l5100",
                    "dust_model",
                    "disk_amp",
                    "av_smc",
                )
                baseline = {
                    key: int(row[key]) if key == "dust_model" else float(row[key])
                    for key in names
                }
                payload = {"phot": phot, "baseline": baseline, "settings": settings}
            identity = payload
        except (ValueError, KeyError, TypeError, QsoKitError) as exc:
            payload = {"input_error": f"{type(exc).__name__}: {exc}"}
            identity = {
                "error": payload["input_error"],
                "photometry": raw.astype(object)
                .where(pd.notna(raw), None)
                .to_dict("records"),
                "source": source_frame.astype(object)
                .where(pd.notna(source_frame), None)
                .to_dict("records"),
            }
        units.append(
            Unit(
                f"{kind}:{sid}",
                digest({"kind": kind, "software": common, "payload": identity}),
                payload,
            )
        )
    return units


def main(argv=None):
    if argv is None:
        argv = sys.argv[1:]
    if argv and argv[0] == "host-table":
        return _host_table_main(argv[1:])
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("host", "cat3d"))
    parser.add_argument(
        "--photometry", type=Path, required=True, help="long-band parquet"
    )
    parser.add_argument(
        "--sources", type=Path, required=True, help="unique source parquet"
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--max-new", type=int)
    parser.add_argument(
        "--host-per-mass", type=Path, help="source, band, host_fnu_jy_per_msun parquet"
    )
    parser.add_argument("--fits", type=Path, help="baseline FitTable parquet")
    parser.add_argument("--grid-cache", type=Path, help="alternative-torus grid cache")
    args = parser.parse_args(argv)
    if args.kind == "host" and args.host_per_mass is None:
        parser.error("host requires --host-per-mass")
    if args.kind == "cat3d" and (args.fits is None or args.grid_cache is None):
        parser.error("cat3d requires --fits and --grid-cache")
    cfg = load_config(args.config)
    units = prepare_units(
        args.kind,
        pd.read_parquet(args.photometry),
        pd.read_parquet(args.sources),
        config=cfg,
        per_mass=pd.read_parquet(args.host_per_mass) if args.host_per_mass else None,
        fits=pd.read_parquet(args.fits) if args.fits else None,
        cache_path=args.grid_cache,
    )
    work = _host_worker if args.kind == "host" else _cat3d_worker
    report = run_units(
        units,
        args.output,
        work=work,
        n_proc=args.workers,
        initializer=_worker_state,
        initargs=(
            args.kind,
            cfg.get("cosmology.sed"),
            args.grid_cache,
            dict(cfg.section("robustness.cat3d").data)
            if args.kind == "cat3d"
            else None,
        ),
        max_new=args.max_new,
    )
    print(json.dumps(report, sort_keys=True))
    return 1 if report["failed"] or report["conflicts"] else 0


def _host_table_main(argv):
    """Validate the original inputs and export all host checkpoint draws."""
    import os
    import tempfile

    from hotdust_clock.robustness.host_table import host_checkpoint_table

    parser = argparse.ArgumentParser(description=_host_table_main.__doc__)
    for name in (
        "photometry",
        "sources",
        "host-per-mass",
        "config",
        "checkpoints",
        "output",
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    units = prepare_units(
        "host",
        pd.read_parquet(args.photometry),
        pd.read_parquet(args.sources),
        config=cfg,
        per_mass=pd.read_parquet(args.host_per_mass),
    )
    table = host_checkpoint_table(
        args.checkpoints, units, n_draws=cfg.get("robustness.host_starlight.n_draws")
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(
        prefix=".host-table-", suffix=".parquet", dir=args.output.parent
    )
    os.close(fd)
    try:
        table.to_parquet(temp, index=False)
        os.replace(temp, args.output)
    finally:
        Path(temp).unlink(missing_ok=True)
    print(
        json.dumps(
            {"rows": len(table), "failed_rows": int(table.status.ne("ok").sum())}
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

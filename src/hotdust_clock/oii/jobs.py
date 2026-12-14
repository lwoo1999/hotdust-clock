"""Restartable optical bootstrap and line-fitting jobs.

Run ``python -m hotdust_clock.oii.jobs --help`` for the input contract.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import qsokit.spectra.composite as composite_module
import qsokit.spectra.continuum as continuum_module
import qsokit.spectra.fe2 as fe2_module
import qsokit.spectra.gauss as gauss_module
import qsokit.spectra.lines as lines_module
from qsokit.hashing import file_sha256
from qsokit.spectra.composite import sigma_pix_from_bootstraps

from hotdust_clock.config import load_config
from hotdust_clock.oii import analysis
from hotdust_clock.oii.analysis import fit_composite
from hotdust_clock.oii.checkpoints import (
    Unit,
    digest,
    read_record,
    run_units,
    scientific_signature,
    unit_path,
)
from hotdust_clock.sample.table import OII_BIN, SOURCE_ID


def _open_spectra(spectra_path, ids_path):
    ids = pd.read_parquet(ids_path)[SOURCE_ID].astype(str).tolist()
    return np.load(spectra_path, mmap_mode="r", allow_pickle=False), {
        sid: i for i, sid in enumerate(ids)
    }


def _bootstrap_worker(payload, spectra):
    if "input_error" in payload:
        raise ValueError(payload["input_error"])
    cube, positions = spectra
    rows = np.asarray([positions[sid] for sid in payload["source_ids"]], dtype=int)
    values = np.nanmedian(cube[rows, 0], axis=0)
    if not np.isfinite(values).all():
        raise ValueError("bootstrap composite contains non-finite values")
    return {"flux": values.astype(np.float32)}


def _mcmc_worker(payload, _state):
    checkpoint = Unit(payload["bootstrap_key"], payload["bootstrap_input_hash"], {})
    record = read_record(payload["bootstrap_path"], checkpoint)
    if (
        record is None
        or record["status"] != "ok"
        or record["result_hash"] != payload["bootstrap_result_hash"]
    ):
        raise ValueError("bootstrap checkpoint changed during fitting")
    np.random.seed(payload["seed"])
    chain = fit_composite(
        np.asarray(record["result"]["flux"], dtype=float),
        np.asarray(payload["sigma"], dtype=float),
        np.asarray(payload["p0s"], dtype=float),
        **payload["options"],
    )
    options = payload["options"]
    discard = (
        options["discard"]
        if options["n_steps"] > options["discard"]
        else max(0, options["n_steps"] // 3)
    )
    n_flat = options["n_walkers"] * ((options["n_steps"] - discard) // options["thin"])
    if chain.shape != (n_flat, 10) or not np.isfinite(chain).all():
        raise ValueError("line fit produced an invalid chain")
    return {"chain": chain}


def bootstrap_units(
    spectra_path, ids_path, bins_path, *, n_bins, n_bootstrap, seed_offset
):
    """Identify members and prepare the original per-bin bootstrap draws."""
    ids = pd.read_parquet(ids_path)[SOURCE_ID].astype(str)
    bins = pd.read_parquet(bins_path, columns=[SOURCE_ID, OII_BIN])
    if ids.duplicated().any() or bins[SOURCE_ID].duplicated().any():
        raise ValueError("source identifiers must be unique")
    index = {sid: i for i, sid in enumerate(ids)}
    file_hash = file_sha256(Path(spectra_path))
    ids_hash = file_sha256(Path(ids_path))
    software = scientific_signature(
        [
            sys.modules[__name__],
            analysis,
            composite_module,
            lines_module,
            continuum_module,
            fe2_module,
            gauss_module,
        ]
    )
    units = []
    for bin_id in range(n_bins):
        members = bins.loc[bins[OII_BIN] == bin_id, SOURCE_ID].astype(str).tolist()
        invalid = len(members) < 2 or any(s not in index for s in members)
        if not invalid:
            rng = np.random.default_rng(bin_id + seed_offset)
        for draw in range(n_bootstrap):
            if invalid:
                payload = {"input_error": f"invalid or missing members in bin {bin_id}"}
            else:
                draws = rng.choice(len(members), size=len(members), replace=True)
                payload = {"source_ids": [members[i] for i in draws]}
            contract = {
                "stage": "bootstrap-v1",
                "software": software,
                "spectra_sha256": file_hash,
                "ids_sha256": ids_hash,
                "members": members,
                "bin": bin_id,
                "draw": draw,
                "seed_offset": seed_offset,
                **payload,
            }
            units.append(
                Unit(f"bin:{bin_id}:bootstrap:{draw}", digest(contract), payload)
            )
    return units


def mcmc_units(boot_units, checkpoint_dir, p0s, *, n_bins, n_bootstrap, seed, options):
    """Build MCMC units only when a bin's full bootstrap set is verified."""
    units, blocked = [], []
    software = scientific_signature(
        [
            sys.modules[__name__],
            analysis,
            composite_module,
            lines_module,
            continuum_module,
            fe2_module,
            gauss_module,
        ]
    )
    software["templates"] = [file_sha256(path) for path in fe2_module.template_paths()]
    by_key = {u.key: u for u in boot_units}
    p0s_data = np.asarray(p0s).tolist()
    for bin_id in range(n_bins):
        records = []
        try:
            for draw in range(n_bootstrap):
                unit = by_key[f"bin:{bin_id}:bootstrap:{draw}"]
                record = read_record(unit_path(checkpoint_dir, unit.key), unit)
                if record is None or record["status"] != "ok":
                    raise ValueError("bootstrap unit missing or failed")
                records.append(record)
            composites = np.asarray(
                [r["result"]["flux"] for r in records], dtype=np.float32
            )
            sigma, valid, _, _ = sigma_pix_from_bootstraps(composites)
            if not valid.all():
                raise ValueError("bootstrap composite invalid")
        except (ValueError, KeyError, OSError) as exc:
            blocked.append({"bin": bin_id, "error": str(exc)})
            continue
        sigma_data = sigma.tolist()
        for draw, record in enumerate(records):
            seed_hex = digest({"seed": seed, "bin": bin_id, "draw": draw})
            seed_value = [int(seed_hex[i : i + 8], 16) for i in range(0, 32, 8)]
            key = f"bin:{bin_id}:bootstrap:{draw}"
            payload = {
                "bootstrap_path": str(unit_path(checkpoint_dir, key)),
                "bootstrap_key": key,
                "bootstrap_input_hash": record["input_hash"],
                "bootstrap_result_hash": record["result_hash"],
                "sigma": sigma_data,
                "p0s": p0s_data,
                "seed": seed_value,
                "options": options,
            }
            contract = {
                "stage": "mcmc-v1",
                "software": software,
                "bootstrap_hash": record["result_hash"],
                "bootstrap_input_hash": record["input_hash"],
                "sigma": sigma_data,
                "p0s": p0s_data,
                "seed": seed_value,
                "options": options,
            }
            units.append(Unit(f"bin:{bin_id}:mcmc:{draw}", digest(contract), payload))
    return units, blocked


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("bootstrap", "mcmc"))
    parser.add_argument("--spectra", type=Path, required=True, help="specm NPY cube")
    parser.add_argument(
        "--ids", type=Path, required=True, help="source-ID parquet aligned to cube"
    )
    parser.add_argument(
        "--bins", type=Path, required=True, help="source-ID and optical-bin parquet"
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--max-new", type=int)
    parser.add_argument(
        "--p0s", type=Path, help="line-fit starting-position NPY, required for MCMC"
    )
    parser.add_argument(
        "--mcmc-seed", type=int, help="reproducible base seed, required for MCMC"
    )
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    n_bins, n_boot = cfg.get("bins.oii"), cfg.get("oii.mcmc.n_bootstrap")
    boot = bootstrap_units(
        args.spectra,
        args.ids,
        args.bins,
        n_bins=n_bins,
        n_bootstrap=n_boot,
        seed_offset=cfg.get("oii.bootstrap_seed_offset"),
    )
    if args.stage == "bootstrap":
        report = run_units(
            boot,
            args.output / "bootstrap",
            work=_bootstrap_worker,
            n_proc=args.workers,
            initializer=_open_spectra,
            initargs=(args.spectra, args.ids),
            max_new=args.max_new,
        )
    else:
        if args.p0s is None or args.mcmc_seed is None:
            parser.error("MCMC requires --p0s and --mcmc-seed")
        p0s = np.load(args.p0s, allow_pickle=False)
        options = {
            "n_walkers": cfg.get("oii.mcmc.n_walkers"),
            "n_steps": cfg.get("oii.mcmc.n_steps"),
            "discard": cfg.get("oii.mcmc.discard"),
            "thin": cfg.get("oii.mcmc.thin"),
        }
        units, blocked = mcmc_units(
            boot,
            args.output / "bootstrap",
            p0s,
            n_bins=n_bins,
            n_bootstrap=n_boot,
            seed=args.mcmc_seed,
            options=options,
        )
        report = run_units(
            units,
            args.output / "mcmc",
            work=_mcmc_worker,
            n_proc=args.workers,
            max_new=args.max_new,
        )
        report["blocked_bins"] = blocked
    print(json.dumps(report, sort_keys=True))
    return (
        1
        if report["failed"] or report["conflicts"] or report.get("blocked_bins")
        else 0
    )


if __name__ == "__main__":
    raise SystemExit(main())

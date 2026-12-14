"""Derived products and numbers of the torus-model and orientation tests.

``export`` collects the per-source CAT3D-WIND refits written by
``python -m hotdust_clock.robustness.jobs cat3d`` into one table; ``numbers``
summarises it and evaluates the analytic orientation scatter.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from hotdust_clock.config import Config
from hotdust_clock.derived import DerivedDir, Number
from hotdust_clock.robustness.cat3d import compare_log_cf
from hotdust_clock.robustness.inclination import central_half_width_dex
from hotdust_clock.sample.table import LOG_CF, OII_BIN, OUT_OF_SAMPLE, SOURCE_ID

CAT3D_TABLE = "robustness/cat3d.parquet"
LOG_CF_CAT3D = "log_cf_cat3d"
_PREFIX = "cat3d:"


def read_cat3d_checkpoints(directory: Path) -> tuple[pd.DataFrame, str]:
    """Per-source adopted and CAT3D-WIND ``log CF`` from a checkpoint directory.

    Every unit must have finished successfully. Returns the table sorted by
    source id and a sha256 over the sorted ``(key, result_hash)`` pairs.
    """
    rows, ident, failed = [], [], []
    for path in sorted(Path(directory).glob("*.json")):
        rec = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(rec, dict) or "key" not in rec:
            continue
        if not rec["key"].startswith(_PREFIX):
            raise ValueError(f"unexpected unit {rec['key']!r}")
        if rec["status"] != "ok":
            failed.append(rec["key"])
            continue
        best = rec["result"]["best"]
        rows.append(
            {
                SOURCE_ID: rec["key"][len(_PREFIX) :],
                "log_cf_baseline": float(rec["result"]["baseline"]["log_cf"]),
                LOG_CF_CAT3D: float(best["log_cf_cat3d_nobb"]),
                "incl_deg": float(best["incl_deg"]),
                "objective": float(best["objective"]),
                "objective_baseline": float(rec["result"]["baseline"]["objective"]),
            }
        )
        ident.append(f"{rec['key']}:{rec['result_hash']}")
    if failed:
        raise ValueError(f"{len(failed)} CAT3D units failed, e.g. {failed[:3]}")
    table = pd.DataFrame(rows).sort_values(SOURCE_ID, ignore_index=True)
    digest = hashlib.sha256("\n".join(sorted(ident)).encode()).hexdigest()
    return table, digest


def export(inputs: Config, out: DerivedDir, cfg: Config) -> dict:
    """Write ``robustness/cat3d.parquet`` for the [O II] sample.

    The adopted ``log CF`` comes from the per-source table; it must equal the
    baseline stored with each refit, and the refits must cover the sample
    exactly.
    """
    table, digest = read_cat3d_checkpoints(Path(inputs.get("cat3d_results")))
    sources = pd.read_parquet(
        out.path("sources.parquet"), columns=[SOURCE_ID, LOG_CF, OII_BIN]
    )
    members = sources[sources[OII_BIN] != OUT_OF_SAMPLE]
    if set(members[SOURCE_ID]) != set(table[SOURCE_ID]) or len(table) != len(members):
        raise ValueError("CAT3D refits do not cover the [O II] sample exactly")
    table = table.merge(
        members[[SOURCE_ID, LOG_CF]], on=SOURCE_ID, validate="one_to_one"
    )
    if not np.array_equal(
        table[LOG_CF].to_numpy(), table["log_cf_baseline"].to_numpy()
    ):
        raise ValueError("refit baselines differ from the adopted log CF")
    table = table.drop(columns="log_cf_baseline")
    out.write_table(CAT3D_TABLE, table)
    return {
        "inputs": {"cat3d_results": {"units": len(table), "sha256": digest}},
        "notes": "CAT3D-WIND refits (no hot blackbody) of the [O II] sample",
    }


def numbers(d: DerivedDir, cfg: Config) -> list[Number]:
    t = d.table(CAT3D_TABLE)
    c = compare_log_cf(
        t[LOG_CF], t[LOG_CF_CAT3D], within_dex=cfg.get("robustness.cat3d.within_dex")
    )
    where = "robustness.cat3d.compare_log_cf"
    out = [
        Number("robustness.cat3d_n", c["n"], "25,886", where),
        Number("robustness.cat3d_median_offset", c["median"], "+0.0395", where),
        Number("robustness.cat3d_p16", c["p16"], "+0.019", where),
        Number("robustness.cat3d_p84", c["p84"], "+0.053", where),
        Number("robustness.cat3d_frac_within", c["frac_within"], "99.64%", where),
        Number("robustness.cat3d_spearman_rho", c["spearman_rho"], "0.9955", where),
    ]
    return out + numbers_inclination(cfg)


def numbers_inclination(cfg: Config) -> list[Number]:
    """Half-widths of the central log CF interval for three viewing cones."""
    out = []
    inc = cfg.section("robustness.inclination")
    printed = {30: "0.035", 45: "0.083", 60: "0.16"}
    for theta in inc.get("cone_half_angles_deg"):
        width = central_half_width_dex(theta, coverage=inc.get("coverage"))
        out.append(
            Number(
                f"robustness.inclination_half_width_{theta}deg",
                width,
                printed[theta],
                "robustness.inclination.central_half_width_dex",
            )
        )
    return out

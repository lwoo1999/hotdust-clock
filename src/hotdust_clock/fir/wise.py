"""WISE bands of one hot-dust bin: W1/W2 catalog medians, W3/W4 image stacks."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from qsokit.fir.estimators import (
    bolometric_flux_from_inverse_lbol,
    bootstrap_estimates,
    err16_84,
    estimate_B,
    shared_bootstrap_draws,
)

WISE_BANDS = ("W1", "W2", "W3", "W4")
CATALOG_BANDS = 2


def bin_draw_seed(bin_id: int) -> int:
    """Seed of one bin's member draws, shared by W1/W2 and the image stacks."""
    return 2 + 10 * int(bin_id)


@dataclass(frozen=True)
class WiseBand:
    """Flux densities of the four WISE bands and their SED-model members.

    ``z_lists`` and ``w_lists`` hold, per band, the redshifts and inverse
    bolometric weights of the members that band actually used, which is what
    the multi-band SED model reduces over.
    """

    flux4: np.ndarray
    err4: np.ndarray
    z_lists: tuple[np.ndarray, ...]
    w_lists: tuple[np.ndarray, ...]
    w4_estimator: str
    w3_cal: float
    w4_cal: float
    members_verified: bool = True


def read_persource(path: str | Path) -> list[dict]:
    """Per-bin WISE members: flux densities, redshifts, weights and SourceIds."""
    data = np.load(Path(path), allow_pickle=True)
    n_bins = sum(1 for key in data.files if key.startswith("flux_mjy_bin"))
    out = []
    for i in range(1, n_bins + 1):
        flux = np.asarray(data[f"flux_mjy_bin{i}"], dtype=float)
        z = np.asarray(data[f"z_bin{i}"], dtype=float)
        weight = np.asarray(data[f"weight_bin{i}"], dtype=float)
        source_id = np.asarray(data[f"source_id_bin{i}"], dtype=object)
        if flux.shape != (source_id.size, len(WISE_BANDS)):
            raise ValueError(f"{path}: bin {i} flux shape {flux.shape} != members")
        out.append({"flux": flux, "z": z, "weight": weight, "source_id": source_id})
    return out


def read_wise_table(path: str | Path) -> list[dict]:
    """Final per-bin WISE flux densities and stack calibration factors."""
    with Path(path).open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    out = []
    for row in rows:
        out.append(
            {
                "bin": int(row["bin"]),
                "flux4": np.array([float(row[b]) for b in WISE_BANDS]),
                "err4": np.array([float(row[f"err_{b}"]) for b in WISE_BANDS]),
                "w4_estimator": row["w4_estimator"],
                "w3_cal": float(row["w3_cal"]),
                "w4_cal": float(row["w4_cal"]),
            }
        )
    return out


def read_stack_table(path: str | Path) -> dict[tuple[int, str], dict]:
    """unWISE W3/W4 stack fluxes and their 16th-84th percentile errors."""
    with Path(path).open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    out = {}
    for row in rows:
        lo = float(row["err16_mJy"])
        hi = float(row["err84_mJy"])
        out[(int(row["bin"]), row["band"].lower())] = {
            "flux_mJy": float(row["flux_mJy"]),
            "err_mJy": 0.5 * abs(hi - lo) if np.isfinite(lo + hi) else np.nan,
            "n_src": int(row["n_src"]),
        }
    return out


def read_stamp_audit(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """SourceIds and their used/skipped status in one unWISE stack."""
    frame = pd.read_parquet(path, columns=["source_id", "status"])
    return frame["source_id"].to_numpy(dtype=object), frame["status"].to_numpy(
        dtype=object
    )


def _used_mask(rows: dict, audit: tuple[np.ndarray, np.ndarray] | None) -> np.ndarray:
    base = np.isfinite(rows["z"]) & (np.asarray(rows["weight"]) > 0)
    if audit is None:
        return base
    source_id, status = audit
    if [str(s) for s in rows["source_id"]] != [str(s) for s in source_id]:
        raise ValueError("unWISE stack audit lists other SourceIds than the members")
    return base & (np.asarray(status, dtype=object) == "used")


def catalog_point(
    per_source, weight, z, *, n_bootstrap: int, seed: int, cosmo
) -> tuple[float, float]:
    """Estimator-B value of one catalogue band and its bootstrap half-width.

    The weights are the inverse bolometric weights of the members; the
    estimator works on the bolometric flux density they imply at the member
    redshifts. The draw set is member-level over *all* rows of the bin, with
    the bin seed, so W1/W2 and the image stack share one resampling.
    """
    values = np.asarray(per_source, dtype=float)
    w_bol = bolometric_flux_from_inverse_lbol(
        np.asarray(weight, dtype=float), np.asarray(z, dtype=float), cosmo=cosmo
    )
    draws = shared_bootstrap_draws(values.size, int(n_bootstrap), seed=int(seed))
    return (
        float(estimate_B(values, w_bol)),
        err16_84(bootstrap_estimates(values, w_bol, draws, "B")),
    )


def assemble_wise_bands(
    persource: list[dict],
    stack: dict[tuple[int, str], dict],
    factors: dict[str, float],
    *,
    estimator: str,
    n_bootstrap: int,
    cosmo,
    audits: list[dict[str, tuple[np.ndarray, np.ndarray]]] | None = None,
) -> list[WiseBand]:
    """Build the WISE bands from the per-source table, the stacks and the factors.

    ``factors`` holds the per-band W3 and W4 throughput corrections that put
    the image-stack fluxes on the catalog scale. W1/W2 come from the per-source
    catalog fluxes with the stack estimator; W3/W4 from the stack table.
    """
    if estimator != "B":
        raise ValueError(
            f"WISE assembly implemented for estimator B, got {estimator!r}"
        )
    out = []
    for i, rows in enumerate(persource):
        if (i, "w3") not in stack or (i, "w4") not in stack:
            raise KeyError(f"bin {i} has no W3/W4 stack row")
        flux4 = np.full(len(WISE_BANDS), np.nan)
        err4 = np.full(len(WISE_BANDS), np.nan)
        z_lists: list[np.ndarray] = []
        w_lists: list[np.ndarray] = []
        for k in range(CATALOG_BANDS):
            flux4[k], err4[k] = catalog_point(
                rows["flux"][:, k],
                rows["weight"],
                rows["z"],
                n_bootstrap=n_bootstrap,
                seed=bin_draw_seed(i),
                cosmo=cosmo,
            )
            ok = (
                np.isfinite(rows["flux"][:, k])
                & np.isfinite(rows["z"])
                & (rows["weight"] > 0)
            )
            z_lists.append(np.asarray(rows["z"])[ok])
            w_lists.append(np.asarray(rows["weight"])[ok])
        for k, band in ((2, "w3"), (3, "w4")):
            factor = float(factors[band])
            flux4[k] = stack[(i, band)]["flux_mJy"] * factor
            err = stack[(i, band)]["err_mJy"] * factor
            err4[k] = err if err > 0 else 0.1 * abs(flux4[k])
            ok = _used_mask(rows, None if audits is None else audits[i][band])
            z_lists.append(np.asarray(rows["z"])[ok])
            w_lists.append(np.asarray(rows["weight"])[ok])
        out.append(
            WiseBand(
                flux4=flux4,
                err4=err4,
                z_lists=tuple(z_lists),
                w_lists=tuple(w_lists),
                w4_estimator="unwise_stack_B",
                w3_cal=float(factors["w3"]),
                w4_cal=float(factors["w4"]),
                members_verified=audits is not None,
            )
        )
    return out


def wise_bands_from_products(
    table: list[dict],
    persource: list[dict],
    audits: list[dict[str, tuple[np.ndarray, np.ndarray]]] | None = None,
) -> list[WiseBand]:
    """WISE bands from the saved flux table plus the per-source members.

    The flux densities and calibration factors are read from the production
    table; the member lists, which only the SED model needs, come from the
    per-source product.
    """
    out = []
    for row, rows in zip(table, persource, strict=True):
        z_lists: list[np.ndarray] = []
        w_lists: list[np.ndarray] = []
        for k in range(CATALOG_BANDS):
            ok = (
                np.isfinite(rows["flux"][:, k])
                & np.isfinite(rows["z"])
                & (rows["weight"] > 0)
            )
            z_lists.append(np.asarray(rows["z"])[ok])
            w_lists.append(np.asarray(rows["weight"])[ok])
        for band in ("w3", "w4"):
            ok = _used_mask(rows, None if audits is None else audits[row["bin"]][band])
            z_lists.append(np.asarray(rows["z"])[ok])
            w_lists.append(np.asarray(rows["weight"])[ok])
        out.append(
            WiseBand(
                flux4=row["flux4"],
                err4=row["err4"],
                z_lists=tuple(z_lists),
                w_lists=tuple(w_lists),
                w4_estimator=row["w4_estimator"],
                w3_cal=row["w3_cal"],
                w4_cal=row["w4_cal"],
                members_verified=audits is not None,
            )
        )
    return out

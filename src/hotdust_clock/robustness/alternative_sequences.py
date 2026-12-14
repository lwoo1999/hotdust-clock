"""Three alternative hot-dust sequences with a factor-of-three property change."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from hotdust_clock.attenuation import Sequence


@dataclass(frozen=True)
class AlternativeSequence:
    """One property-varied sequence: its SFRs in both tracers and its means."""

    name: str
    oii: Sequence
    fir: Sequence
    n: np.ndarray
    mean_log_lbol: np.ndarray
    mean_log_mbh: np.ndarray


def _read(path: Path) -> list[dict]:
    with Path(path).open(newline="") as fh:
        return list(csv.DictReader(fh))


def read_alternatives(
    fir_nodes_csv: str | Path,
    oii_bins_csv: str | Path,
    *,
    scenarios: tuple[str, ...],
    fir_sequence_suffix: str = "_graymatched",
    oii_scenario_column: str = "scenario",
) -> dict[str, AlternativeSequence]:
    """Read the three alternative sequences from their per-bin tables.

    The FIR table holds one row per bin and sequence; the [O II] table holds
    one row per bin and scenario. Both are sorted by bin index.
    """
    fir_rows = _read(Path(fir_nodes_csv))
    oii_rows = _read(Path(oii_bins_csv))
    out: dict[str, AlternativeSequence] = {}
    for name in scenarios:
        fir = sorted(
            (r for r in fir_rows if r["sequence"] == f"{name}{fir_sequence_suffix}"),
            key=lambda r: int(r["fir_bin"]),
        )
        oii = sorted(
            (r for r in oii_rows if r[oii_scenario_column] == name),
            key=lambda r: int(r["bin"]),
        )
        if not fir or not oii:
            raise ValueError(f"scenario {name!r} missing from one of the tables")
        if len(fir) != len({int(r["fir_bin"]) for r in fir}):
            raise ValueError(f"scenario {name!r} repeats a FIR bin")
        out[name] = AlternativeSequence(
            name=name,
            fir=Sequence(
                log_cf=np.array([float(r["log_cf"]) for r in fir]),
                sfr=np.array([float(r["sfr_fir"]) for r in fir]),
                lo=np.array([float(r["sfr_fir_lo"]) for r in fir]),
                hi=np.array([float(r["sfr_fir_hi"]) for r in fir]),
            ),
            oii=Sequence(
                log_cf=np.array([float(r["cf_med"]) for r in oii]),
                sfr=np.array([float(r["sfr_oii"]) for r in oii]),
                lo=np.array([float(r["sfr_oii_lo"]) for r in oii]),
                hi=np.array([float(r["sfr_oii_hi"]) for r in oii]),
            ),
            n=np.array([int(float(r["n"])) for r in fir]),
            mean_log_lbol=np.array([float(r["L_mean"]) for r in fir]),
            mean_log_mbh=np.array([float(r["M_mean"]) for r in fir]),
        )
    return out


def alternatives_from_table(
    frame, *, scenarios: tuple[str, ...]
) -> dict[str, AlternativeSequence]:
    """Read the three sequences from the exported per-bin table.

    One row per scenario, tracer and bin: the two tracers have different bin
    counts and are stored side by side rather than padded.
    """
    out: dict[str, AlternativeSequence] = {}
    for name in scenarios:
        rows = frame[frame["scenario"] == name]
        fir = rows[rows["tracer"] == "fir"].sort_values("bin")
        oii = rows[rows["tracer"] == "oii"].sort_values("bin")
        if fir.empty or oii.empty:
            raise ValueError(f"scenario {name!r} missing a tracer")
        if fir["bin"].duplicated().any() or oii["bin"].duplicated().any():
            raise ValueError(f"scenario {name!r} repeats a bin")
        out[name] = AlternativeSequence(
            name=name,
            fir=Sequence(
                log_cf=fir["log_cf"].to_numpy(float),
                sfr=fir["sfr"].to_numpy(float),
                lo=fir["lo"].to_numpy(float),
                hi=fir["hi"].to_numpy(float),
            ),
            oii=Sequence(
                log_cf=oii["log_cf"].to_numpy(float),
                sfr=oii["sfr"].to_numpy(float),
                lo=oii["lo"].to_numpy(float),
                hi=oii["hi"].to_numpy(float),
            ),
            n=fir["n"].to_numpy(int),
            mean_log_lbol=fir["mean_log_lbol"].to_numpy(float),
            mean_log_mbh=fir["mean_log_mbh"].to_numpy(float),
        )
    return out


def endpoint_changes(alt: AlternativeSequence) -> dict[str, float]:
    """Log changes of the mean properties from the highest to the lowest CF bin.

    Positive means the property is larger in the lowest covering-factor bin,
    which is the direction reported as a multiplicative increase.
    """
    order = np.argsort(alt.fir.log_cf)[::-1]
    high, low = int(order[0]), int(order[-1])
    return {
        "log_lbol_change": float(alt.mean_log_lbol[low] - alt.mean_log_lbol[high]),
        "log_mbh_change": float(alt.mean_log_mbh[low] - alt.mean_log_mbh[high]),
    }


def alternative_labels(
    alternatives: dict[str, AlternativeSequence], *, target_factor: float
) -> dict[str, str]:
    """Panel labels of the three sequences.

    The luminosity-only scenario is labelled with the factor it was constructed
    to span, because by construction it misses that target by a few per cent;
    the other two are labelled with the factors measured from the bin means.
    """
    if set(alternatives) != {"lbol", "mbh", "both"}:
        raise ValueError(f"unexpected scenarios {sorted(alternatives)}")
    mbh = endpoint_changes(alternatives["mbh"])
    both = endpoint_changes(alternatives["both"])
    return {
        "lbol": rf"$L_{{\rm bol}}\,/{target_factor:g}$ only",
        "mbh": rf"$M_{{\rm BH}}\,\times{10.0 ** mbh['log_mbh_change']:.1f}$ only",
        "both": (
            rf"$L_{{\rm bol}}\,\times{10.0 ** both['log_lbol_change']:.1f}$ + "
            rf"$M_{{\rm BH}}\,\times{10.0 ** both['log_mbh_change']:.1f}$"
        ),
    }


def factor_text(log_change: float, *, digits: int = 1) -> str:
    """A log change as a multiplicative gain or loss, e.g. ``x3.0`` or ``/2.9``."""
    factor = 10.0 ** abs(float(log_change))
    symbol = "x" if log_change >= 0 else "/"
    return f"{symbol}{factor:.{digits}f}"

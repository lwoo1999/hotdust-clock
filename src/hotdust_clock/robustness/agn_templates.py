"""FIR SFRs with alternative AGN dust SEDs (Appendix A.4, Figure 9).

The stacked photometry of the eight FIR bins is refitted with the cold-dust
modified blackbody plus either a fixed empirical AGN SED or, bin by bin, any
template of the CLUMPY, SKIRTOR and CAT3D-WIND libraries that fits
acceptably. Two tables of those fits are the inputs here:

* the fixed-template fits, one row per bin and template, with the nominal SFR
  and its Monte Carlo interval (``fits``);
* the library envelope, one row per bin, band set, template group and
  acceptance threshold, with the lowest and highest best-fit SFR among the
  acceptable templates (``envelope``).

``export`` keeps the rows shown in Figure 9; ``figure_data`` puts them on the
scale of Figure 2 (the same redshift correction as the fiducial sequence)
and derives A_V^eff; ``numbers`` gives the values quoted in Appendix A.4.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from qsokit.constants import AOII_TO_AV
from qsokit.physics.extinction import interp_linear_ends

from hotdust_clock.attenuation import Sequence, av_with_linear_ends
from hotdust_clock.config import Config
from hotdust_clock.derived import DerivedDir, Number

FITS_TABLE = "robustness/agn_templates.parquet"
ENVELOPE_TABLE = "robustness/agn_template_envelope.parquet"

FIDUCIAL = "fiducial"
# Template name in the fit table -> name in the derived product.
TEMPLATES = {
    "Roseboom 0": FIDUCIAL,
    "Mullaney high Lx": "mullaney2011_high",
    "Symeonidis 2016": "symeonidis2016",
}
FIT_COLUMNS = [
    "sfr",
    "sfr_err_lo",
    "sfr_err_hi",
    "chi2",
    "dof",
    "Td",
    "logMd",
    "log10_A_agn",
]


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def select_fits(fits: pd.DataFrame) -> pd.DataFrame:
    """The fixed-template rows of Figure 9, renamed, one row per bin and template."""
    rows = fits[fits["variant"].isin(TEMPLATES)].copy()
    rows["template"] = rows["variant"].map(TEMPLATES)
    out = rows[["bin", "template", *FIT_COLUMNS]].rename(
        columns={"Td": "td", "logMd": "log_md", "log10_A_agn": "log10_a_agn"}
    )
    out = out.sort_values(["template", "bin"], ignore_index=True)
    counts = out.groupby("template")["bin"].apply(lambda b: sorted(b.tolist()))
    n_bins = int(out["bin"].max()) + 1
    for name in TEMPLATES.values():
        if name not in counts or counts[name] != list(range(n_bins)):
            raise ValueError(f"template {name!r} does not cover bins 0..{n_bins - 1}")
    return out


def select_envelope(
    envelope: pd.DataFrame, *, bands: int, group: str, cut: int
) -> pd.DataFrame:
    """Lowest and highest best-fit SFR among the acceptable library templates."""
    rows = envelope[
        (envelope["bands"] == bands)
        & (envelope["group"] == group)
        & (envelope["cut"] == cut)
    ]
    out = pd.DataFrame(
        {
            "bin": rows["bin"].astype(int),
            "n_accepted": rows["accepted"].astype(int),
            "sfr_min": rows["nominal_min_sfr"].astype(float),
            "sfr_max": rows["nominal_max_sfr"].astype(float),
        }
    ).sort_values("bin", ignore_index=True)
    if out.empty or out["bin"].tolist() != list(range(len(out))):
        raise ValueError("the envelope does not cover consecutive bins from 0")
    if (out["n_accepted"] <= 0).any() or out[["sfr_min", "sfr_max"]].isna().any().any():
        raise ValueError("a bin has no acceptable library template")
    return out


def export(inputs: Config, out: DerivedDir, cfg: Config) -> dict:
    """Write the two tables of Figure 9 from the AGN-template fit results."""
    fits_path = Path(inputs.get("fits"))
    envelope_path = Path(inputs.get("envelope"))
    env = cfg.section("robustness.agn_templates.envelope")
    fits = select_fits(pd.read_csv(fits_path))
    envelope = select_envelope(
        pd.read_csv(envelope_path),
        bands=env.get("bands"),
        group=env.get("group"),
        cut=env.get("cut"),
    )
    if envelope["bin"].tolist() != sorted(fits["bin"].unique().tolist()):
        raise ValueError("fixed-template fits and envelope cover different bins")
    out.write_table(FITS_TABLE, fits)
    out.write_table(ENVELOPE_TABLE, envelope)
    return {
        "inputs": {
            "fits": {"path": fits_path.name, "sha256": _sha256(fits_path)},
            "envelope": {"path": envelope_path.name, "sha256": _sha256(envelope_path)},
        },
        "notes": "FIR refits with alternative AGN dust SEDs (Appendix A.4)",
    }


@dataclass(frozen=True)
class Fig9Data:
    """Figure 9 on the scale of Figure 2.

    ``sfr``, ``lo`` and ``hi`` map template name -> per-bin arrays (SFR and
    the distances to the Monte Carlo interval); ``av`` maps template name ->
    A_V^eff. ``av_lo``/``av_hi`` are the errors of the fiducial A_V^eff.
    """

    log_cf: np.ndarray
    sfr: dict[str, np.ndarray]
    lo: dict[str, np.ndarray]
    hi: dict[str, np.ndarray]
    av: dict[str, np.ndarray]
    av_lo: np.ndarray
    av_hi: np.ndarray
    envelope_lo: np.ndarray
    envelope_hi: np.ndarray


def figure_data(d: DerivedDir, oii: Sequence, fir: Sequence) -> Fig9Data:
    """Scale every refit to the redshift-corrected fiducial FIR sequence.

    ``fir`` is the fiducial (redshift-corrected) FIR sequence of Figure 2.
    The refits are on the scale of the stacked photometry; each bin is
    multiplied by the ratio of ``fir.sfr`` to the refit with the fiducial
    template, which is the redshift correction of Appendix A.5.
    """
    fits = d.table(FITS_TABLE)
    envelope = d.table(ENVELOPE_TABLE)
    n_bins = len(fir.sfr)

    def column(template: str, name: str) -> np.ndarray:
        rows = fits[fits["template"] == template].sort_values("bin")
        if rows["bin"].tolist() != list(range(n_bins)):
            raise ValueError(f"{template}: bins differ from the FIR sequence")
        return rows[name].to_numpy(dtype=float)

    scale = np.asarray(fir.sfr, dtype=float) / column(FIDUCIAL, "sfr")
    cf, _, av_lo, av_hi = av_with_linear_ends(oii, fir)
    order = np.argsort(np.asarray(oii.log_cf, dtype=float))
    log_oii = interp_linear_ends(
        np.asarray(fir.log_cf, dtype=float),
        np.asarray(oii.log_cf, dtype=float)[order],
        np.log10(np.asarray(oii.sfr, dtype=float)[order]),
    )
    sfr, lo, hi, av = {}, {}, {}, {}
    for name in TEMPLATES.values():
        sfr[name] = column(name, "sfr") * scale
        lo[name] = column(name, "sfr_err_lo") * scale
        hi[name] = column(name, "sfr_err_hi") * scale
        av[name] = 2.5 * (np.log10(sfr[name]) - log_oii) * AOII_TO_AV
    env = envelope.sort_values("bin")
    return Fig9Data(
        log_cf=np.asarray(cf, dtype=float),
        sfr=sfr,
        lo=lo,
        hi=hi,
        av=av,
        av_lo=np.asarray(av_lo, dtype=float),
        av_hi=np.asarray(av_hi, dtype=float),
        envelope_lo=env["sfr_min"].to_numpy(dtype=float) * scale,
        envelope_hi=env["sfr_max"].to_numpy(dtype=float) * scale,
    )


def numbers(data: Fig9Data) -> list[Number]:
    """End-to-end SFR ratios and the A_V^eff change in the lowest-CF bin."""
    where = "robustness.agn_templates.figure_data"
    order = np.argsort(data.log_cf)
    low, high = order[0], order[-1]
    out = []
    printed_ratio = {
        FIDUCIAL: "5.9",
        "mullaney2011_high": "7.0",
        "symeonidis2016": "11.6",
    }
    for name, printed in printed_ratio.items():
        s = data.sfr[name]
        out.append(
            Number(f"agn_templates.sfr_ratio_{name}", s[high] / s[low], printed, where)
        )
    printed_dav = {"mullaney2011_high": "0.25", "symeonidis2016": "0.71"}
    for name, printed in printed_dav.items():
        drop = data.av[FIDUCIAL][low] - data.av[name][low]
        out.append(
            Number(f"agn_templates.av_drop_lowest_cf_{name}", drop, printed, where)
        )
    return out

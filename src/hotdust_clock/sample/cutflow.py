"""Stage counts for the catalog and SED masks.

Counts are split by survey. Dropped covering-factor rows are the final
sample with the floor turned off, minus the final sample with it on.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from hotdust_clock.sample.gates import lum_z_base_mask, sed_quality_mask, select_mask
from hotdust_clock.sample.table import (
    SOURCE_ID,
    SURVEY,
    SURVEY_DESI,
    SURVEY_SDSS,
    W1_SNR,
    W2_SNR,
)


def count_by_survey(survey, mask) -> dict[str, int]:
    """``n``, ``sdss`` and ``desi`` counts of a boolean mask."""
    labels = np.asarray(survey)
    keep = np.asarray(mask, dtype=bool)
    if labels.shape != keep.shape:
        raise ValueError(
            f"survey shape {labels.shape} does not match mask shape {keep.shape}"
        )
    return {
        "n": int(keep.sum()),
        "sdss": int(((labels == SURVEY_SDSS) & keep).sum()),
        "desi": int(((labels == SURVEY_DESI) & keep).sum()),
    }


def w12_snr_rates(survey, w1_snr, w2_snr, mask, *, snr_min: float) -> dict:
    """W1, W2 and dual detection rates inside ``mask``, per survey and combined.

    A non-finite SNR is not a detection. The combined fraction is the sum of
    the two surveys over the sum of their denominators.
    """
    labels = np.asarray(survey)
    w1 = np.asarray(w1_snr, dtype=float)
    w2 = np.asarray(w2_snr, dtype=float)
    keep = np.asarray(mask, dtype=bool)
    out: dict = {}
    n_total = 0
    n_both_total = 0
    for name in (SURVEY_SDSS, SURVEY_DESI):
        selected = keep & (labels == name)
        n = int(selected.sum())
        n_w1 = int((selected & (w1 >= snr_min)).sum())
        n_w2 = int((selected & (w2 >= snr_min)).sum())
        n_both = int((selected & (w1 >= snr_min) & (w2 >= snr_min)).sum())
        n_total += n
        n_both_total += n_both
        out[name] = {
            "n": n,
            "n_w1_ge": n_w1,
            "n_w2_ge": n_w2,
            "n_both_ge": n_both,
            "frac_w1_ge": (n_w1 / n) if n else None,
            "frac_w2_ge": (n_w2 / n) if n else None,
            "frac_both_ge": (n_both / n) if n else None,
        }
    out["combined"] = {
        "n": n_total,
        "n_both_ge": n_both_total,
        "frac_both_ge": (n_both_total / n_total) if n_total else None,
    }
    return out


def _dropped_ids(source_id, ungated, gated) -> list[str]:
    drop = np.asarray(ungated, dtype=bool) & ~np.asarray(gated, dtype=bool)
    ids = np.asarray(source_id, dtype=object)
    return [str(sid) for sid in ids[drop]]


def cutflow(
    frame: pd.DataFrame,
    *,
    z_oii: tuple[float, float],
    z_fir: tuple[float, float],
    lbol_min: float,
    log_mbh_min: float,
    desi_snr_conti_min: float,
    w12_snr_min: float | None,
    apply_desi_duplicate_cut: bool,
    av_max: float,
    log_cf_min: float,
    chi2_thresholds: Mapping[str, float],
) -> dict:
    """Preselection, SED-quality, ungated-final and final counts.

    The ungated final sample is the final sample with the covering-factor
    floor turned off. [O II] final counts include spectral coverage.
    """
    common = dict(
        lbol_min=lbol_min,
        log_mbh_min=log_mbh_min,
        desi_snr_conti_min=desi_snr_conti_min,
        w12_snr_min=w12_snr_min,
        apply_desi_duplicate_cut=apply_desi_duplicate_cut,
        av_max=av_max,
        log_cf_min=log_cf_min,
        chi2_thresholds=chi2_thresholds,
    )
    oii_pre = select_mask(
        frame,
        view="oii",
        z_lo=z_oii[0],
        z_hi=z_oii[1],
        apply_sed=False,
        final=False,
        apply_cf_floor=False,
        **common,
    )
    fir_pre = select_mask(
        frame,
        view="fir",
        z_lo=z_fir[0],
        z_hi=z_fir[1],
        apply_sed=False,
        final=False,
        apply_cf_floor=False,
        **common,
    )
    sed = sed_quality_mask(frame, av_max=av_max, chi2_thresholds=chi2_thresholds)
    oii_ungated = select_mask(
        frame,
        view="oii",
        z_lo=z_oii[0],
        z_hi=z_oii[1],
        apply_sed=True,
        final=True,
        apply_cf_floor=False,
        **common,
    )
    fir_ungated = select_mask(
        frame,
        view="fir",
        z_lo=z_fir[0],
        z_hi=z_fir[1],
        apply_sed=True,
        final=True,
        apply_cf_floor=False,
        **common,
    )
    oii_final = select_mask(
        frame,
        view="oii",
        z_lo=z_oii[0],
        z_hi=z_oii[1],
        apply_sed=True,
        final=True,
        apply_cf_floor=True,
        **common,
    )
    fir_final = select_mask(
        frame,
        view="fir",
        z_lo=z_fir[0],
        z_hi=z_fir[1],
        apply_sed=True,
        final=True,
        apply_cf_floor=True,
        **common,
    )
    survey = frame[SURVEY].to_numpy()
    ids = frame[SOURCE_ID].to_numpy()
    dropped_oii = _dropped_ids(ids, oii_ungated, oii_final)
    dropped_fir = _dropped_ids(ids, fir_ungated, fir_final)
    stages = {
        "oii_lum_z_base": lum_z_base_mask(
            frame,
            view="oii",
            z_lo=z_oii[0],
            z_hi=z_oii[1],
            lbol_min=lbol_min,
            log_mbh_min=log_mbh_min,
        ),
        "fir_lum_z_base": lum_z_base_mask(
            frame,
            view="fir",
            z_lo=z_fir[0],
            z_hi=z_fir[1],
            lbol_min=lbol_min,
            log_mbh_min=log_mbh_min,
        ),
        "oii_preselection": oii_pre,
        "fir_preselection": fir_pre,
        "oii_final": oii_final,
        "fir_final": fir_final,
    }
    w12 = None
    if w12_snr_min is not None:
        w12 = {
            name: w12_snr_rates(
                survey,
                frame[W1_SNR].to_numpy(),
                frame[W2_SNR].to_numpy(),
                mask,
                snr_min=w12_snr_min,
            )
            for name, mask in stages.items()
        }
    return {
        "n_parent": int(len(frame)),
        "oii_preselection": count_by_survey(survey, oii_pre),
        "fir_preselection": count_by_survey(survey, fir_pre),
        "sed_quality": count_by_survey(survey, sed),
        "oii_final_ungated": count_by_survey(survey, oii_ungated),
        "fir_final_ungated": count_by_survey(survey, fir_ungated),
        "matched_oii_fir_final_ungated": count_by_survey(
            survey, oii_ungated & fir_ungated
        ),
        "oii_final": count_by_survey(survey, oii_final),
        "fir_final": count_by_survey(survey, fir_final),
        "matched_oii_fir_final": count_by_survey(survey, oii_final & fir_final),
        "dropped_cf_floor": {
            "oii": {
                **count_by_survey(survey, oii_ungated & ~oii_final),
                "source_ids": dropped_oii,
            },
            "fir": {
                **count_by_survey(survey, fir_ungated & ~fir_final),
                "source_ids": dropped_fir,
            },
        },
        "w12_snr": w12,
        "masks": {
            "oii_preselection": oii_pre,
            "fir_preselection": fir_pre,
            "sed_quality": sed,
            "oii_final_ungated": oii_ungated,
            "fir_final_ungated": fir_ungated,
            "oii_final": oii_final,
            "fir_final": fir_final,
        },
    }

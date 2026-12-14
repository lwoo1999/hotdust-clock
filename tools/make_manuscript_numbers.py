"""Write docs/manuscript_numbers.md from build/numbers.json and the config.

    python -m hotdust_clock.reproduce --paths config/paths.yaml \
        --config config/paper.yaml --no-tex --only numbers
    python tools/make_manuscript_numbers.py build/numbers.json \
        docs/manuscript_numbers.md
"""

import json
import sys
from pathlib import Path

from hotdust_clock.config import load_paper_config

# (section, key, description). Keys absent here are listed under "Other".
ROWS = [
    ("Sample", "sample.n_oii_preselection", "[O II] pre-selection (SDSS + DESI)"),
    ("Sample", "sample.n_oii_final", "[O II] final sample (SDSS + DESI)"),
    ("Sample", "sample.n_fir_preselection", "FIR pre-selection (SDSS + DESI)"),
    ("Sample", "sample.n_fir_final", "FIR final sample (SDSS + DESI)"),
    ("Sample", "sample.n_repeat", "SDSS-DESI repeat observations, both passing"),
    ("Sample", "sample.w12_frac_oii", "W1/W2 S/N >= 3 retained, [O II] parent"),
    ("Sample", "sample.w12_frac_fir", "W1/W2 S/N >= 3 retained, FIR parent"),
    ("Sample", "sample.w3_frac_oii", "W3 upper limits, [O II] pre-selection"),
    ("Sample", "sample.w4_frac_oii", "W4 upper limits, [O II] pre-selection"),
    ("Sample", "sample.w3_frac_fir", "W3 upper limits, FIR pre-selection"),
    ("Sample", "sample.w4_frac_fir", "W4 upper limits, FIR pre-selection"),
    ("Sample", "sample.dust_temp_min", "hot-blackbody temperature, minimum (K)"),
    ("Sample", "sample.dust_temp_max", "hot-blackbody temperature, maximum (K)"),
    ("Sample", "sample.av_frac_oii", "removed by the A_V gate, [O II]"),
    ("Sample", "sample.av_frac_fir", "removed by the A_V gate, FIR"),
    ("Sample", "sample.n_cf_floor_oii", "removed by the CF floor, [O II]"),
    ("Sample", "sample.n_cf_floor_fir", "removed by the CF floor, FIR"),
    ("Sample", "sample.ukidss_n_candidates", "UKIDSS paired comparison, candidates"),
    ("Sample", "sample.ukidss_n_both_pass", "UKIDSS paired comparison, both passing"),
    ("Sample", "sample.ukidss_delta_median", "UKIDSS minus baseline log CF, median"),
    ("Sample", "sample.ukidss_delta_p16", "same, 16th percentile"),
    ("Sample", "sample.ukidss_delta_p84", "same, 84th percentile"),
    ("Sample", "sample.median_eddington_ratio_oii", "median Eddington ratio, [O II]"),
    ("Covering factor", "robustness.cat3d_n", "CAT3D-WIND refits"),
    ("Covering factor", "robustness.cat3d_median_offset", "CAT3D minus adopted"),
    ("Covering factor", "robustness.cat3d_p16", "same, 16th percentile"),
    ("Covering factor", "robustness.cat3d_p84", "same, 84th percentile"),
    ("Covering factor", "robustness.cat3d_frac_within", "within 0.1 dex"),
    ("Covering factor", "robustness.cat3d_spearman_rho", "Spearman rank correlation"),
    ("Covering factor", "robustness.inclination_half_width_30deg", "orientation"),
    ("Covering factor", "robustness.inclination_half_width_45deg", "orientation"),
    ("Covering factor", "robustness.inclination_half_width_60deg", "orientation"),
    ("Attenuation", "oii.av_cf_slope", "A_V^eff-CF slope"),
    ("Attenuation", "oii.av_cf_slope_se", "slope uncertainty"),
    ("Attenuation", "oii.av_cf_intercept", "A_V^eff-CF intercept"),
    ("Attenuation", "oii.av_cf_intercept_se", "intercept uncertainty"),
    ("Attenuation", "oii.reference_av_change", "reference relation change"),
    ("Attenuation", "oii.av_deficit_lowest_cf", "deficit at the lowest CF"),
    ("Attenuation", "oii.median_log_mbh", "median log M_BH, [O II]"),
    ("Attenuation", "oii.reference_log_mstar", "reference log M_*"),
    ("Attenuation", "oii.mass_evolution_delta_av", "effect of mass evolution"),
    ("Attenuation", "oii.aperture_redshift", "aperture test, matched redshift"),
    ("Attenuation", "oii.aperture_missing_fraction", "missing [O II] light"),
    ("Attenuation", "oii.aperture_missing_dex", "same, in dex"),
    ("Attenuation", "oii.host_mass_scatter_dex", "host-mass scatter"),
    ("Attenuation", "oii.host_top_retention_oii", "top bin retained, [O II]"),
    ("Attenuation", "oii.host_top_retention_fir", "top bin retained, FIR"),
    ("Attenuation", "oii.host_delta_av_min", "host-starlight Delta A_V, minimum"),
    ("Attenuation", "oii.host_delta_av_max", "host-starlight Delta A_V, maximum"),
    ("Attenuation", "oii.reference_sed_chi2", "Figure 4, chi^2_G"),
    ("Attenuation", "oii.reference_sed_n_detected", "Figure 4, detected bands"),
    ("FIR", "fir.sfr_lowest_cf", "FIR SFR, lowest-CF bin"),
    ("FIR", "fir.sfr_highest_cf", "FIR SFR, highest-CF bin"),
    ("FIR", "fir.sfr_decline", "FIR SFR decline"),
    ("FIR", "fir.lir_suppression", "minimum suppression"),
    ("FIR", "fir.dust_mass_max_msun", "dust mass"),
    ("FIR", "fir.zshift_delta", "whole-sample redshift shift (dex)"),
    ("FIR", "fir.n_zmatch", "redshift-matched FIR sample"),
    ("FIR", "fir.z_split", "redshift split"),
    ("FIR", "fir.band_omission_w12", "band omission, no W1/W2"),
    ("FIR", "fir.band_omission_w123", "band omission, no W1-W3"),
    ("Robustness", "fir.eb_sfr_lowest_cf", "energy-balance SFR, lowest CF"),
    ("Robustness", "fir.eb_av_lowest_cf", "energy-balance A_V, lowest CF"),
    ("Robustness", "fir.av_lowest_cf", "A_V^eff, lowest CF"),
    ("Robustness", "fir.null_offset_min", "null Monte Carlo offset, minimum"),
    ("Robustness", "fir.null_offset_max", "null Monte Carlo offset, maximum"),
    ("Robustness", "fir.null_frequency_morphology", "null realisations with the trend"),
    ("Robustness", "fir.alternative_factor", "alternative-sequence factor"),
    ("Robustness", "fir.alternative_dex", "same, in dex"),
    (
        "[O II]/[Ne V] attenuation (Section 3)",
        "nlr_attenuation.delta_k_min",
        "k(3426) - k(3727), smallest of three curves",
    ),
    (
        "[O II]/[Ne V] attenuation (Section 3)",
        "nlr_attenuation.delta_k_max",
        "k(3426) - k(3727), largest of three curves",
    ),
    (
        "[O II]/[Ne V] attenuation (Section 3)",
        "nlr_attenuation.max_oii_sfr_change",
        "largest change of a bin's [O II] SFR at A_V = 2",
    ),
    (
        "[O II]/[Ne V] attenuation (Section 3)",
        "nlr_attenuation.av_for_high_ratio_min",
        "A_V raising the ratio to 1.5, smallest",
    ),
    (
        "[O II]/[Ne V] attenuation (Section 3)",
        "nlr_attenuation.av_for_high_ratio_max",
        "A_V raising the ratio to 1.5, largest",
    ),
    (
        "AGN dust SED (Appendix A.4)",
        "agn_templates.sfr_ratio_fiducial",
        "SFR ratio, highest/lowest CF, fiducial template",
    ),
    (
        "AGN dust SED (Appendix A.4)",
        "agn_templates.sfr_ratio_mullaney2011_high",
        "same, Mullaney et al. (2011)",
    ),
    (
        "AGN dust SED (Appendix A.4)",
        "agn_templates.sfr_ratio_symeonidis2016",
        "same, Symeonidis et al. (2016)",
    ),
    (
        "AGN dust SED (Appendix A.4)",
        "agn_templates.av_drop_lowest_cf_mullaney2011_high",
        "A_V^eff decrease, lowest CF, Mullaney et al. (2011)",
    ),
    (
        "AGN dust SED (Appendix A.4)",
        "agn_templates.av_drop_lowest_cf_symeonidis2016",
        "same, Symeonidis et al. (2016)",
    ),
]

PARAMETERS = [
    ("log L_bol lower limit", "sample.log_lbol_min"),
    ("[O II] redshift range", "sample.z_oii"),
    ("FIR redshift range", "sample.z_fir"),
    ("W1/W2 S/N threshold", "sample.w12_snr_min"),
    ("A_V gate", "sample.av_max"),
    ("log CF floor", "sample.log_cf_min"),
    ("chi-squared gate k, MAD scale", ("sample.chi2_gate_k", "sample.chi2_mad_scale")),
    ("bins ([O II], FIR)", ("bins.oii", "bins.fir")),
    ("narrow-line ratio r (fiducial, range)", "oii.narrow_line_ratio"),
    ("[O II] bootstraps", "oii.mcmc.n_bootstrap"),
    ("FIR stacking estimator", "fir.estimator"),
    ("FIR bootstraps", "fir.n_bootstrap"),
    ("MBB beta, Monte Carlo draws", ("fir.mbb.beta", "fir.mbb.n_mc")),
    ("energy-balance c (fiducial, range)", "attenuation.energy_balance"),
    ("null Monte Carlo draws", "robustness.null_mc.n_draws"),
    ("alternative-sequence factor", "robustness.alternative_sequences.factor"),
]


def _fmt(v):
    if isinstance(v, float):
        return f"{v:.6g}"
    return str(v)


def _param(cfg, key):
    if isinstance(key, tuple):
        return ", ".join(_param(cfg, k) for k in key)
    v = cfg.get(key)
    if hasattr(v, "items"):
        return ", ".join(f"{k} = {_fmt(x)}" for k, x in v.items())
    if isinstance(v, tuple):
        return "(" + ", ".join(_fmt(x) for x in v) + ")"
    return _fmt(v)


def main(numbers_json: Path, out: Path) -> None:
    numbers = {n["key"]: n for n in json.loads(numbers_json.read_text())}
    cfg = load_paper_config()
    lines = [
        "# Quantitative results of the paper",
        "",
        "Every number below is recomputed from the derived products by",
        "`python -m hotdust_clock.reproduce ... --only numbers`, which writes",
        "`build/numbers.json`; this file is generated from it by",
        "`tools/make_manuscript_numbers.py`. `tests/test_p2_numbers.py` checks",
        "that each value rounds to the printed one, and the `tests/test_p2_*`",
        "files freeze the values themselves.",
    ]
    listed = set()
    section = None
    for sec, key, text in ROWS:
        if sec != section:
            section = sec
            lines += [
                "",
                f"## {sec}",
                "",
                "| Quantity | Printed | Computed | Key | Function |",
                "|---|---|---|---|---|",
            ]
        n = numbers[key]
        printed = n["printed"] or ""
        lines.append(
            f"| {text} | {printed} | {_fmt(n['value'])} | `{key}` | `{n['where']}` |"
        )
        listed.add(key)
    rest = [k for k in numbers if k not in listed]
    lines += [
        "",
        "## Supporting counts and intermediate values",
        "",
        "| Key | Value | Function |",
        "|---|---|---|",
    ]
    lines += [
        f"| `{k}` | {_fmt(numbers[k]['value'])} | `{numbers[k]['where']}` |"
        for k in rest
    ]
    lines += [
        "",
        "## Parameters",
        "",
        "Analysis choices are not computed; they are read from `config/paper.yaml`.",
        "",
        "| Parameter | Value | Key |",
        "|---|---|---|",
    ]
    for text, key in PARAMETERS:
        keys = ", ".join(f"`{k}`" for k in (key if isinstance(key, tuple) else (key,)))
        lines.append(f"| {text} | {_param(cfg, key)} | {keys} |")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))

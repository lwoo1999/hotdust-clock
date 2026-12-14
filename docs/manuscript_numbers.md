# Quantitative results of the paper

Every number below is recomputed from the derived products by
`python -m hotdust_clock.reproduce ... --only numbers`, which writes
`build/numbers.json`; this file is generated from it by
`tools/make_manuscript_numbers.py`. `tests/test_p2_numbers.py` checks
that each value rounds to the printed one, and the `tests/test_p2_*`
files freeze the values themselves.

## Sample

| Quantity | Printed | Computed | Key | Function |
|---|---|---|---|---|
| [O II] pre-selection (SDSS + DESI) | 27,609 (21,228 + 6,381) | 27609 | `sample.n_oii_preselection` | `hotdust_clock.sample.derived.numbers` |
| [O II] final sample (SDSS + DESI) | 25,886 (19,902 + 5,984) | 25886 | `sample.n_oii_final` | `hotdust_clock.sample.derived.numbers` |
| FIR pre-selection (SDSS + DESI) | 4,405 (2,328 + 2,077) | 4405 | `sample.n_fir_preselection` | `hotdust_clock.sample.derived.numbers` |
| FIR final sample (SDSS + DESI) | 3,983 (2,099 + 1,884) | 3983 | `sample.n_fir_final` | `hotdust_clock.sample.derived.numbers` |
| SDSS-DESI repeat observations, both passing | 1,207 | 1207 | `sample.n_repeat` | `hotdust_clock.sample.derived.numbers` |
| W1/W2 S/N >= 3 retained, [O II] parent | 99.6% | 0.995721 | `sample.w12_frac_oii` | `hotdust_clock.sample.derived.numbers` |
| W1/W2 S/N >= 3 retained, FIR parent | 99.6% | 0.995924 | `sample.w12_frac_fir` | `hotdust_clock.sample.derived.numbers` |
| W3 upper limits, [O II] pre-selection |  | 0.0407114 | `sample.w3_frac_oii` | `hotdust_clock.sample.derived.numbers` |
| W4 upper limits, [O II] pre-selection |  | 0.643957 | `sample.w4_frac_oii` | `hotdust_clock.sample.derived.numbers` |
| W3 upper limits, FIR pre-selection |  | 0.224745 | `sample.w3_frac_fir` | `hotdust_clock.sample.derived.numbers` |
| W4 upper limits, FIR pre-selection |  | 0.83269 | `sample.w4_frac_fir` | `hotdust_clock.sample.derived.numbers` |
| hot-blackbody temperature, minimum (K) | 500 | 500 | `sample.dust_temp_min` | `hotdust_clock.sample.derived.numbers` |
| hot-blackbody temperature, maximum (K) | 2000 | 2000 | `sample.dust_temp_max` | `hotdust_clock.sample.derived.numbers` |
| removed by the A_V gate, [O II] | 3.2% | 0.032217 | `sample.av_frac_oii` | `hotdust_clock.sample.derived.numbers` |
| removed by the A_V gate, FIR | 3.8% | 0.0383643 | `sample.av_frac_fir` | `hotdust_clock.sample.derived.numbers` |
| removed by the CF floor, [O II] | 69 (40 + 29) | 69 | `sample.n_cf_floor_oii` | `hotdust_clock.sample.derived.numbers` |
| removed by the CF floor, FIR | 39 (4 + 35) | 39 | `sample.n_cf_floor_fir` | `hotdust_clock.sample.derived.numbers` |
| UKIDSS paired comparison, candidates | 1,328 | 1328 | `sample.ukidss_n_candidates` | `hotdust_clock.sample.derived.numbers` |
| UKIDSS paired comparison, both passing | 1,251 | 1251 | `sample.ukidss_n_both_pass` | `hotdust_clock.sample.derived.numbers` |
| UKIDSS minus baseline log CF, median | +0.021 | 0.0210179 | `sample.ukidss_delta_median` | `hotdust_clock.sample.derived.numbers` |
| same, 16th percentile | -0.005 | -0.00524951 | `sample.ukidss_delta_p16` | `hotdust_clock.sample.derived.numbers` |
| same, 84th percentile | +0.066 | 0.0657135 | `sample.ukidss_delta_p84` | `hotdust_clock.sample.derived.numbers` |
| median Eddington ratio, [O II] | 0.16 | 0.161165 | `sample.median_eddington_ratio_oii` | `hotdust_clock.sample.derived.numbers` |

## Covering factor

| Quantity | Printed | Computed | Key | Function |
|---|---|---|---|---|
| CAT3D-WIND refits | 25,886 | 25886 | `robustness.cat3d_n` | `robustness.cat3d.compare_log_cf` |
| CAT3D minus adopted | +0.0395 | 0.0395454 | `robustness.cat3d_median_offset` | `robustness.cat3d.compare_log_cf` |
| same, 16th percentile | +0.019 | 0.0191586 | `robustness.cat3d_p16` | `robustness.cat3d.compare_log_cf` |
| same, 84th percentile | +0.053 | 0.0531818 | `robustness.cat3d_p84` | `robustness.cat3d.compare_log_cf` |
| within 0.1 dex | 99.64% | 0.996369 | `robustness.cat3d_frac_within` | `robustness.cat3d.compare_log_cf` |
| Spearman rank correlation | 0.9955 | 0.995494 | `robustness.cat3d_spearman_rho` | `robustness.cat3d.compare_log_cf` |
| orientation | 0.035 | 0.0350295 | `robustness.inclination_half_width_30deg` | `robustness.inclination.central_half_width_dex` |
| orientation | 0.083 | 0.0829105 | `robustness.inclination_half_width_45deg` | `robustness.inclination.central_half_width_dex` |
| orientation | 0.16 | 0.159612 | `robustness.inclination_half_width_60deg` | `robustness.inclination.central_half_width_dex` |

## Attenuation

| Quantity | Printed | Computed | Key | Function |
|---|---|---|---|---|
| A_V^eff-CF slope | 1.79 | 1.78886 | `oii.av_cf_slope` | `hotdust_clock.oii.derived.numbers: figures.fig2.av_cf_fit(av_with_linear_ends)` |
| slope uncertainty | 0.18 | 0.178688 | `oii.av_cf_slope_se` | `hotdust_clock.oii.derived.numbers: figures.fig2.av_cf_fit(av_with_linear_ends)` |
| A_V^eff-CF intercept | 2.080 | 2.07951 | `oii.av_cf_intercept` | `hotdust_clock.oii.derived.numbers: figures.fig2.av_cf_fit(av_with_linear_ends)` |
| intercept uncertainty | 0.035 | 0.0346064 | `oii.av_cf_intercept_se` | `hotdust_clock.oii.derived.numbers: figures.fig2.av_cf_fit(av_with_linear_ends)` |
| reference relation change | 0.1 | 0.122589 | `oii.reference_av_change` | `hotdust_clock.oii.derived.numbers: garn_best_av at the highest minus lowest FIR SFR` |
| deficit at the lowest CF | 1.3 | 1.30374 | `oii.av_deficit_lowest_cf` | `hotdust_clock.oii.derived.numbers: garn_best_av minus A_V^eff in the lowest-CF FIR bin` |
| median log M_BH, [O II] | 8.9 | 8.92618 | `oii.median_log_mbh` | `hotdust_clock.oii.derived.numbers: median log M_BH of the [O II] sample` |
| reference log M_* | 10.97 | 10.9666 | `oii.reference_log_mstar` | `hotdust_clock.attenuation.reference_log_mstar` |
| effect of mass evolution | -0.18 | -0.183032 | `oii.mass_evolution_delta_av` | `hotdust_clock.oii.derived.numbers: garn_best_av at the evolved minus the local mass` |
| aperture test, matched redshift | 1.178 | 1.1775 | `oii.aperture_redshift` | `hotdust_clock.oii.derived.aperture_summary` |
| missing [O II] light | 11% | 0.114616 | `oii.aperture_missing_fraction` | `hotdust_clock.oii.derived.aperture_summary: robustness.aperture.aperture_estimate` |
| same, in dex | 0.05 | 0.0528682 | `oii.aperture_missing_dex` | `hotdust_clock.oii.derived.aperture_summary: robustness.aperture.aperture_estimate` |
| host-mass scatter | 0.25 | 0.25 | `oii.host_mass_scatter_dex` | `config: robustness.host_starlight.forward_scatter_dex / slope` |
| top bin retained, [O II] | 96% | 0.959815 | `oii.host_top_retention_oii` | `hotdust_clock.oii.derived.host_starlight_summary` |
| top bin retained, FIR | 88% | 0.87827 | `oii.host_top_retention_fir` | `hotdust_clock.oii.derived.host_starlight_summary` |
| host-starlight Delta A_V, minimum | -0.03 | -0.0281153 | `oii.host_delta_av_min` | `hotdust_clock.oii.derived.host_starlight_summary: host_starlight.mapped_reference` |
| host-starlight Delta A_V, maximum | +0.04 | 0.035307 | `oii.host_delta_av_max` | `hotdust_clock.oii.derived.host_starlight_summary: host_starlight.mapped_reference` |
| Figure 4, chi^2_G | 10.02 | 10.0175 | `oii.reference_sed_chi2` | `hotdust_clock.oii.derived.reference_sed (fit table)` |
| Figure 4, detected bands | 8 | 8 | `oii.reference_sed_n_detected` | `hotdust_clock.oii.derived.reference_sed (bands)` |

## FIR

| Quantity | Printed | Computed | Key | Function |
|---|---|---|---|---|
| FIR SFR, lowest-CF bin | 25.7 | 25.7297 | `fir.sfr_lowest_cf` | `fir.derived.numbers (fir_sequence, main8, shifted)` |
| FIR SFR, highest-CF bin |  | 153.041 | `fir.sfr_highest_cf` | `fir.derived.numbers (fir_sequence, main8, shifted)` |
| FIR SFR decline | 6 | 5.94803 | `fir.sfr_decline` | `fir.derived.numbers (ratio of the FIR sequence endpoints)` |
| minimum suppression | 83% | 0.831877 | `fir.lir_suppression` | `fir.derived.numbers (1 - 1/decline)` |
| dust mass | 10^8 | 2.28579e+08 | `fir.dust_mass_max_msun` | `fir.derived.numbers (10**log M_d of the highest-CF bin)` |
| whole-sample redshift shift (dex) | 0.008 | -0.0075737 | `fir.zshift_delta` | `fir.derived.numbers (zshift.json)` |
| redshift-matched FIR sample | 733 | 733 | `fir.n_zmatch` | `fir.derived.numbers (fits.parquet, zmatch)` |
| redshift split | 1.63 | 1.63491 | `fir.z_split` | `fir.derived.numbers (median redshift of the FIR sample)` |
| band omission, no W1/W2 | 7.9% | 0.0787984 | `fir.band_omission_w12` | `fir.derived.numbers (largest fractional L_IR change over the bins)` |
| band omission, no W1-W3 | 6.1% | 0.0612049 | `fir.band_omission_w123` | `fir.derived.numbers (largest fractional L_IR change over the bins)` |

## Robustness

| Quantity | Printed | Computed | Key | Function |
|---|---|---|---|---|
| energy-balance SFR, lowest CF | 31.0 | 30.9694 | `fir.eb_sfr_lowest_cf` | `fir.derived.numbers (compute_eb at c=2, r=0.5)` |
| energy-balance A_V, lowest CF | 0.96 | 0.964535 | `fir.eb_av_lowest_cf` | `fir.derived.numbers (compute_eb at c=2, r=0.5)` |
| A_V^eff, lowest CF | 0.83 | 0.825397 | `fir.av_lowest_cf` | `fir.derived.numbers (av_with_linear_ends)` |
| null Monte Carlo offset, minimum | -0.005 | -0.00530837 | `fir.null_offset_min` | `fir.derived.numbers (propagation of both tracers)` |
| null Monte Carlo offset, maximum | +0.032 | 0.0323691 | `fir.null_offset_max` | `fir.derived.numbers (propagation of both tracers)` |
| null realisations with the trend | 0 | 0 | `fir.null_frequency_morphology` | `fir.derived.numbers (null Monte Carlo, 1000 draws)` |
| alternative-sequence factor | 3 | 3 | `fir.alternative_factor` | `fir.derived.numbers (robustness.alternative_sequences.factor)` |
| same, in dex | 0.48 | 0.477121 | `fir.alternative_dex` | `fir.derived.numbers (log10 of the constructed factor)` |

## [O II]/[Ne V] attenuation (Section 3)

| Quantity | Printed | Computed | Key | Function |
|---|---|---|---|---|
| k(3426) - k(3727), smallest of three curves | 0.07 | 0.0723863 | `nlr_attenuation.delta_k_min` | `robustness.nlr_attenuation` |
| k(3426) - k(3727), largest of three curves | 0.14 | 0.143493 | `nlr_attenuation.delta_k_max` | `robustness.nlr_attenuation` |
| largest change of a bin's [O II] SFR at A_V = 2 | < 4% | 0.0391808 | `nlr_attenuation.max_oii_sfr_change` | `robustness.nlr_attenuation` |
| A_V raising the ratio to 1.5, smallest | ≈8 | 8.31263 | `nlr_attenuation.av_for_high_ratio_min` | `robustness.nlr_attenuation` |
| A_V raising the ratio to 1.5, largest | ≈17 | 16.4783 | `nlr_attenuation.av_for_high_ratio_max` | `robustness.nlr_attenuation` |

## AGN dust SED (Appendix A.4)

| Quantity | Printed | Computed | Key | Function |
|---|---|---|---|---|
| SFR ratio, highest/lowest CF, fiducial template | 5.9 | 5.94803 | `agn_templates.sfr_ratio_fiducial` | `robustness.agn_templates.figure_data` |
| same, Mullaney et al. (2011) | 7.0 | 6.96339 | `agn_templates.sfr_ratio_mullaney2011_high` | `robustness.agn_templates.figure_data` |
| same, Symeonidis et al. (2016) | 11.6 | 11.5911 | `agn_templates.sfr_ratio_symeonidis2016` | `robustness.agn_templates.figure_data` |
| A_V^eff decrease, lowest CF, Mullaney et al. (2011) | 0.25 | 0.248347 | `agn_templates.av_drop_lowest_cf_mullaney2011_high` | `robustness.agn_templates.figure_data` |
| same, Symeonidis et al. (2016) | 0.71 | 0.708687 | `agn_templates.av_drop_lowest_cf_symeonidis2016` | `robustness.agn_templates.figure_data` |

## Supporting counts and intermediate values

| Key | Value | Function |
|---|---|---|
| `sample.n_oii_preselection_sdss` | 21228 | `hotdust_clock.sample.derived.numbers` |
| `sample.n_oii_preselection_desi` | 6381 | `hotdust_clock.sample.derived.numbers` |
| `sample.n_oii_final_sdss` | 19902 | `hotdust_clock.sample.derived.numbers` |
| `sample.n_oii_final_desi` | 5984 | `hotdust_clock.sample.derived.numbers` |
| `sample.n_fir_preselection_sdss` | 2328 | `hotdust_clock.sample.derived.numbers` |
| `sample.n_fir_preselection_desi` | 2077 | `hotdust_clock.sample.derived.numbers` |
| `sample.n_fir_final_sdss` | 2099 | `hotdust_clock.sample.derived.numbers` |
| `sample.n_fir_final_desi` | 1884 | `hotdust_clock.sample.derived.numbers` |
| `sample.n_cf_floor_oii_sdss` | 40 | `hotdust_clock.sample.derived.numbers` |
| `sample.n_cf_floor_oii_desi` | 29 | `hotdust_clock.sample.derived.numbers` |
| `sample.n_cf_floor_fir_sdss` | 4 | `hotdust_clock.sample.derived.numbers` |
| `sample.n_cf_floor_fir_desi` | 35 | `hotdust_clock.sample.derived.numbers` |
| `sample.w12_n_oii` | 38331 | `hotdust_clock.sample.derived.numbers` |
| `sample.w12_n_both_oii` | 38167 | `hotdust_clock.sample.derived.numbers` |
| `sample.w12_n_fir` | 240452 | `hotdust_clock.sample.derived.numbers` |
| `sample.w12_n_both_fir` | 239472 | `hotdust_clock.sample.derived.numbers` |
| `sample.av_n_eligible_oii` | 27501 | `hotdust_clock.sample.derived.numbers` |
| `sample.av_n_excluded_oii` | 886 | `hotdust_clock.sample.derived.numbers` |
| `sample.av_n_eligible_fir` | 4353 | `hotdust_clock.sample.derived.numbers` |
| `sample.av_n_excluded_fir` | 167 | `hotdust_clock.sample.derived.numbers` |
| `sample.chi2_n_desi` | 382884 | `hotdust_clock.sample.derived.numbers` |
| `sample.chi2_threshold_desi` | 421.781 | `hotdust_clock.sample.derived.numbers` |
| `sample.chi2_n_sdss` | 286736 | `hotdust_clock.sample.derived.numbers` |
| `sample.chi2_threshold_sdss` | 78.3449 | `hotdust_clock.sample.derived.numbers` |
| `sample.repeat_median_log_l5100` | -0.012954 | `hotdust_clock.sample.derived.numbers` |
| `sample.repeat_median_log_cf` | 0.0185577 | `hotdust_clock.sample.derived.numbers` |
| `sample.repeat_median_log_mbh` | 0.0145665 | `hotdust_clock.sample.derived.numbers` |
| `fir.log_dust_mass_min` | 7.73983 | `fir.derived.numbers (fits.parquet, main8)` |
| `fir.log_dust_mass_max` | 8.35904 | `fir.derived.numbers (fits.parquet, main8)` |
| `fir.alternative_lbol_lbol_change` | -0.467868 | `fir.derived.numbers (endpoint bin means)` |
| `fir.alternative_lbol_mbh_change` | -0.00270659 | `fir.derived.numbers (endpoint bin means)` |
| `fir.alternative_mbh_lbol_change` | 0.00654033 | `fir.derived.numbers (endpoint bin means)` |
| `fir.alternative_mbh_mbh_change` | 0.47032 | `fir.derived.numbers (endpoint bin means)` |
| `fir.alternative_both_lbol_change` | 0.47818 | `fir.derived.numbers (endpoint bin means)` |
| `fir.alternative_both_mbh_change` | 0.472527 | `fir.derived.numbers (endpoint bin means)` |

## Parameters

Analysis choices are not computed; they are read from `config/paper.yaml`.

| Parameter | Value | Key |
|---|---|---|
| log L_bol lower limit | 46 | `sample.log_lbol_min` |
| [O II] redshift range | (0.8, 1.3) | `sample.z_oii` |
| FIR redshift range | (0.36, 2) | `sample.z_fir` |
| W1/W2 S/N threshold | 3 | `sample.w12_snr_min` |
| A_V gate | 0.3 | `sample.av_max` |
| log CF floor | -1.2 | `sample.log_cf_min` |
| chi-squared gate k, MAD scale | 2, 1.4826 | `sample.chi2_gate_k`, `sample.chi2_mad_scale` |
| bins ([O II], FIR) | 10, 8 | `bins.oii`, `bins.fir` |
| narrow-line ratio r (fiducial, range) | fiducial = 0.5, low = 0, high = 1.5 | `oii.narrow_line_ratio` |
| [O II] bootstraps | 1000 | `oii.mcmc.n_bootstrap` |
| FIR stacking estimator | B | `fir.estimator` |
| FIR bootstraps | 200 | `fir.n_bootstrap` |
| MBB beta, Monte Carlo draws | 2, 1000 | `fir.mbb.beta`, `fir.mbb.n_mc` |
| energy-balance c (fiducial, range) | c_fiducial = 2, c_low = 1, c_high = 2.55 | `attenuation.energy_balance` |
| null Monte Carlo draws | 1000 | `robustness.null_mc.n_draws` |
| alternative-sequence factor | 3 | `robustness.alternative_sequences.factor` |

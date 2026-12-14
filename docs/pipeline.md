# From public data to derived products (level 2)

This document describes how the derived products in `data/derived/` were
computed from public survey data. Each step names the code that runs it (in
this package, or in `qsokit` 0.4.1, the general-purpose library this package
depends on), its inputs and outputs, and the computing it took in
production. The code is the production logic. Each step was rerun with this
package on samples of sources, bins and bootstrap draws, in the reference
environment (see the top-level `README.md`), and compared with the production
outputs; the result is given under **Checked against production**.

Level 2 is not needed to reproduce the figures and numbers. It needs the
public data listed below and cluster-scale computing for the photometry, the
SED fits and the line fits. Most steps are library calls rather than
command-line drivers: the orchestration that ran them over the full sample
(catalogue queries, forced photometry over the unWISE tiles, scheduling of the
fits) is not part of this package. The steps that took thousands of CPU-hours
and need to be restartable have drivers (`hotdust_clock.oii.jobs`,
`hotdust_clock.robustness.jobs`).

## Overview

| Stage | What | Code | Output product (`data/README.md`) |
|---|---|---|---|
| 1 | Parent samples from the SDSS and DESI quasar catalogues; redshift and luminosity window | `hotdust_clock.sample.parent` | Parent table |
| 2 | Radio, Herschel-footprint and SDSS–DESI duplicate flags; W1/W2 availability | `hotdust_clock.sample.flags`, `qsokit.catalogs.photometry` | Parent table |
| 3 | Spectral coverage of the rest-frame spectra | `hotdust_clock.sample.coverage`, `qsokit.spectra` | Survey per-source tables and spectral-coverage audits |
| 4 | Photometry for the SED fits | `hotdust_clock.sample.photometry`, `qsokit.wise`, `qsokit.sed` | SED input photometry |
| 5 | Per-source SED fits (accretion disk, hot dust, torus) | `hotdust_clock.sample.sed`, `qsokit.sed` | SED fit table |
| 6 | Selection, covering-factor residuals `CF_k`, hot-dust bins | `hotdust_clock.sample.gates`, `.cutflow`, `.cfk`, `.bins` | `sources.parquet` |
| 7 | Composite spectra, [O II] line fits, star-formation rates | `python -m hotdust_clock.oii.jobs`, `hotdust_clock.oii` | [O II] composites and chains |
| 8 | Herschel and WISE stacking; modified-blackbody fits | `hotdust_clock.fir` | FIR and WISE stacking products |
| 9 | Robustness tests | `python -m hotdust_clock.robustness.jobs`, `python -m hotdust_clock.robustness.agn_sed_fits`, `hotdust_clock.robustness` | Host-starlight refits; alternative-torus refits; AGN-SED refits |
| 10 | Derived products | `python -m hotdust_clock.export` | `data/derived/` |

All parameters are read from `config/paper.yaml`; the functions take them as
explicit arguments and keep no hidden defaults.

## Public data

None of these data are redistributed with this package. Photometry is matched
to each source by identifier where the catalogue provides one (`TARGETID`,
`ls_id`, plate–MJD–fibre) and otherwise within a fixed radius (2″ for AllWISE,
FIRST and UKIDSS, 3″ for VLASS), so no step needs a whole-catalogue download.
Volumes are approximate.

| Dataset | Release | Obtain from | Used | Volume |
|---|---|---|---|---|
| SDSS DR16 quasar catalogue (DR16Q; Lyke et al. 2020) | DR16, v4 | <https://www.sdss.org/dr16/algorithms/qso_catalog/> | `PLATE`, `MJD`, `FIBERID`, `RA`, `DEC`, `Z`, `PSFMAG`, `W1_MAG`, `W2_MAG`, `FIRST_MATCHED`; 750,414 rows | ~1 GB |
| DR16Q quasar properties (Wu & Shen 2022) | 2022 release | <http://quasar.astro.illinois.edu/paper_data/DR16Q/> | `LOGLBOL`, `LOGMBH_MGII`, `LOGL3000`, `LOGLEDD_RATIO`, row-aligned to DR16Q | ~1 GB |
| SDSS DR16 spectra | DR16 | <https://dr16.sdss.org/> | wavelength, flux, inverse variance of the [O II]-sample spectra | ~2 MB per spectrum |
| DESI DR1 AGN/galaxy classification VAC | DR1 v1.0 | <https://data.desi.lbl.gov/doc/releases/dr1/vac/agngal/> | `TARGETID`, `Z`, `SPECTYPE`, `AGN_MASKBITS`: `SPECTYPE = QSO` with the broad-line bit (12) set | ~1 GB |
| DESI DR1 spectra | DR1 | <https://data.desi.lbl.gov/doc/releases/dr1/> | coadded spectra, read per target | ~1–2 MB per spectrum |
| AllWISE source catalogue | AllWISE | <https://irsa.ipac.caltech.edu/Missions/wise.html> | W1–W4 fluxes and quality flags within 2″; the flux scale of the forced W4 photometry and of the W3/W4 stack calibration | queries only |
| unWISE coadds | full-depth AllWISE coadds | <https://unwise.me> | W3/W4 image tiles (`-img-m`, `-invvar-m`, `-n-m`), for the forced W4 photometry and the W3/W4 stacks | ~19 MB per band per tile |
| Legacy Surveys DR9 | DR9 tractor | <https://www.legacysurvey.org/dr9/> | `grz` and W1–W3 fluxes with inverse variances, `mw_transmission_*`, `nobs_*`, `maskbits`, `ebv`; neighbours within 60″ for the W4 fit | queries only |
| UKIDSS Large Area Survey | DR9 | <https://wsa.roe.ac.uk/> | `YJHK` aperture magnitudes within 2″, for the near-infrared test only | queries only |
| FIRST | 2014-12-17 catalogue | <http://sundog.stsci.edu/> | positions; a DESI source is radio-quiet with no counterpart within 2″ (SDSS uses `FIRST_MATCHED`) | ~100 MB |
| VLASS | Quick Look median stack, epochs 1–3 | <https://vlass-dl.nrao.edu/vlass/quicklook/catalogs/median_stack/> | positions and `SNR`; radio-quiet with no counterpart within 3″ at S/N ≥ 5 | 1.2 GB |
| H-ATLAS maps | DR1 (GAMA 9, 12, 15) and DR2 (NGP) | <https://www.h-atlas.org> | background-subtracted 100, 160, 250, 350 and 500 µm maps of the four fields, and the SPIRE beam maps | ~1–2 GB |

Galactic reddening is read from the `ebv` column that the catalogues carry
and applied with the Cardelli et al. (1989) curve.

Three inputs are products of the analysis rather than of a data release. Their
values are carried by the parent table, the long-format photometry and the
rest-frame spectra released as intermediate products, so level 2 can be run
from those:

- the quasar properties from fits to the DESI DR1 coadds (log L_bol,
  log M_BH, log L_3000, continuum S/N), used for the DESI selection;
- the DESI optical and WISE photometry pre-matched from Legacy Surveys DR9 and
  AllWISE (`qsokit.catalogs` reads both archives directly);
- the rest-frame spectra on the common grid, built from the SDSS and DESI
  spectra with PyQSOFit.

## Third-party models

None of these models is redistributed with this package. They are used only
by the robustness tests (including Figure 9) and by Figure 4.

**Bruzual & Charlot (2003) simple stellar population.** From
<http://www.bruzual.org/bc03/>: the 2.5 Gyr, solar-metallicity (Z = 0.02)
spectrum of the 2003 release (high resolution, Chabrier IMF). A gzipped
two-column copy (wavelength in Å, flux) also ships with PyQSOFit as
`pyqsofit/bc03/16_ssp_2.5Gyr_z02.spec.gz`. Point `oii.stellar_template` in
`config/export.yaml` at that file; it is read by
`hotdust_clock.robustness.host_starlight.read_ssp_template`. Only the shape is
used; the normalization comes from the Bell et al. (2003) mass-to-light ratio
(`bell_mass_to_light` in `config/paper.yaml`).

**CAT3D-WIND torus model grid (Hönig & Kishimoto 2017).** From
<http://www.sungrazer.org/cat3d.html>: `CAT3D-WIND_SED_GRID.tar.gz` (78 MB,
17,820 templates). The template headers restrict redistribution to the
author's permission. Unpack it and build the cache once:

```python
from hotdust_clock.robustness.cat3d import create_grid_cache

create_grid_cache(
    "CAT3D-WIND_SED_GRID",
    "cat3d_grid_cache.npz",
    inclinations=[0, 15, 30, 45, 60, 75, 90],
)
```

then pass it to `python -m hotdust_clock.robustness.jobs cat3d --grid-cache
cat3d_grid_cache.npz` (stage 9). The same cache provides the CAT3D-WIND
templates of Figure 9.

**AGN dust SEDs of Figure 9.** Read by
`hotdust_clock.robustness.agn_sed_models`; the paths go into
`config/agn_sed.yaml` (template: `config/agn_sed.example.yaml`).

- Mullaney et al. (2011): the arXiv source tarball of arXiv:1102.1425
  (<https://arxiv.org/src/1102.1425>; `table3.tex` and `figure7.eps`). The
  high- and low-luminosity SEDs are tabulated at 6–12.6 µm; the longer
  wavelengths are read from the vector curves of Figure 7 and continued to
  1000 µm with a modified blackbody fitted at ≥ 65 µm (`mullaney2011`).
  Below 6 µm the SEDs follow the slope of their first segment.
- Symeonidis et al. (2016): the online supplementary material of
  doi:10.1093/mnras/stw667, whose `table2.txt` holds Table D1; the mean SED is
  used (`symeonidis2016`).
- CLUMPY (Nenkova et al. 2008; orientation-averaged) and SKIRTOR (Stalevski
  et al. 2012, 2016): the `complete.hdf5` libraries of
  <https://zenodo.org/records/23420867> (CLUMPY, 124,740 templates) and
  <https://zenodo.org/records/23424967> (SKIRTOR, 19,200 templates including
  inclination).

## Stages 1–6: sample

### Wide parent

- **Code:** `hotdust_clock.sample.parent.load_sdss_parent` and `load_desi_parent` (which call `qsokit.catalogs.sdss` and `qsokit.catalogs.desi`), then `concat_parents` and `select_wide_parent`.
- **Inputs:** DR16Q and the Wu & Shen property table, row-aligned on plate, MJD and fibre; the DESI DR1 quasar property table. The window is `sample.z_fir` (open interval) and `sample.log_lbol_precut` (strict). No SED, radio, footprint or W1/W2 cut is applied here.
- **Outputs:** Parent table.
- **Production scale:** 674,919 rows (289,480 SDSS and 385,439 DESI); 30 s and 5 GB on one core.
- **Checked against production:** membership of all 674,919 rows identical; sampled rows on both sides of the redshift and luminosity limits identical.

### Radio, footprint and duplicate flags

- **Code:** `hotdust_clock.sample.flags.compute_quality_flags` (calls `qsokit.catalogs.radio` and `qsokit.fir.footprint.contains`).
- **Inputs:** Parent table; FIRST; VLASS; the four H-ATLAS 250 µm maps. Radii `sample.first_match_arcsec` (FIRST and the SDSS–DESI duplicate test, against all 750,414 DR16Q positions) and `sample.vlass_match_arcsec` with `sample.vlass_snr_min`. A source is inside the footprint when its `fir.stamp_arcmin` stamp is complete and at most `fir.stamp_blank_max_frac` blank.
- **Outputs:** `first_rq`, `vlass_rq`, `is_sdss_duplicate`, `in_hatlas` on the parent table.
- **Production scale:** full parent; minutes on one core.
- **Checked against production:** 684 sources, including those nearest to the 2″ and 3″ match radii on either side, identical.

### W1/W2 availability

- **Code:** `qsokit.catalogs.photometry.w12_available_from_photometry` and `w12_snr_from_photometry`.
- **Inputs:** WISE W1/W2 photometry (long format) and its per-source summary. A source is available when both bands have a finite flux and a positive statistical error; the gate later uses `sample.w12_snr_min`.
- **Outputs:** availability and S/N columns of `sources.parquet`; `sample/w12_snr.json`.
- **Checked against production:** recomputed for the full parent in the selection check below.

### Spectral coverage

- **Code:** `qsokit.spectra.availability.coverage_from_processed_files`, then `hotdust_clock.sample.coverage.coverage_frame`.
- **Inputs:** the rest-frame spectra on the common grid (one cube and one identifier table per survey, 2.2 GB together) and the spectral-coverage audits (`source_id`, `core_pass`). An available source without an audit is an error.
- **Outputs:** the spectral-coverage flag of the [O II] selection.
- **Checked against production:** 211 sources, including sources that failed the audit, identical.

### SED input photometry

- **Code:** `hotdust_clock.sample.photometry.assemble_provisional` (calls `qsokit.sed.censoring` and `qsokit.wise.w34_rows`).
- **Inputs:** the long-format optical, W1/W2 and W3 photometry (Legacy Surveys DR9 tractor); one forced W4 measurement per source on the unWISE images, scaled by the calibration factor K_W4 = 0.910 that is stored with the measurements. W3 and W4 are censored at `sample.w34_detect_nsigma`. The forced photometry itself is upstream (`qsokit.wise`) and is not rerun here.
- **Outputs:** SED input photometry (long format, 105 MB).
- **Production scale:** full parent; 2 minutes and 7 GB on one core.
- **Checked against production:** full parent: all 5,287,304 photometry rows (constraint type, flux, error, threshold, source, calibration version) identical, and the W3/W4 readiness of all 674,919 sources identical.

### Per-source SED fit

- **Code:** `qsokit.sed.sample_photometry.source_photometry_from_products`, then `hotdust_clock.sample.sed.fit_sources` with `require_w34=True` (calls `qsokit.sed.linear_fit`). A source with optical coverage but no W3 or W4 is returned as `w34_missing`.
- **Inputs:** SED input photometry and redshift; cosmology `cosmology.sed`; the calibration term is included in the chi-squared.
- **Outputs:** SED fit table (99 MB).
- **Production scale:** one fit per parent row, under a second each.
- **Checked against production:** 160 sources (84 SDSS, 76 DESI), chosen to include W3/W4 upper limits and sources near the A_V, covering-factor, chi-squared and dust-temperature limits: status, chi-squared, A_V, dust temperature, log CF, log L5100, 1–3 µm dust luminosity and band count identical.

### Selection, covering-factor residuals and bins

- **Code:** `hotdust_clock.sample.chi2.estimate_survey_mad`, `hotdust_clock.sample.gates.select_mask`, `hotdust_clock.sample.cutflow.cutflow`, `hotdust_clock.sample.cfk.fit_cf_k`, and the equal-count assigners in `hotdust_clock.sample.bins` (applied to the sources that pass all cuts).
- **Inputs:** the parent table with its flags, W1/W2 availability, spectral coverage and the SED fit table. The chi-squared threshold is `median + k · scale · MAD` of `log10 chi2`, per survey, over successful fits (`sample.chi2_gate_k`, `sample.chi2_mad_scale`). The other cuts are `sample.log_lbol_min`, `sample.z_oii`, `sample.z_fir`, `sample.av_max`, `sample.log_cf_min` and `sample.w12_snr_min`; bin counts are in `bins`.
- **Outputs:** `sources.parquet`, `sample/cf_k.json`, `sample/chi2_gate.json`.
- **Production scale:** [O II] pre-selection 27,609, final 25,886; FIR pre-selection 4,405, final 3,983; ten [O II] and eight FIR bins.
- **Checked against production:** recomputed for the full parent from the production flags and SED fits: W1/W2 availability of all sources, both chi-squared thresholds, every count from pre-selection to the final samples, the sources removed by the covering-factor floor, and the [O II] and FIR bin memberships identical. The `CF_k` regression coefficients agree to 5 × 10⁻¹⁴.

## Stage 7: [O II] composites and star-formation rates

### Composite spectra

- **Code:** `hotdust_clock.oii.spectra.assemble_spectrum` (calls `qsokit.spectra.build`); the bootstrap median composites are built by `hotdust_clock.oii.jobs`, and their pixel errors by `qsokit.spectra.composite.sigma_pix_from_bootstraps`.
- **Command:** `python -m hotdust_clock.oii.jobs bootstrap --spectra <cube> --ids <ids> --bins <bins> --config config/paper.yaml --output <dir> --workers <n>`. Each (bin, draw) unit is written to its own checkpoint; an interrupted run resumes.
- **Inputs:** the rest-frame spectra (for SDSS, the DR16Q row numbers map plate–MJD–fibre to files) and the [O II] bins.
- **Outputs:** [O II] bin spectra cube (2.1 GB) and bootstrap composites (200 MB); `oii/ed2.npz`.
- **Production scale:** 25,886 sources, 10 bins × 1,000 bootstrap draws; about one second per draw.
- **Checked against production:** 40 spectra (20 SDSS, 20 DESI) identical to the production cube; 9 bootstrap composites (bins 0, 4 and 9, three draws each) identical.

### [O II] line fits

- **Code:** `hotdust_clock.oii.analysis.fit_composite` (line profiles, templates and the `emcee` sampler of `qsokit.spectra`); `hotdust_clock.oii.analysis.summarize_chains` and `hotdust_clock.oii.derived` reduce the chains to line fluxes and star-formation rates.
- **Command:** `python -m hotdust_clock.oii.jobs mcmc ... --p0s <starting positions> --mcmc-seed <seed>`; it requires the complete bootstrap set of each bin.
- **Outputs:** [O II] MCMC chains (1.8 GB); `oii/sequence.parquet`, `oii/sequence.json` and the posterior draws in `oii/ed2.npz`.
- **Production scale:** 10,000 fits (10 bins × 1,000 draws), 20–30 s each on one core, about 70 CPU-hours.
- **Checked against production:** the production sampler state was not stored, so new chains differ element by element. For five refitted draws (bins 0, 4 and 9) the posterior medians of all ten parameters agree with production to within 0.09 of the posterior standard deviation.

## Stage 8: far-infrared and WISE stacking

All stacks use the same estimator: each flux or pixel is divided by the
bolometric flux of its source before the median is taken, and the result is
multiplied by the median bolometric flux of the contributing sources;
bootstrap resamples repeat the normalization. The member resamples of a bin
are seeded by `2 + 10 · bin` and shared by all nine bands.

### H-ATLAS stacks

- **Code:** `hotdust_clock.fir.stacking.load_hatlas_maps` and `stack_bin_fields` (call `qsokit.fir.stacking.collect_stamps`, `measure_flux`, `bootstrap_flux` and `qsokit.fir.estimators.stack_image`); `stack_bin` stacks a single map. The four fields are searched in the order GAMA 9, GAMA 12, GAMA 15, NGP, and each source enters the stack from the first field that holds a usable stamp.
- **Inputs:** the background-subtracted maps at 100, 160, 250, 350 and 500 µm; the SPIRE beam maps; member positions, redshifts and weights. 5′ stamps more than 50% blank are rejected; the GAMA DR1 SPIRE maps are rescaled to the DR2 calibration.
- **Outputs:** stacked images, aperture (PACS) and beam-fitted (SPIRE) photometry with 200-draw bootstrap errors, and per-band member tables (part of the FIR and WISE stacking products).
- **Production scale:** 22 bins over five campaigns × five bands; about 40 s per bin and band on one core, with an 8 GB peak from reading the maps.
- **Checked against production:** two bins × three bands identical in photometry, in every pixel of the stacked images and in the member lists.

### WISE stacks

- **Code:** `hotdust_clock.fir.wise.catalog_point` and `assemble_wise_bands` for W1/W2; `qsokit.wise.stack.stack_bins_from_tiles` for the W3/W4 image stacks, with the aperture calibration verified by `qsokit.wise.stack_cal.load_band_cal`.
- **Inputs:** per-source W1/W2 fluxes; unWISE W3/W4 tiles and the tile atlas; member positions and weights; the W3 and W4 calibration records. Apertures of 8.25″ (W3) and 16.5″ (W4) with a 50–70″ background annulus.
- **Outputs:** W1–W4 flux densities and bootstrap errors, and W3/W4 member audits (part of the FIR and WISE stacking products).
- **Checked against production:** two bins: W3/W4 stack photometry, member audits, the four assembled fluxes and errors and the calibration factors identical, except one 84th-percentile error that differs by 6 × 10⁻¹⁷ mJy (last bit). The stacked W3/W4 images were not stored in production and are not compared.

### Modified-blackbody fits

- **Code:** `hotdust_clock.fir.mbb.fit_campaign` (calls `qsokit.fir.mbb`).
- **Inputs:** the nine-band stacked photometry and per-band member samples (`hotdust_clock.fir.bands`). β = 2, the AGN template, and 1,000 Monte Carlo realizations.
- **Outputs:** `fir/photometry.parquet`, `fir/fits.parquet`, `fir/lir_mc.npz`, `fir/zshift.json`, `fir/stamps.npz`.
- **Production scale:** 22 bins × 1,000 realizations, about 70 minutes on one core (run by `python -m hotdust_clock.export --only fir`).
- **Checked against production:** all 22 fits and their Monte Carlo draws identical.

## Stage 9: robustness tests

### Host-starlight injection

- **Code:** `hotdust_clock.robustness.host_starlight` (host flux per unit stellar mass, mass assignment from the black-hole mass, perturbed photometry), refitted with `qsokit.sed.linear_fit.fit_source`; `hotdust_clock.oii.derived` summarizes the refits.
- **Command:** `python -m hotdust_clock.robustness.jobs host --photometry <SED input photometry> --sources <sources> --host-per-mass <table> --config config/paper.yaml --output <checkpoints> --workers <n>`, then `python -m hotdust_clock.robustness.jobs host-table` with the same inputs and `--checkpoints`, `--output` to collect the refit table.
- **Inputs:** SED input photometry; redshift and black-hole mass; the BC03 spectrum. Four random draws and three coherent scalings per source (`robustness.host_starlight`).
- **Outputs:** host-starlight injection refits (34 MB); `robustness/host_starlight.json`.
- **Production scale:** 29,143 sources × 7 refits = 204,001 fits, about 0.4 s each.
- **Checked against production:** 357 refits (51 sources, 7 scenarios each): 340 identical, 17 differ in log CF by at most 1.5 × 10⁻⁷ (last digits of the optimizer). No upper limit is shifted to a negative threshold in production (0 of 120,687 upper-limit rows); that branch is covered by a unit test.

### Fibre aperture

- **Code:** `hotdust_clock.robustness.aperture` (contrast draws, enclosed-fraction model and fit).
- **Inputs:** the fibre-group membership of the matched sample and the per-bin, per-group bootstrap line strengths. The matched sample and its composites were built upstream from the same spectra and the same composite code.
- **Outputs:** `robustness/aperture_draws.npz`, `robustness/aperture.json`.
- **Checked against production:** the matched composites of bin 0 in all three fibre groups (389 sources each) identical in flux and error.

### Alternative torus model

- **Code:** `hotdust_clock.robustness.cat3d`.
- **Command:** `python -m hotdust_clock.robustness.jobs cat3d --photometry <SED input photometry> --sources <sources> --fits <SED fit table> --grid-cache <cache> --config config/paper.yaml --output <checkpoints> --workers <n>`.
- **Outputs:** alternative-torus refit checkpoints (86 MB), read by the export.
- **Production scale:** 25,886 sources, about 300 CPU-hours (2.5 hours on 120 cores).
- **Checked against production:** full rerun. The fit is a coarse grid scan followed by a local optimizer, which is sensitive to last-digit differences in the model evaluation: about 4% of the sources land in a different local minimum. The coarse scan is identical, and the summary statistics quoted in the paper (median offset, 16th and 84th percentiles, fraction within 0.1 dex, rank correlation) are unchanged at the printed precision.

### Alternative AGN dust SEDs (Figure 9)

- **Code:** `hotdust_clock.robustness.agn_sed_models` (SEDs and libraries) and `hotdust_clock.robustness.agn_sed_fits` (fits); the per-bin inputs are those of the modified-blackbody fits (`hotdust_clock.fir.mbb.bin_inputs`, campaign `main8`).
- **Commands:** `python -m hotdust_clock.robustness.agn_sed_fits <step> --inputs config/agn_sed.yaml --config config/paper.yaml`, with the steps in this order:
  1. `fixed`: nine-band fits with the fiducial template, the two Mullaney et al. SEDs and the Symeonidis et al. SED, each with 300 Monte Carlo realizations (`fits.csv`);
  2. `reference`: seven-band (W3–500 µm) fits with the two Mullaney et al. SEDs; the better one sets chi2_ref and the acceptance thresholds chi2_ref + k s^2, s^2 = chi2_ref / 4, k = 4 and 9 (`references.csv`);
  3. `library --workers <n>`: seven-band fits with each of the 268,680 library templates in every bin (`chunks/`);
  4. `refine --workers <n>`: refits from several starts of the templates near either threshold (`refits/`);
  5. `envelope`: accepted templates and the range of their best-fit SFRs per template group (`envelope.csv`).
- **Inputs:** the FIR and WISE stacking products; the third-party SEDs and libraries above. Steps 3–5 need the optional dependencies (`pip install -e ".[agn-sed]"`: numba, h5py).
- **Outputs:** `fits.csv` and `envelope.csv`, read by the export step `agn_templates` (`robustness/agn_templates.parquet`, `robustness/agn_template_envelope.parquet`).
- **Production scale:** step 3 runs 2,149,440 fits (8 bins × 268,680 templates) and step 4 refits those near a threshold; 8 and 7 minutes on 64 cores (about 15 CPU-hours in all). Step 1 takes about 30 minutes on one core.
- **Checked against production:** full rerun. The three empirical SEDs are identical to those used in production. The reference chi2 agrees to 2 × 10⁻¹⁰ relative. All 2,149,440 library fits, after the boundary refits, are identical in chi2 and SFR, no template changes acceptance, and every row of the envelope (counts and SFR range) is identical. The nominal fixed-template fits agree to 2 × 10⁻⁸ in SFR; their Monte Carlo intervals agree to 3.4% (largest difference 0.36 M☉ yr⁻¹, upper error of the Symeonidis et al. SED in the highest-CF bin), because a few of the 300 realizations converge differently when the model is evaluated with last-digit differences. The derived products keep the production values.

### Other tests

Band omission (`hotdust_clock.robustness.band_omission`), the alternative
sequences (`alternative_sequences`), the energy-balance correction
(`energy_balance`), the null tests with correlated uncertainties (`null_mc`)
and the inclination scatter (`inclination`) are computed from the stacked
photometry and the derived products, by the export or at level 1, in seconds
to minutes.

## Stage 10: derived products

```sh
python -m hotdust_clock.export --inputs config/export.yaml \
    --config config/paper.yaml --out data/derived_rebuilt [--only sample oii fir robustness agn_templates]
```

recomputes the derived products from the intermediate products of stages
1–9. It writes `MANIFEST.json` with the sha256 of every output, the sha256 of
every input and the software versions. In production it took about 7 minutes
for the sample and [O II] steps, about 70 minutes for the FIR step and seconds
for the robustness step, on one core.

## Computing summary

Measured on one core of the reference node unless stated.

| Step | Units | Cost |
|---|---|---|
| [O II] bootstrap composites | 10,000 | ~3 CPU-hours |
| [O II] line fits | 10,000 | ~70 CPU-hours |
| Host-starlight refits | 204,001 | ~25 CPU-hours |
| Alternative-torus refits | 25,886 | ~300 CPU-hours |
| FIR modified-blackbody fits | 22 × 1,000 | ~1 CPU-hour |
| AGN-SED library fits and refits (Figure 9) | 2,149,440 | ~15 CPU-hours |
| Export of the derived products | — | ~1.5 hours |

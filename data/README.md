# Data

Two tiers of data accompany this package. Both are released under the
Creative Commons Attribution 4.0 International License (CC BY 4.0); the code
is under the MIT License.

| Tier | What | Size | Where |
|---|---|---|---|
| Derived products (level 1) | Per-source table, per-bin [O II] and FIR products, inputs of every figure and of every number | ~8 MB | shipped with the code as `data/derived/`; also on Zenodo |
| Intermediate products (level 2) | Inputs from which the derived products are recomputed by `python -m hotdust_clock.export` | 6.7 GB | Zenodo only ([doi:10.5281/zenodo.25204353](https://doi.org/10.5281/zenodo.25204353)) |

## Derived products

`data/derived/MANIFEST.json` lists every file with its size and sha256, and
records for each export step its inputs (with sha256) and the software
versions used. Readers refuse a directory whose files do not match the
manifest; to check by hand:

```sh
python -c "from hotdust_clock.derived import DerivedDir; DerivedDir('data/derived').verify()"
```

| File | Content |
|---|---|
| `sources.parquet` | One row per source of the [O II] or FIR pre-selection sample (31,244 rows): identifiers, redshift, luminosities, black-hole mass, physical `log CF`, the residual `log CF_k`, bin memberships, the selection flags from pre-selection to the final samples, and the key SED-fit quantities |
| `sample/cf_k.json` | CF_k regression coefficients of the two final samples and the bin medians of `log CF` |
| `sample/chi2_gate.json`, `sample/w12_snr.json` | Survey-wise chi-squared thresholds; W1/W2 retention counts |
| `sample/repeat_pairs.parquet`, `sample/ukidss_pairs.parquet` | SDSS–DESI repeat observations; the UKIDSS paired comparison |
| `oii/sequence.parquet`, `oii/sequence.json` | Per-bin [O II] posterior summaries (line fluxes, SFR percentiles) reduced from the MCMC chains |
| `oii/ed2.npz` | Composite spectra, bootstrap errors and 100 posterior draws per bin (Figure 6) |
| `ed1/reference_sed.*` | Model curves and photometry of the example source (Figure 4) |
| `fir/photometry.parquet`, `fir/fits.parquet`, `fir/lir_mc.npz`, `fir/zshift.json` | Stacked nine-band photometry, modified-blackbody fits and their Monte Carlo draws, whole-sample redshift shift |
| `fir/stamps.npz` | Stacked Herschel images (Figure 7) |
| `robustness/agn_templates.parquet`, `robustness/agn_template_envelope.parquet` | FIR refits with alternative AGN dust SEDs: the fixed-template fits and the range of best-fit SFRs over the acceptable torus-library templates (Figure 9) |
| `robustness/*` (other files) | Band-omission refits, alternative sequences, aperture and host-starlight tests, CAT3D-WIND refits |

## Intermediate products

Needed only to rerun `python -m hotdust_clock.export` (and, for the
restartable drivers, the last rows); not needed for the figures and numbers.
They are archived on Zenodo
([doi:10.5281/zenodo.25204353](https://doi.org/10.5281/zenodo.25204353)) as
one directory, `level2/` (42,996 files, 6.7 GB), split into one tar file per
top-level directory (`level2_<dir>.tar`). The three largest are split further
into 256 MB parts (`level2_<dir>.tar.partNN`). `TARBALLS.sha256` checks the
parts and the joined tar files, and `SHA256SUMS` every unpacked file:

```sh
sha256sum -c --ignore-missing TARBALLS.sha256          # the downloaded parts
for n in oii robustness spectra; do cat level2_$n.tar.part* > level2_$n.tar; done
sha256sum -c --ignore-missing TARBALLS.sha256          # the joined tar files
for f in level2_*.tar; do tar -xf "$f"; done
cp SHA256SUMS level2/ && (cd level2 && sha256sum -c --quiet SHA256SUMS)
```

`config/export.example.yaml` and `config/agn_sed.example.yaml` point at this
layout.

| Path in `level2/` | Product | Size | Used by |
|---|---|---|---|
| `tables/parents.parquet` | Parent table | 53 MB | [O II] reference SED |
| `tables/sources.parquet` | Parent table with the quality flags | 64 MB | sample |
| `tables/spectral_coverage_{sdss,desi}_{1..4}.parquet` | Spectral-coverage audits | 9 MB | sample |
| `tables/ukidss_pairs.parquet` | UKIDSS paired comparison | 0.1 MB | sample |
| `photometry/{long,sources}.parquet` | Optical and WISE W1/W2 photometry (long format) and per-source summary | 111 MB | sample (W1/W2 availability) |
| `sed_photometry/long.parquet` | SED input photometry (long format) | 105 MB | sample (W3/W4 constraint types), [O II] reference SED, host-starlight and CAT3D refits |
| `sed_fits/fits.parquet` | SED fit table | 99 MB | sample, [O II] reference SED, CAT3D refits |
| `spectra/{sdss,desi}/specm.npy`, `specm_ids.parquet` | Rest-frame spectra on the common grid | 2.2 GB | sample (coverage) |
| `oii/specm.npy`, `specm_ids.parquet`, `bins.parquet` | [O II] bin spectra cube and bins | 2.1 GB | [O II] composites |
| `oii/median_composites_bin{0..9}.npy` | [O II] bootstrap composites | 200 MB | Figure 6 errors |
| `oii/mcmc_bin{0..9}.npy` | [O II] MCMC chains (10 bins x 1,000 bootstraps) | 1.8 GB | [O II] sequence |
| `fir/`, `wise/` | FIR and WISE stacking products (photometry, member tables, main-sample images) | 9 MB | FIR |
| `robustness/aperture/` | Matched-sample membership and bootstrap line strengths | 4 MB | aperture test |
| `robustness/host_refits.parquet` | Host-starlight injection refits | 34 MB | host-starlight test |
| `robustness/alternative_sequences/` | Per-bin tables of the three alternative sequences | 0.02 MB | alternative sequences |
| `robustness/cat3d/` | CAT3D-WIND refit checkpoints | 86 MB | CAT3D comparison |
| `robustness/agn_templates/` | `fits.csv`, `references.csv`, `envelope.csv` and the per-chunk library fits (`chunks/`, `refits/`) of `hotdust_clock.robustness.agn_sed_fits`; `fits.csv` holds the production fits, whose Monte Carlo intervals a rerun reproduces to 3.4% (`docs/pipeline.md`) | 298 MB | Figure 9 |

The CAT3D-WIND template grid, the CLUMPY and SKIRTOR libraries, the
Mullaney et al. (2011) and Symeonidis et al. (2016) SEDs and the BC03 stellar
template are third-party products and are not redistributed; `docs/pipeline.md` describes how to obtain them.
Public survey data (SDSS DR16Q, DESI DR1, WISE/unWISE, Legacy Surveys DR9,
UKIDSS, H-ATLAS) are not redistributed either.

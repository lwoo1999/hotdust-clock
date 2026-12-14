# hotdust-clock

Reproduction code for *A hot-dust clock reveals host-galaxy evolution driven
by quasar feedback* (Wu et al., ApJ Letters, accepted). Figure and appendix
numbers below follow the published version.

The package reproduces the analysis at two levels:

1. **Figures and numbers from the derived products.** One command rebuilds
   Figures 1–11 and the quantitative results of the paper from
   `data/derived/` (8 MB, shipped with the code). It takes a few seconds on a
   laptop.
2. **Derived products from the public data.** The code that produced the
   derived products from the public surveys, with a step-by-step description
   in [`docs/pipeline.md`](docs/pipeline.md). This level needs the public
   survey data and cluster-scale computing; it is documented for inspection
   rather than for routine rerunning.

## System requirements

- Python 3.11 or later; tested on Linux (Python 3.11) and macOS (Python 3.13).
- Dependencies (installed automatically): numpy, scipy, astropy, matplotlib,
  pandas, pyarrow, emcee, pyyaml, and `qsokit` 0.4.1, our general-purpose
  quasar photometry, SED and spectral-fitting library.
- Optional: a LaTeX installation with the `mathpazo` package, to typeset the
  figure text as in the paper (`--tex`). Without it, use `--no-tex`; the data
  shown are identical.
- No special hardware. Level 1 needs under 1 GB of memory.

## Installation

With [uv](https://docs.astral.sh/uv/) (a plain `python -m venv` and `pip`
work the same way):

```sh
uv venv .venv
uv pip install --python .venv -e ".[dev]"
```

`qsokit` 0.4.1 is installed from its
[repository](https://github.com/lwoo1999/qsokit) automatically. Installation
takes about a minute.

## Level 1: figures and numbers

```sh
cp config/paths.example.yaml config/paths.yaml
.venv/bin/python -m hotdust_clock.reproduce \
    --paths config/paths.yaml --config config/paper.yaml --tex   # or --no-tex
```

The command checks every derived file against the sha256 checksums in
`data/derived/MANIFEST.json`, then writes:

| Output | Content |
|---|---|
| `build/figures/fig1.pdf` … `fig11.pdf` | Figures 1–11, at the printed size |
| `build/numbers.json`, `build/numbers.md` | 114 quantitative results, each with the value printed in the paper where there is one |

`--only fig2 numbers` restricts the run. Expected run time: about 5 s on a
recent laptop. The first run takes one to two minutes longer while matplotlib
(and, with `--tex`, LaTeX) builds its font cache.

[`docs/manuscript_numbers.md`](docs/manuscript_numbers.md) lists every
number with the function that computes it. The tests freeze all of them:

```sh
.venv/bin/python -m pytest
```

### Expected output and exactness

The derived products were computed on Linux with Python 3.11.5, numpy 1.24.3,
scipy 1.15.3 and qsokit 0.4.1. The published figures were drawn in two
environments, and each figure is reproduced pixel for pixel (rasterized at
150 dpi) in the environment it was drawn in:

| Environment | Figures identical to the published ones |
|---|---|
| Linux, Python 3.11.5, numpy 1.24.3, matplotlib 3.7.2, TeX Live 2013 | 2, 3, 5, 6, 7, 10 |
| macOS, Python 3.13, numpy 2.5, matplotlib 3.11.2, TeX Live 2026 | 1, 4, 5, 6, 8, 9, 11 |

Elsewhere, expect agreement in the data rather than in the files:

- the numbers in `build/numbers.json` agree with the reference values to
  about 1e-12 relative (floating-point differences between platforms), which
  the tests check;
- the plotted data (points, error bars, curves) are the same, while the
  figure text may differ by a fraction of a pixel with the matplotlib version
  and the TeX installation, or more when `--no-tex` is used.

## Level 2: from public data to derived products

[`docs/pipeline.md`](docs/pipeline.md) describes each step: the code that runs
it, its inputs and outputs, the public data it needs, and the computing it
took. [`data/README.md`](data/README.md) lists the derived products and the
intermediate products from which they are recomputed; the intermediate
products (6.7 GB) are on Zenodo,
[doi:10.5281/zenodo.25204353](https://doi.org/10.5281/zenodo.25204353):

```sh
cp config/export.example.yaml config/export.yaml   # fill in the paths
.venv/bin/python -m hotdust_clock.export \
    --inputs config/export.yaml --config config/paper.yaml --out data/derived_rebuilt
```

Write to a new directory, as here, rather than over the shipped
`data/derived/`; the two can then be compared file by file through their
`MANIFEST.json`.

All analysis parameters (redshift ranges, luminosity limits, quality cuts,
number of bins, bootstrap sizes, cosmology) are in
[`config/paper.yaml`](config/paper.yaml).

## Layout

| Path | Content |
|---|---|
| `src/hotdust_clock/sample/` | Parent samples, quality flags, photometry assembly, SED fits, selection, covering-factor residuals and binning |
| `src/hotdust_clock/oii/` | Composite spectra, [O II] line fits and star-formation rates |
| `src/hotdust_clock/fir/` | Herschel and WISE stacking, modified-blackbody fits |
| `src/hotdust_clock/robustness/` | Robustness tests (band omission, alternative sequences, aperture, host starlight, alternative torus model, inclination, null tests, energy balance) |
| `src/hotdust_clock/figures/` | One module per figure |
| `src/hotdust_clock/attenuation.py` | Effective attenuation and the comparison with the mass–attenuation relation |
| `src/hotdust_clock/reproduce.py`, `export.py` | Level-1 and level-2 drivers |
| `config/` | Paper parameters and path templates |
| `data/` | Derived products (see `data/README.md`) |
| `tests/` | Tests with frozen expected values |

## Citation

If you use this code or the derived products, please cite the paper
(Wu et al., ApJ Letters, accepted) and the archive of this release on Zenodo,
[doi:10.5281/zenodo.25205070](https://doi.org/10.5281/zenodo.25205070)
(all versions: [doi:10.5281/zenodo.25205069](https://doi.org/10.5281/zenodo.25205069)).
The intermediate products of level 2 are
[doi:10.5281/zenodo.25204353](https://doi.org/10.5281/zenodo.25204353).

## License

The code is released under the MIT License (see [`LICENSE`](LICENSE)). The
derived products in `data/derived/` and the intermediate products on Zenodo
are released under the Creative Commons Attribution 4.0 International License
(CC BY 4.0). The public survey data and the third-party models listed in
`docs/pipeline.md` keep their own terms and are not redistributed here.

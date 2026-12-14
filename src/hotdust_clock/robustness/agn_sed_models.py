"""AGN dust SEDs of the Appendix A.4 test (Figure 9).

Three kinds of SED replace the fiducial AGN template in the fit of the
stacked FIR photometry:

* two empirical intrinsic AGN SEDs, Mullaney et al. (2011, high- and
  low-luminosity) and Symeonidis et al. (2016);
* every template of three torus libraries: CLUMPY (orientation-averaged),
  SKIRTOR and CAT3D-WIND.

All are normalized to rest-frame 6 um in nu L_nu and interpolated in
log-log. The third-party inputs are not redistributed; ``docs/pipeline.md``
lists where to obtain them.
"""

from __future__ import annotations

import json
import re
import tarfile
import zipfile
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

CAT3D_ANGLES = (0, 15, 30, 45, 60, 75, 90)
CLUMPY_AXES = (
    "countCloudsEquatorial",
    "ratioRadii",
    "exponentRadial",
    "widthAngular",
    "depthOpticalCloudV",
)
SKIRTOR_AXES = (
    "opticalDepth9.7",
    "exponentRadial",
    "exponentPolar",
    "angleTorus",
    "ratioRadii",
)
FAMILIES = ("CLUMPY", "SKIRTOR", "CAT3D-WIND")
FAMILY_SIZES = dict(zip(FAMILIES, (124740, 19200, 124740), strict=True))
# Type 1 inclinations (deg) of the two libraries that resolve the viewing angle.
TYPE1_LIMITS = {"SKIRTOR": 40, "CAT3D-WIND": 45}


class Shape:
    """nu L_nu(lambda_rest) of one AGN SED, normalized at 6 um.

    ``short_extrap`` extends the SED below its first wavelength along the
    slope of its first segment (used for the Mullaney et al. SEDs, which
    start at 6 um).
    """

    def __init__(self, wavelength, nu_lnu, label: str, *, short_extrap: bool = False):
        self.wavelength = np.asarray(wavelength, dtype=float)
        if not np.all(np.diff(self.wavelength) > 0):
            raise ValueError(f"{label}: wavelengths must increase")
        luminosity = np.asarray(nu_lnu, dtype=float)
        if not np.all(np.isfinite(luminosity) & (luminosity > 0)):
            raise ValueError(f"{label}: SED must be finite and positive")
        self.logwave = np.log(self.wavelength)
        self.logvLv = np.log(luminosity)
        self.logvLv -= np.interp(np.log(6.0), self.logwave, self.logvLv)
        self.label = label
        self.short_extrap = short_extrap

    def __call__(self, wavelength):
        x = np.log(wavelength)
        if np.any(x > self.logwave[-1] + 1e-10):
            raise ValueError(f"{self.label}: wavelength beyond the SED")
        y = np.interp(x, self.logwave, self.logvLv)
        if self.short_extrap:
            slope = np.diff(self.logvLv[:2])[0] / np.diff(self.logwave[:2])[0]
            y += np.minimum(x - self.logwave[0], 0.0) * slope
        elif np.any(x < self.logwave[0] - 1e-10):
            raise ValueError(f"{self.label}: wavelength below the SED")
        return np.exp(y)


@contextmanager
def extra_templates(shapes: Sequence[Shape]) -> Iterator[list[int]]:
    """Make ``shapes`` available to the ``qsokit`` FIR fit as template indices.

    ``qsokit.fir.mbb`` reads its AGN templates from the list
    ``qsokit.sed.models.dust_models`` by index. The shapes are appended for the
    duration of the block and removed afterwards; the yielded list holds their
    indices.
    """
    from qsokit.sed.models import dust_models

    first = len(dust_models)
    dust_models.extend(shapes)
    try:
        yield list(range(first, first + len(shapes)))
    finally:
        del dust_models[first:]


# --- Mullaney et al. (2011) -------------------------------------------------
#
# The intrinsic AGN SEDs are tabulated at 6-12.6 um (Table 3); the longer
# wavelengths are read from the vector curves of Figure 7 (right panel) in the
# arXiv source and continued to 1000 um with a modified blackbody fitted to the
# curve at >= 65 um.

MULLANEY_COLUMNS = {"high": (2, "0.698 0.133 0.133"), "low": (3, "0.529 0.808 0.922")}


def _vector_curve(eps: str, color: str) -> tuple[np.ndarray, np.ndarray]:
    # IDL EPS: "X Y M" moves, "dX dY R" draws relative lines.
    match = re.search(
        rf"{re.escape(color)} setrgbcolor 9000 (-?\d+) M (.*?) D", eps, re.S
    )
    y0, path = match.groups()
    xy = np.vstack(
        [[9000, int(y0)], np.array(re.findall(r"(-?\d+) (-?\d+) R", path), dtype=float)]
    )
    x, y = np.cumsum(xy, axis=0).T
    # Major ticks of the right panel: 10 and 100 um; 1 and 10 in nu F_nu.
    wave = 10 ** (1 + (x - 10228) / (15762 - 10228))
    lnlum = np.log(10) * (y - 5246) / (8100 - 5246)
    if not (np.all(np.diff(wave) > 0) and 5.99 <= wave[0] <= 6.01):
        raise ValueError("unexpected Figure 7 vector path")
    return wave, lnlum


def _mullaney_spectrum(table: np.ndarray, eps: str, column: int, color: str):
    wave, lnlum = _vector_curve(eps, color)
    first_lnlum = np.log(table[:, column] / table[:, 0])
    # Match the curve to the tabulated normalization where they overlap.
    shift = np.mean(first_lnlum - np.interp(np.log(table[:, 0]), np.log(wave), lnlum))
    lnlum += shift
    check = (
        np.exp(np.interp(np.log(table[:, 0]), np.log(wave), lnlum) - first_lnlum) - 1
    )
    if np.max(np.abs(check)) >= 0.08:
        raise ValueError("Figure 7 curve does not match Table 3")

    def log_tail(params, x):
        temp, beta, amp = params
        return (
            amp - (beta + 4) * np.log(x / 100) - np.log(np.expm1(14387.77 / (x * temp)))
        )

    fit = wave >= 65
    solved = least_squares(
        lambda p: log_tail(p, wave[fit]) - lnlum[fit],
        [50, 1.5, 0],
        bounds=([15, 0, -20], [200, 4, 20]),
    )
    extended = np.geomspace(wave[-1], 1000, 180)[1:]
    tail = log_tail(solved.x, extended) + lnlum[-1] - log_tail(solved.x, wave[-1])
    select = wave > table[-1, 0]
    spectrum = np.c_[
        np.r_[table[:, 0], wave[select], extended],
        np.exp(np.r_[first_lnlum, lnlum[select], tail]),
    ]
    meta = {
        "vector_max_um": float(wave[-1]),
        "tail_td": float(solved.x[0]),
        "tail_beta": float(solved.x[1]),
        "max_overlap_frac": float(np.max(np.abs(check))),
        "tail_log_rms": float(np.sqrt(np.mean(solved.fun**2))),
    }
    return spectrum, meta


def mullaney2011(arxiv_source: Path) -> dict[str, tuple[np.ndarray, dict]]:
    """High- and low-luminosity SEDs from the arXiv source of Mullaney et al.

    ``arxiv_source`` is the source tarball of arXiv:1102.1425. Returns, per
    luminosity, an ``(n, 2)`` array of rest wavelength (um) and relative
    nu F_nu, and a record of the reconstruction.
    """
    with tarfile.open(arxiv_source, "r:*") as source:
        latex = source.extractfile("table3.tex").read().decode()
        eps = source.extractfile("figure7.eps").read().decode("latin-1")
    table = np.array(
        re.findall(
            r"^\s*(\d+\.\d+)\s*&\s*([\d.]+)\s*&\s*([\d.]+)\s*&\s*([\d.]+)", latex, re.M
        ),
        dtype=float,
    )
    if len(table) != 14 or table[0, 0] != 6 or table[-1, 0] != 12.6:
        raise ValueError("unexpected Table 3")
    return {
        side: _mullaney_spectrum(table, eps, column, color)
        for side, (column, color) in MULLANEY_COLUMNS.items()
    }


def mullaney_shape(spectrum: np.ndarray, side: str) -> Shape:
    return Shape(
        spectrum[:, 0],
        spectrum[:, 1],
        f"Mullaney 2011 Table 3 + Figure 7 {side} Lx",
        short_extrap=True,
    )


# --- Symeonidis et al. (2016) -----------------------------------------------


def symeonidis2016(supplement: Path) -> np.ndarray:
    """Table D1 of Symeonidis et al. (2016): rest wavelength (um), log nu L_nu.

    ``supplement`` is the zip file of the online supplementary material
    (``table2.txt``, the LaTeX rows of Table D1). The mean SED is used.
    """
    with zipfile.ZipFile(supplement) as archive:
        text = archive.read("table2.txt").decode()
    rows = re.findall(r"^\s*([\d.]+)\s*&\s*([\d.]+)\s*&", text, re.M)
    table = np.array(rows, dtype=float)
    if len(table) < 100 or not np.all(np.diff(table[:, 0]) > 0):
        raise ValueError("unexpected Table D1")
    return table


def symeonidis_shape(table: np.ndarray) -> Shape:
    return Shape(table[:, 0], 10 ** table[:, 1], "Symeonidis 2016 Table D1")


# --- Torus libraries ----------------------------------------------------------


def read_libraries(clumpy: Path, skirtor: Path, cat3d_cache: Path) -> dict[str, dict]:
    """The three torus libraries as log nu L_nu normalized at 6 um.

    ``clumpy`` and ``skirtor`` are the ``complete.hdf5`` files of the two
    library releases (``docs/pipeline.md``); ``cat3d_cache`` is the cache built
    by ``hotdust_clock.robustness.cat3d.create_grid_cache``. Each library has
    ``wave`` (um) and ``log`` (n_templates, n_wave); SKIRTOR and CAT3D-WIND
    templates run over inclination fastest.
    """
    import h5py

    libraries = {}
    for family, path, dataset in (
        ("CLUMPY", clumpy, "emissionDustMean"),
        ("SKIRTOR", skirtor, "emissionDust"),
    ):
        with h5py.File(path) as grid:
            wave = grid["wavelength"][:]
            keep = (wave >= 0.8) & (wave <= 600)
            shape = grid[dataset][:][..., keep]
            if not np.all(np.isfinite(shape) & (shape > 0)):
                raise ValueError(f"{family}: non-positive SEDs")
            lib = dict(wave=wave[keep], log=np.log(shape.reshape(-1, shape.shape[-1])))
            if family == "CLUMPY":
                lib.update(
                    dims=shape.shape[:-1], axes=[grid[k][:] for k in CLUMPY_AXES]
                )
            else:
                lib.update(
                    angles=grid["inclination"][:],
                    axes=[grid[k][:] for k in SKIRTOR_AXES],
                )
            libraries[family] = lib
    with np.load(cat3d_cache, allow_pickle=False) as grid:
        logs = grid["log_shapes"].astype(np.float64)
        if not np.all(np.isfinite(logs)):
            raise ValueError("CAT3D-WIND: non-finite SEDs")
        libraries["CAT3D-WIND"] = dict(
            wave=grid["wave_um"],
            log=logs.reshape(-1, logs.shape[-1]),
            angles=np.array(CAT3D_ANGLES),
            filenames=grid["filenames"],
        )
    sizes = {f: len(libraries[f]["log"]) for f in FAMILIES}
    if sizes != FAMILY_SIZES:
        raise ValueError(f"unexpected library sizes {sizes}")
    for lib in libraries.values():
        wave = np.log(lib["wave"])
        at = np.searchsorted(wave, np.log(6.0))
        frac = (np.log(6.0) - wave[at - 1]) / (wave[at] - wave[at - 1])
        logs = lib["log"]
        logs -= ((1 - frac) * logs[:, at - 1] + frac * logs[:, at])[:, None]
    return libraries


def identify(family: str, index: int, lib: dict) -> dict:
    """Parameters and inclination of template ``index`` of a library."""
    if family == "CLUMPY":
        coordinates = np.unravel_index(index, lib["dims"])
        return dict(
            index=index,
            inclination=None,
            parameters={
                k: float(axis[j])
                for k, axis, j in zip(
                    CLUMPY_AXES, lib["axes"], coordinates, strict=True
                )
            },
        )
    model, angle = divmod(index, len(lib["angles"]))
    if family == "SKIRTOR":
        pars = {
            k: float(axis[model])
            for k, axis in zip(SKIRTOR_AXES, lib["axes"], strict=True)
        }
    else:
        pars = {"filename": str(lib["filenames"][model])}
    return dict(
        index=index,
        model_index=model,
        inclination=float(lib["angles"][angle]),
        parameters=pars,
    )


def groups(family: str, inclination: float | None) -> tuple[str, ...]:
    """Template groups a library template belongs to."""
    if family == "CLUMPY":
        return ("CLUMPY", "combined type 1", "combined all")
    out = (f"{family} all", "combined all")
    if inclination <= TYPE1_LIMITS[family]:
        out += (f"{family} type 1", "combined type 1")
    return out


def write_template_table(
    path: Path, spectrum: np.ndarray, meta: dict | None = None
) -> None:
    """Save a reconstructed SED (and its record) as CSV."""
    np.savetxt(path, spectrum, delimiter=",", header="rest_um,nuFnu_relative")
    if meta is not None:
        path.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")

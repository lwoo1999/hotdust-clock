"""Refits of the stacked FIR photometry with alternative AGN dust SEDs.

These are the level-2 computations behind Figure 9 and Appendix A.4. They
read the same stacking products as the fiducial FIR fits (campaign
``main8``) and write the two tables that ``hotdust_clock.robustness.
agn_templates.export`` turns into derived products:

``fits.csv``
    Fits of all nine bands with the fiducial template, the Mullaney et al.
    (2011) high- and low-luminosity SEDs and the Symeonidis et al. (2016)
    SED, each with a Monte Carlo interval
    (``python -m hotdust_clock.robustness.agn_sed_fits fixed``).

``envelope.csv``
    The range of best-fit SFRs among the acceptable templates of the CLUMPY,
    SKIRTOR and CAT3D-WIND libraries, fitted bin by bin to W3-500 um. A
    template is acceptable when chi2 <= chi2_ref + k s^2, where chi2_ref is
    the better of the two Mullaney SEDs on the same seven bands and
    s^2 = chi2_ref / 4 (``reference``, ``library``, ``refine`` and
    ``envelope``).

The library fits use an exact implementation of the estimator-B forward model
(the median over the members of each band of the per-member model, divided by
the bolometric-flux weight) with an analytic Jacobian, checked against
``qsokit.fir.mbb``; templates whose chi2 lies near either acceptance
threshold are refitted from several starts.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose
from qsokit.constants import KAPPA_850
from qsokit.fir import mbb as qmbb
from qsokit.parallel import capture_cpu_affinity, limit_blas_threads
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares

from hotdust_clock.config import Config, load_config
from hotdust_clock.fir.mbb import BinInputs, bin_inputs, fit_bin
from hotdust_clock.fir.sequence import SFR_PER_LSUN
from hotdust_clock.robustness import agn_sed_models as models

CAMPAIGN = "main8"
FIXED = ("Roseboom 0", "Mullaney high Lx", "Mullaney low Lx", "Symeonidis 2016")
REFERENCES = ("Mullaney high Lx", "Mullaney low Lx")
SEVEN_BANDS = ("W1", "W2")  # masked for the library fits (W3 to 500 um)
BANDS = 7
CUTS = (4, 9)
CHUNK = 256
BOUNDS = np.asarray(qmbb._FIT_BOUNDS, dtype=float)
DEFAULT = np.array(qmbb._FIT_P0, dtype=float)
AUDIT_STARTS = (DEFAULT, [15, 9.5, 45], [45, 7, 46], [58, 6, 44])
LN10 = np.log(10.0)


# --- Inputs -------------------------------------------------------------------


def load_bins(run: Path, cfg: Config, *, mask_bands=()) -> list[BinInputs]:
    """Fit inputs of every ``main8`` bin from the FIR stacking products."""
    from hotdust_clock.fir.derived import _Recorder, campaign_inputs

    bundle = campaign_inputs(Path(run), CAMPAIGN, cfg, _Recorder(Path(run)))
    return [
        bin_inputs(
            bundle["phot"],
            bundle["wise"][b],
            bundle["samples"][b],
            b,
            cosmo=cfg.cosmology("cosmology.mbb"),
            estimator=cfg.get("fir.estimator"),
            mask_bands=mask_bands,
        )
        for b in range(len(bundle["wise"]))
    ]


def load_templates(inputs: Config) -> dict[str, models.Shape]:
    """The empirical SEDs, keyed by the names used in ``fits.csv``."""
    mullaney = models.mullaney2011(Path(inputs.get("mullaney_arxiv_source")))
    table = models.symeonidis2016(Path(inputs.get("symeonidis_supplement")))
    return {
        "Mullaney high Lx": models.mullaney_shape(mullaney["high"][0], "high"),
        "Mullaney low Lx": models.mullaney_shape(mullaney["low"][0], "low"),
        "Symeonidis 2016": models.symeonidis_shape(table),
    }


def _fit_kwargs(cfg: Config, n_mc: int) -> dict:
    return {
        "beta": cfg.get("fir.mbb.beta"),
        "n_mc": int(n_mc),
        "cosmo": cfg.cosmology("cosmology.mbb"),
        "seed": cfg.get("fir.mbb.seed"),
        "estimator": cfg.get("fir.estimator"),
    }


def _record(b: int, variant: str, fit: dict) -> dict:
    lo, hi = fit["LIR_err"]
    return dict(
        bin=b,
        variant=variant,
        sfr=fit["LIR"] * SFR_PER_LSUN,
        sfr_err_lo=float(lo * SFR_PER_LSUN) if np.isfinite(lo) else None,
        sfr_err_hi=float(hi * SFR_PER_LSUN) if np.isfinite(hi) else None,
        chi2=float(fit["chi2"]),
        dof=int(fit["dof"]),
        Td=float(fit["Td"]),
        logMd=float(fit["logMd"]),
        log10_A_agn=float(fit["log10_A_agn"]),
        n_mc=len(fit["mc"]),
    )


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as dest:
        writer = csv.DictWriter(dest, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


# --- Fixed templates ------------------------------------------------------------


def fixed_fits(
    bins: list[BinInputs], shapes: dict, cfg: Config, *, n_mc: int
) -> list[dict]:
    """Nine-band fits with the fiducial and the empirical AGN SEDs."""
    rows = []
    fiducial = cfg.get("fir.mbb.agn_template")
    names = [name for name in FIXED if name != "Roseboom 0"]
    with models.extra_templates([shapes[name] for name in names]) as indices:
        index = {"Roseboom 0": fiducial, **dict(zip(names, indices, strict=True))}
        for b, inputs in enumerate(bins):
            for name in FIXED:
                fit = fit_bin(
                    inputs, template_idx=index[name], **_fit_kwargs(cfg, n_mc)
                )
                rows.append(_record(b, name, fit))
    return rows


def reference_fits(bins7: list[BinInputs], shapes: dict, cfg: Config) -> list[dict]:
    """Seven-band chi2 of the two Mullaney SEDs, and the acceptance thresholds."""
    rows = []
    with models.extra_templates([shapes[name] for name in REFERENCES]) as indices:
        for b, inputs in enumerate(bins7):
            chi2 = {}
            for name, idx in zip(REFERENCES, indices, strict=True):
                chi2[name] = float(
                    fit_bin(inputs, template_idx=idx, **_fit_kwargs(cfg, 0))["chi2"]
                )
            best = min(chi2, key=chi2.get)
            s2 = chi2[best] / (BANDS - 3)
            rows.append(
                dict(
                    bin=b,
                    bands=BANDS,
                    reference=best,
                    chi2_ref=chi2[best],
                    s=float(np.sqrt(s2)),
                    **{f"ceiling_{k}": chi2[best] + k * s2 for k in CUTS},
                )
            )
    return rows


def read_references(path: Path) -> dict[int, dict]:
    out = {}
    with Path(path).open(newline="") as source:
        for row in csv.DictReader(source):
            out[int(row["bin"])] = {k: float(row[f"ceiling_{k}"]) for k in CUTS}
    return out


# --- Exact estimator-B model ------------------------------------------------------


def bin_arrays(inputs: BinInputs, *, beta: float, cosmo):
    """Per-member model coefficients of one bin, scaled by the band errors.

    Returns ``(sizes, xs, cs, agn, lam_rest)`` concatenated over the nine
    bands (``sizes`` holds the band offsets) and the observed fluxes in units
    of their errors. For member ``j`` of band ``i`` the model is
    ``median_j(M_d cs_j / expm1(xs_j / T_d) + A agn_j shape(lam_rest_j))``.
    """
    flux, err, zs, wbol = inputs.flux, inputs.err, inputs.samples, inputs.w_bol
    dl = qmbb.distances_m(zs, np.ones(len(flux), dtype=bool), cosmo=cosmo)
    sizes, xs, cs, agns, lamrest = [0], [], [], [], []
    for lam, z, d, weights, sigma in zip(
        qmbb.ALL_BANDS_9, zs, dl, wbol, err, strict=True
    ):
        z = np.asarray(z, dtype=float)
        weights = np.asarray(weights, dtype=float)
        keep = np.isfinite(weights) & (weights > 0)
        scale = np.median(weights[keep]) / sigma
        freq = (qmbb.C / (lam * 1e-6)) * (1 + z)
        cold = (
            (1 + z)
            * qmbb.MSUN
            * KAPPA_850
            * (freq / qmbb.NU0) ** beta
            * (2 * qmbb.H * freq**3 / qmbb.C**2)
            * 1e29
            / d**2
        )
        nucleus = 1e45 * lam * 1e4 * qmbb._FLAMBDA_TO_MJY / (4 * np.pi * (100 * d) ** 2)
        xs.extend((qmbb.H * freq / qmbb.KB)[keep])
        cs.extend((scale * cold / weights)[keep])
        agns.extend((scale * nucleus / weights)[keep])
        lamrest.extend((lam / (1 + z))[keep])
        sizes.append(len(xs))
    return tuple(map(np.asarray, (sizes, xs, cs, agns, lamrest))), flux / err


def _njit(func):
    from numba import njit

    return njit(func)


def _middle(values, order, count):
    """Median indices by selection, keeping value-index pairs for the Jacobian."""
    k = count // 2
    low, high = 0, count - 1
    while low < high:
        pivot = values[(low + high) // 2]
        i, j = low, high
        while i <= j:
            while values[i] < pivot:
                i += 1
            while values[j] > pivot:
                j -= 1
            if i <= j:
                values[i], values[j] = values[j], values[i]
                order[i], order[j] = order[j], order[i]
                i += 1
                j -= 1
        if k <= j:
            high = j
        elif k >= i:
            low = i
        else:
            break
    if count % 2:
        return order[k], order[k]
    other = 0
    for j in range(1, k):
        if values[j] > values[other]:
            other = j
    return order[k], order[other]


def _exact(sizes, xs, cs, agn, obs, start, p):
    """Residuals in units of the errors and their analytic Jacobian."""
    td, md, amp = p[0], 10.0 ** p[1], 10.0 ** (p[2] - 45)
    n = len(obs) - start
    r = np.empty(n)
    jac = np.empty((n, 3))
    max_members = np.max(np.diff(sizes))
    work = np.empty(max_members)
    order = np.empty(max_members, dtype=np.int64)
    for band in range(start, len(obs)):
        lo, hi = sizes[band], sizes[band + 1]
        for j in range(lo, hi):
            work[j - lo] = md * cs[j] / np.expm1(xs[j] / td) + amp * agn[j]
            order[j - lo] = j
        a, b = middle(work, order, hi - lo)
        cold, torus, deriv = 0.0, 0.0, 0.0
        for j in (a, b):
            x = xs[j] / td
            value = md * cs[j] / np.expm1(x)
            cold += value
            torus += amp * agn[j]
            deriv += value * x / (td * -np.expm1(-x))
        k = band - start
        r[k] = 0.5 * (cold + torus) - obs[band]
        jac[k, 0] = 0.5 * deriv
        jac[k, 1] = 0.5 * LN10 * cold
        jac[k, 2] = 0.5 * LN10 * torus
    return r, jac


middle = None
exact = None


def compile_model() -> None:
    """Compile the exact model with numba (once per process)."""
    global middle, exact
    if exact is None:
        middle = _njit(_middle)
        exact = _njit(_exact)


class Residual:
    def __init__(self, arrays, agn, obs, bands):
        self.args = (*arrays[:3], agn, obs, 9 - bands)
        self.last = None
        self.calls = 0

    def evaluate(self, p):
        if self.last is None or not np.array_equal(p, self.last):
            self.r, self.jac = exact(*self.args, p)
            self.last = p.copy()
            self.calls += 1
        return self.r, self.jac

    def fun(self, p):
        return self.evaluate(p)[0]

    def derivative(self, p):
        return self.evaluate(p)[1]

    def chi(self, p):
        r = self.fun(p)
        return float(r @ r)


def fit_model(residual: Residual, starts, tolerance: float):
    best = None
    for start in starts:
        result = least_squares(
            residual.fun,
            start,
            jac=residual.derivative,
            bounds=BOUNDS,
            ftol=tolerance,
            xtol=tolerance,
            gtol=tolerance,
            max_nfev=200,
        )
        if best is None or result.cost < best.cost:
            best = result
    if not np.isfinite(best.cost):
        raise RuntimeError(f"non-finite fit: {best}")
    return best


def make_starts(agn_median, obs, bands):
    stop = 4
    start = 9 - bands
    amps = np.maximum(obs[start:stop], 0.1) / agn_median[start:stop]
    amp = np.clip(45 + np.log10(np.min(amps)), 38.01, 47.99)
    return np.array([25.0, 8.5, amp])


def check_forward(
    inputs: BinInputs, arrays, obs, lib: dict, index: int, *, beta, cosmo
):
    """The exact model agrees with ``qsokit``'s estimator-B forward model."""
    sizes, _, _, coeff, rest = arrays
    shape = models.Shape(lib["wave"], np.exp(lib["log"][index]), "forward-model check")
    nuclear = coeff * shape(rest)
    dl = qmbb.distances_m(inputs.samples, np.ones(9, dtype=bool), cosmo=cosmo)
    with models.extra_templates([shape]) as (idx,):
        original = qmbb._bind_model(
            inputs.samples,
            dl,
            [d * 100 for d in dl],
            inputs.weights,
            beta,
            idx,
            "B",
            inputs.w_bol,
        )
        for p in (DEFAULT, [45, 8, 46], [15, 7, 43]):
            r, _ = exact(*arrays[:3], nuclear, obs, 0, np.asarray(p, dtype=float))
            assert_allclose(
                r + obs, original(np.arange(9), *p) / inputs.err, rtol=3e-13, atol=1e-13
            )


# --- Library fits -----------------------------------------------------------------

# Set in the parent before the pool forks.
BINS: dict = {}
LIBRARIES: dict = {}
REFS: dict = {}
SFR_CONTEXT: dict = {}


def sfr(p) -> float:
    return float(qmbb.luminosities(p[0], p[1], SFR_CONTEXT["beta"])[0] * SFR_PER_LSUN)


def _log_lir_spline(beta: float) -> CubicSpline:
    temperatures = np.linspace(10, 60, 1001)
    return CubicSpline(temperatures, [np.log10(sfr((t, 0))) for t in temperatures])


def _worker_start(mask) -> None:
    limit_blas_threads(1, allowed_cpus=mask)


def fit_chunk(unit):
    """Best fits of one chunk of a library in one bin (seven bands)."""
    bin_id, family, lo, hi = unit
    arrays, obs = BINS[bin_id]
    ref = REFS[bin_id]
    lib = LIBRARIES[family]
    sizes, _, _, agn_coeff, rest = arrays
    wave = np.log(lib["wave"])
    rest = np.log(rest)
    up = np.searchsorted(wave, rest)
    if np.min(up) <= 0 or np.max(up) >= len(wave):
        raise ValueError(f"{family}: member wavelengths outside the library grid")
    frac = (rest - wave[up - 1]) / (wave[up] - wave[up - 1])
    spectra = lib["log"]
    started = time.monotonic()
    output = dict(rows=[], audit=[], n_fits=0, n_retried=0, n_calls=0)
    rng = np.random.default_rng(
        20261202 + bin_id * 1000000 + lo + models.FAMILIES.index(family) * 200000
    )
    selection = np.arange(lo, hi)
    audit_idx = int(rng.choice(selection))
    for index in selection:
        values = spectra[index]
        agn = agn_coeff * np.exp(values[up - 1] * (1 - frac) + values[up] * frac)
        medians = np.array(
            [
                np.median(agn[left:right])
                for left, right in zip(sizes[:-1], sizes[1:], strict=True)
            ]
        )
        residual = Residual(arrays, agn, obs, BANDS)
        initial = make_starts(medians, obs, BANDS)
        solved = fit_model(residual, [initial], 2e-7)
        if not solved.success or 2 * solved.cost < ref[9] + max(3.0, 0.1 * ref[9]):
            solved = fit_model(
                residual, (solved.x, DEFAULT, [45, 7.5, initial[2]]), 5e-10
            )
            output["n_retried"] += 1
        if index == audit_idx:
            alternative = fit_model(residual, AUDIT_STARTS, 5e-10)
            before, after = 2 * solved.cost, 2 * alternative.cost
            output["audit"].append(
                dict(
                    index=int(index),
                    chi2=before,
                    audit_chi2=after,
                    changes_acceptance=[k for k in CUTS if after <= ref[k] < before],
                )
            )
            if after < before:
                solved = alternative
        output["rows"].append(
            dict(
                index=int(index),
                chi2=float(2 * solved.cost),
                p=list(solved.x),
                success=bool(solved.success),
            )
        )
        output["n_fits"] += 1
        output["n_calls"] += residual.calls
    output["seconds"] = time.monotonic() - started
    return unit, output


def refine_chunk(unit):
    """Refit, from several starts, the templates near an acceptance threshold."""
    bin_id, family, path = unit
    arrays, obs = BINS[bin_id]
    ref = REFS[bin_id]
    lib = LIBRARIES[family]
    rest = np.log(arrays[4])
    wave = np.log(lib["wave"])
    log_lir = SFR_CONTEXT["log_lir"]
    payload = json.loads(Path(path).read_text())
    old_audits = {r["index"] for r in payload["audit"]}
    others = sorted({row["index"] for row in payload["rows"]} - old_audits)
    holdout = -1
    if others:
        rng = np.random.default_rng(
            20261203
            + bin_id * 1000000
            + others[0]
            + models.FAMILIES.index(family) * 200000
        )
        holdout = int(rng.choice(others))
    changes, tested, audited, switched = [], 0, 0, 0
    for row in payload["rows"]:
        index, before = row["index"], row["chi2"]
        near = any(0 < before - ref[k] <= max(3.0, 0.2 * ref[k]) for k in CUTS)
        audit_only = index == holdout and not near
        if not (near or audit_only or not row["success"]):
            continue
        tested += near
        audited += audit_only
        nuclear = arrays[3] * np.exp(np.interp(rest, wave, lib["log"][index]))
        residual = Residual(arrays, nuclear, obs, BANDS)
        p = np.array(row["p"])
        seeds = [p, *AUDIT_STARTS]
        for t in (12, 20, 37, 56):
            seed = p.copy()
            seed[0] = t
            seed[1] = np.clip(p[1] + log_lir(p[0]) - log_lir(t), *BOUNDS[:, 1])
            seeds.append(seed)
        fit = fit_model(residual, seeds, 5e-10)
        after = float(2 * fit.cost)
        newly_accepted = [k for k in CUTS if after <= ref[k] < before]
        if before - after <= 1e-5 and not newly_accepted:
            continue
        switched += bool(newly_accepted)
        changes.append(
            dict(index=index, chi2=after, p=list(fit.x), success=bool(fit.success))
        )
    return unit, dict(
        changes=changes, tested=tested, audited=audited, switched=switched
    )


def _run_pool(work, func, outdir: Path, name, workers: int) -> None:
    allowed = capture_cpu_affinity()
    limit_blas_threads(1, allowed_cpus=allowed)
    outdir.mkdir(parents=True, exist_ok=True)
    todo = [unit for unit in work if not (outdir / name(unit)).exists()]
    started = time.monotonic()

    def save(results):
        for i, (unit, output) in enumerate(results, 1):
            target = outdir / name(unit)
            tmp = target.with_suffix(".tmp")
            tmp.write_text(
                json.dumps(output, allow_nan=False, separators=(",", ":")) + "\n"
            )
            tmp.rename(target)
            if i % 100 == 0 or i == len(todo):
                print(
                    f"units={i}/{len(todo)} seconds={time.monotonic() - started:.1f}",
                    flush=True,
                )

    if workers == 1:
        save(map(func, todo))
        return
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=get_context("fork"),
        initializer=_worker_start,
        initargs=(allowed,),
    ) as pool:
        futures = [pool.submit(func, unit) for unit in todo]
        save(future.result() for future in as_completed(futures))


def _chunk_name(unit) -> str:
    b, family, lo, _ = unit
    return f"bin{b}_{family}_{lo:06}.json"


def _setup(inputs: Config, cfg: Config, bins: list[int]) -> None:
    """Libraries, references and per-bin arrays shared with the workers."""
    compile_model()
    beta, cosmo = cfg.get("fir.mbb.beta"), cfg.cosmology("cosmology.mbb")
    SFR_CONTEXT["beta"] = beta
    SFR_CONTEXT["log_lir"] = _log_lir_spline(beta)
    LIBRARIES.update(
        models.read_libraries(
            Path(inputs.get("clumpy")),
            Path(inputs.get("skirtor")),
            Path(inputs.get("cat3d_cache")),
        )
    )
    REFS.update(read_references(Path(inputs.get("output")) / "references.csv"))
    all_bins = load_bins(Path(inputs.get("run")), cfg)
    for b in bins:
        arrays, obs = bin_arrays(all_bins[b], beta=beta, cosmo=cosmo)
        for lib in LIBRARIES.values():
            for i in (0, len(lib["log"]) // 2, len(lib["log"]) - 1):
                check_forward(all_bins[b], arrays, obs, lib, i, beta=beta, cosmo=cosmo)
        BINS[b] = arrays, obs


def library(inputs: Config, cfg: Config, bins: list[int], workers: int) -> None:
    _setup(inputs, cfg, bins)
    units = [
        (b, family, lo, min(lo + CHUNK, models.FAMILY_SIZES[family]))
        for b in bins
        for family in models.FAMILIES
        for lo in range(0, models.FAMILY_SIZES[family], CHUNK)
    ]
    out = Path(inputs.get("output")) / "chunks"
    _run_pool(units, fit_chunk, out, _chunk_name, workers)


def refine(inputs: Config, cfg: Config, bins: list[int], workers: int) -> None:
    _setup(inputs, cfg, bins)
    chunks = Path(inputs.get("output")) / "chunks"
    work = [
        (b, family, str(path))
        for b in bins
        for family in models.FAMILIES
        for path in sorted(chunks.glob(f"bin{b}_{family}_*.json"))
    ]
    out = Path(inputs.get("output")) / "refits"
    _run_pool(work, refine_chunk, out, lambda unit: Path(unit[2]).name, workers)


def envelope(inputs: Config, cfg: Config, bins: list[int]) -> list[dict]:
    """Accepted templates and the range of their best-fit SFRs, per group."""
    SFR_CONTEXT["beta"] = cfg.get("fir.mbb.beta")
    out = Path(inputs.get("output"))
    refs = read_references(out / "references.csv")
    libs = models.read_libraries(
        Path(inputs.get("clumpy")),
        Path(inputs.get("skirtor")),
        Path(inputs.get("cat3d_cache")),
    )
    stats = defaultdict(lambda: dict(evaluated=0, accepted=0, lo=np.inf, hi=-np.inf))
    for b in bins:
        for family in models.FAMILIES:
            seen = set()
            for path in sorted((out / "chunks").glob(f"bin{b}_{family}_*.json")):
                payload = json.loads(path.read_text())
                refits = json.loads((out / "refits" / path.name).read_text())
                updated = {row["index"]: row for row in refits["changes"]}
                for row in payload["rows"]:
                    row = updated.get(row["index"], row)
                    if row["index"] in seen:
                        raise ValueError(f"duplicated template {family}:{row['index']}")
                    seen.add(row["index"])
                    inclination = models.identify(family, row["index"], libs[family])[
                        "inclination"
                    ]
                    value = sfr(row["p"])
                    for cut in CUTS:
                        for group in models.groups(family, inclination):
                            s = stats[b, group, cut]
                            s["evaluated"] += 1
                            if row["chi2"] <= refs[b][cut]:
                                s["accepted"] += 1
                                s["lo"] = min(s["lo"], value)
                                s["hi"] = max(s["hi"], value)
            if seen != set(range(models.FAMILY_SIZES[family])):
                raise ValueError(f"bin {b} {family}: {len(seen)} templates fitted")
    rows = []
    for (b, group, cut), s in sorted(stats.items()):
        rows.append(
            dict(
                bin=b,
                bands=BANDS,
                group=group,
                cut=cut,
                evaluated=s["evaluated"],
                accepted=s["accepted"],
                nominal_min_sfr=s["lo"] if s["accepted"] else None,
                nominal_max_sfr=s["hi"] if s["accepted"] else None,
            )
        )
    return rows


# --- Command line -----------------------------------------------------------------


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "step", choices=("fixed", "reference", "library", "refine", "envelope")
    )
    parser.add_argument(
        "--inputs", type=Path, required=True, help="YAML of input paths"
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--bins", type=int, nargs="+", default=list(range(8)))
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--n-mc", type=int, default=300)
    args = parser.parse_args(argv)
    inputs = load_config(args.inputs)
    cfg = load_config(args.config)
    out = Path(inputs.get("output"))
    run = Path(inputs.get("run"))
    if args.step == "fixed":
        rows = fixed_fits(
            load_bins(run, cfg), load_templates(inputs), cfg, n_mc=args.n_mc
        )
        _write_csv(out / "fits.csv", rows)
    elif args.step == "reference":
        bins7 = load_bins(run, cfg, mask_bands=SEVEN_BANDS)
        _write_csv(
            out / "references.csv", reference_fits(bins7, load_templates(inputs), cfg)
        )
    elif args.step == "library":
        library(inputs, cfg, args.bins, args.workers)
    elif args.step == "refine":
        refine(inputs, cfg, args.bins, args.workers)
    else:
        _write_csv(out / "envelope.csv", envelope(inputs, cfg, args.bins))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

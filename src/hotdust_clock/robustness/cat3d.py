"""Covering factors from a CAT3D-WIND torus fit compared with the adopted fit.

The alternative fit replaces the clumpy torus and hot blackbody with a
CAT3D-WIND template (type-1 inclinations, no extra blackbody) for every source
of the [O II] sample; this module summarises the per-source differences.
"""

from __future__ import annotations

import json
import re
import time

import numpy as np
import scipy.optimize as opt
from qsokit.cf import log_cf as _log_cf
from qsokit.constants import DISK_AMP_TO_L5100, smc_av_to_physical
from qsokit.sed.censoring import neg2loglike_censored
from qsokit.sed.hc import INITIAL_PARAMS, integrate_dust_luminosity
from qsokit.sed.linear import CENSORED_KINDS, sigma_for_chi2
from qsokit.sed.linear_fit import _LB, _UB, _X_SCALE, SourceModelCache
from qsokit.sed.models import ec, trapz_compat
from qsokit.sed.photon import _trapz, fnu_jy_from_lambda_l_lambda
from scipy import stats
from scipy.integrate import trapezoid


def compare_log_cf(log_cf_adopted, log_cf_alternative, *, within_dex: float) -> dict:
    """Summary of ``delta = alternative - adopted`` over finite pairs.

    Returns the count, the median and 16th/84th percentiles of ``delta``, the
    fraction with ``|delta| <= within_dex`` and the Spearman rank correlation.
    """
    a = np.asarray(log_cf_adopted, dtype=float)
    b = np.asarray(log_cf_alternative, dtype=float)
    if a.shape != b.shape:
        raise ValueError("log CF arrays must be aligned")
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    delta = b - a
    rho = stats.spearmanr(a, b)
    return {
        "n": int(delta.size),
        "median": float(np.median(delta)),
        "p16": float(np.percentile(delta, 16)),
        "p84": float(np.percentile(delta, 84)),
        "frac_within": float(np.mean(np.abs(delta) <= within_dex)),
        "spearman_rho": float(rho.statistic),
    }


PARAM_KEYS = ("N0", "fwd", "a", "h", "aw", "thetaw", "thetasig", "Ro", "tau", "distrib")
_FILENAME = re.compile(
    r"CAT3D\.N(?P<N0>\d+)_fwd(?P<fwd>[\d.]+)_a(?P<a>-?[\d.]+)_h(?P<h>[\d.]+)_aw(?P<aw>-?[\d.]+)_thetaw(?P<thetaw>\d+)_thetasig(?P<thetasig>[\d.]+)_Ro(?P<Ro>\d+)_tau(?P<tau>\d+)_DISTRIB(?P<distrib>\d+)\.sed$"
)
_LB3 = _LB[[0, 3, 4]]
_UB3 = _UB[[0, 3, 4]]
_XS3 = _X_SCALE[[0, 3, 4]]


class _FitArrays:
    def __init__(self, phot, kernel_map, cosmo):
        kern_map = kernel_map
        self.kernels = tuple(kern_map[b.band] for b in phot.bands)
        self.cache = SourceModelCache(phot.z, self.kernels, cosmo=cosmo)
        self.cens = np.array([b.kind in CENSORED_KINDS for b in phot.bands], dtype=bool)
        self.gauss = ~self.cens
        self.obs = np.array([b.fnu_jy for b in phot.bands], dtype=float)
        self.sigma = np.array(
            [sigma_for_chi2(b, include_cal=True) for b in phot.bands], dtype=float
        )
        self.cens_bands = [b for b in phot.bands if b.kind in CENSORED_KINDS]

    def cens_terms(self, pred):
        return np.array(
            [
                neg2loglike_censored(
                    pred_j,
                    kind=b.kind,
                    fnu=b.fnu_jy,
                    sigma_stat=b.sigma_stat_jy,
                    cal_frac=b.cal_frac,
                    nsigma=b.limit_nsigma,
                )
                for pred_j, b in zip(pred[self.cens], self.cens_bands, strict=True)
            ],
            dtype=float,
        )


def _chi2_gauss(arr: _FitArrays, pred) -> float:
    r = (arr.obs[arr.gauss] - pred[arr.gauss]) / arr.sigma[arr.gauss]
    if not np.isfinite(r).all():
        return float("nan")
    return float(np.dot(r, r))


def _accepted(opt_res, pred, derived, n_param: int) -> bool:
    if not bool(getattr(opt_res, "success", False)):
        return False
    x = np.asarray(getattr(opt_res, "x", []), dtype=float)
    if x.shape != (n_param,) or not np.isfinite(x).all():
        return False
    pred_a = np.asarray(pred, dtype=float)
    if pred_a.size == 0 or not np.isfinite(pred_a).all():
        return False
    if not derived:
        return False
    if not all(np.isfinite(v) for v in derived.values()):
        return False
    return float(derived["l_dust_1to3"]) > 0.0


def _best(trials: list[dict]) -> dict | None:
    if not trials:
        return None
    return min(trials, key=lambda t: t["objective"])


def _parse_fname(name: str) -> dict:
    m = _FILENAME.match(name)
    if m is None:
        raise RuntimeError(f"unparseable CAT3D filename {name!r}")
    out = {}
    for k, v in m.groupdict().items():
        out[k] = (
            float(v) if k not in ("N0", "thetaw", "Ro", "tau", "distrib") else int(v)
        )
    return out


def create_grid_cache(grid_dir, cache_path, *, inclinations):
    """Read a model directory into an explicitly located, compact cache."""
    from pathlib import Path

    from scipy.integrate import trapezoid

    grid_dir, cache_path = Path(grid_dir), Path(cache_path)
    if cache_path.exists():
        raise FileExistsError(cache_path)
    files = sorted(grid_dir.glob("*.sed"))
    if not files:
        raise FileNotFoundError(f"no SED files in {grid_dir}")
    wave_ref, version, shapes, params = None, None, [], []
    for path in files:
        with path.open() as stream:
            version = version or stream.readline().strip()
        data = np.loadtxt(path)
        if data.shape[1] != len(inclinations) + 2:
            raise ValueError(f"unexpected number of inclination columns: {path.name}")
        if wave_ref is None:
            wave_ref = data[:, 1]
        elif not np.array_equal(data[:, 1], wave_ref):
            raise ValueError(f"wavelength mismatch: {path.name}")
        if np.any(data[:, 2:] <= 0):
            raise ValueError(f"nonpositive template flux: {path.name}")
        shapes.append(data[:, 2:].T.astype(np.float32))
        params.append(_parse_fname(path.name))
    shapes = np.asarray(shapes, dtype=np.float32)
    x13 = np.linspace(1.0, 3.0, 200)
    logw = np.log(wave_ref)
    log_shapes = np.log(shapes.astype(np.float64))
    vals = np.exp(
        np.stack(
            [
                np.interp(np.log(x13), logw, log_shapes[j, i])
                for j in range(len(files))
                for i in range(len(inclinations))
            ]
        )
    )
    vals = vals.reshape(len(files), len(inclinations), x13.size)
    native = trapezoid(vals / x13, x13, axis=2)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        wave_um=wave_ref,
        shapes=shapes,
        log_shapes=np.log(shapes),
        l13_native=native.astype(np.float64),
        params=json.dumps(params),
        filenames=[path.name for path in files],
        version=version,
    )
    return cache_path


class Grid:
    """Cached model spectra and explicit fitting choices."""

    def __init__(
        self, cache_path, *, inclinations, type1_indices, coarse_offsets, av_bound_atol
    ):
        self.inclinations = tuple(inclinations)
        self.type1_indices = tuple(type1_indices)
        self.coarse_offsets = tuple(coarse_offsets)
        self.av_bound_atol = float(av_bound_atol)
        z = np.load(cache_path, allow_pickle=False)
        self.wave_um = z["wave_um"]
        self.log_wave = np.log(self.wave_um)
        self.shapes = z["shapes"]
        self.log_shapes = z["log_shapes"].astype(np.float32)
        self.l13_native = z["l13_native"]
        self.params = json.loads(str(z["params"]))
        self.filenames = [str(f) for f in z["filenames"]]
        self.version = str(z["version"])
        self.n_file = len(self.filenames)
        self.distinct = {k: sorted({p[k] for p in self.params}) for k in PARAM_KEYS}


class Cat3dTemplate:
    """Log-interpolated model for one grid point and inclination."""

    def __init__(self, grid: Grid, file_index: int, incl_index: int):
        self.grid = grid
        self.file_index = int(file_index)
        self.incl_index = int(incl_index)
        self._log_shape = grid.log_shapes[file_index, incl_index].astype(np.float64)

    @property
    def params(self) -> dict:
        return self.grid.params[self.file_index]

    @property
    def filename(self) -> str:
        return self.grid.filenames[self.file_index]

    @property
    def incl_deg(self) -> float:
        return self.grid.inclinations[self.incl_index]

    def __call__(self, x):
        x = np.asarray(x, dtype=float)
        return np.exp(np.interp(np.log(x), self.grid.log_wave, self._log_shape))


class _CoarseMachine:
    def __init__(self, grid: Grid, arr: _FitArrays, z: float, cosmo):
        self.cosmo = cosmo
        self.grid = grid
        self.kernels = arr.kernels
        logw = grid.log_wave
        rows = []
        self._slices = []
        self._resp_over_lam = []
        self._kern_den = []
        self._unitfac = []
        pos = 0
        for k in self.kernels:
            lam_obs = k.wavelength_um
            x = lam_obs / (1.0 + z)
            lx = np.log(x)
            idx = np.searchsorted(logw, lx) - 1
            idx = np.clip(idx, 0, logw.size - 2)
            t = (lx - logw[idx]) / (logw[idx + 1] - logw[idx])
            w = np.zeros((x.size, logw.size), dtype=np.float64)
            w[np.arange(x.size), idx] = 1.0 - t
            w[np.arange(x.size), idx + 1] = t
            rows.append(w)
            self._slices.append(slice(pos, pos + x.size))
            pos += x.size
            self._resp_over_lam.append(k.response / lam_obs)
            self._kern_den.append(float(trapz_compat(k.response / lam_obs, x=lam_obs)))
            self._unitfac.append(
                fnu_jy_from_lambda_l_lambda(1.0, z, lam_obs, cosmo=self.cosmo)
            )
        self.w = np.concatenate(rows, axis=0)
        self.n_bands = len(self.kernels)

    def band_flux(self, incl_idx=None) -> np.ndarray:
        g = self.grid
        if incl_idx is None:
            incl_idx = g.type1_indices
        ls = g.log_shapes[:, incl_idx, :].astype(np.float64)
        logs = np.einsum("pn,jin->jip", self.w, ls, optimize=True)
        f = np.exp(logs)
        out = np.empty((ls.shape[0], ls.shape[1], self.n_bands))
        for k, sl in enumerate(self._slices):
            y = f[:, :, sl] * self._unitfac[k] * self._resp_over_lam[k]
            lam = self.kernels[k].wavelength_um
            out[:, :, k] = trapezoid(y, lam, axis=2) / self._kern_den[k]
        return out

    def closure_check(self, arr: _FitArrays, z: float) -> dict:
        bf = self.band_flux(incl_idx=range(len(self.grid.inclinations)))[0]
        worst = 0.0
        for i in range(len(self.grid.inclinations)):
            tpl = Cat3dTemplate(self.grid, 0, i)
            for k_i, k in enumerate(self.kernels):
                s = tpl(k.wavelength_um / (1.0 + z))
                fnu = fnu_jy_from_lambda_l_lambda(
                    s, z, k.wavelength_um, cosmo=self.cosmo
                )
                exact = k.mean_fnu(k.wavelength_um, fnu)
                rel = abs(bf[i, k_i] / exact - 1.0)
                worst = max(worst, rel)
        if worst > 1e-10:
            raise AssertionError(
                f"coarse/exact band-flux closure failed: rel {worst:.2e}"
            )
        return {"max_rel_diff": float(worst)}


def _boundary_flags(grid: Grid, tpl: Cat3dTemplate) -> dict:
    flags = {}
    for k in PARAM_KEYS:
        vals = grid.distinct[k]
        if len(vals) <= 1:
            continue
        v = tpl.params[k]
        if v == vals[0]:
            flags[k] = "grid_min"
        elif v == vals[-1]:
            flags[k] = "grid_max"
    if tpl.incl_index == grid.type1_indices[-1]:
        flags["inclination"] = "type1_edge_45deg"
    return flags


def _nobb_model_fnu_jy(cache, tpl, params3) -> np.ndarray:
    p = np.asarray(params3, dtype=float)
    if p.shape != (3,):
        raise ValueError("no-BB params must have length 3")
    pl_amp = 10.0 ** p[0]
    av = p[1]
    cd_amp = 10.0 ** p[2]
    dust = cache.dust(tpl)
    out = np.empty(len(cache.kernels), dtype=float)
    for i, kernel in enumerate(cache.kernels):
        s = np.asarray(
            (pl_amp * cache.disk[i] + cd_amp * dust[i]) * np.exp(cache.ec[i] * av),
            dtype=float,
        )
        fnu = s * cache.lam_cm[i] / cache.fnu_den / 1e-23
        lam = kernel.wavelength_um
        out[i] = _trapz(fnu * kernel.response / lam, lam) / cache.kern_den[i]
    return out


def _bb_zero_identity(cache, tpl, params3) -> float:
    mine = _nobb_model_fnu_jy(cache, tpl, params3)
    p5 = np.array([params3[0], 1500.0, -np.inf, params3[1], params3[2]], dtype=float)
    prod = cache.model_fnu_jy(p5, tpl)
    return float(np.max(np.abs(mine - prod))) if mine.size else 0.0


def _derived_nobb(params3, tpl) -> dict:
    p = np.asarray(params3, dtype=float)
    log_l5100 = float(p[0] + DISK_AMP_TO_L5100)
    x13 = np.linspace(1.0, 3.0, 200)
    l_dust = float(
        trapz_compat(10.0 ** p[2] * tpl(x13) * np.exp(ec(x13) * p[1]) / x13, x=x13)
    )
    return {
        "disk_amp": float(p[0]),
        "av_smc": float(p[1]),
        "av_physical": float(smc_av_to_physical(p[1])),
        "cold_dust": float(p[2]),
        "log_l5100": log_l5100,
        "l_dust_1to3": l_dust,
        "log_cf": float(_log_cf(l_dust, log_l5100)),
    }


def _integral_closure_nobb(params3, tpl) -> float:
    p = np.asarray(params3, dtype=float)
    mine = _derived_nobb(p, tpl)["l_dust_1to3"]
    ref = float(integrate_dust_luminosity(tpl, [p[0], 1500.0, -np.inf, p[1], p[2]]))
    return abs(mine / ref - 1.0) if ref else float("inf")


def _coarse_scan_nobb(
    grid: Grid, arr: _FitArrays, phot, base, cm: _CoarseMachine, incl_idx=None
):
    if incl_idx is None:
        incl_idx = grid.type1_indices
    bf = cm.band_flux(incl_idx=incl_idx)
    l13 = grid.l13_native[:, incl_idx]
    ca0 = np.log10(base.l_dust_1to3 / l13)
    obs_g = arr.obs[arr.gauss]
    sig_g = arr.sigma[arr.gauss]
    gauss_idx = np.flatnonzero(arr.gauss)
    cens_idx = np.flatnonzero(arr.cens)
    cens_bands = arr.cens_bands
    tpl0 = Cat3dTemplate(grid, 0, 0)
    agn = _nobb_model_fnu_jy(arr.cache, tpl0, [base.disk_amp, base.av_smc, -np.inf])
    best_obj = np.full(bf.shape[:2], np.inf)
    best_da = np.zeros(bf.shape[:2])
    for da in grid.coarse_offsets:
        amp = 10.0 ** (ca0 + da)
        pred = agn[None, None, :] + amp[:, :, None] * bf
        rg = (obs_g - pred[:, :, gauss_idx]) / sig_g
        chi2 = np.einsum("jik,jik->ji", rg, rg)
        dev = np.zeros_like(chi2)
        for col, b in zip(cens_idx, cens_bands, strict=True):
            dev += neg2loglike_censored(
                pred[:, :, col],
                kind=b.kind,
                fnu=b.fnu_jy,
                sigma_stat=b.sigma_stat_jy,
                cal_frac=b.cal_frac,
                nsigma=b.limit_nsigma,
            )
        obj = chi2 + dev
        better = obj < best_obj
        best_obj = np.where(better, obj, best_obj)
        best_da = np.where(better, da, best_da)
    return {"best_obj": best_obj, "ca_best": ca0 + best_da, "ca0": ca0}


def _refine_candidates_nobb(
    arr: _FitArrays, cands: list[Cat3dTemplate], ca_best: list[float]
) -> list[dict]:
    obs, sigma, gauss, cens = (arr.obs, arr.sigma, arr.gauss, arr.cens)
    accepted = []
    for ci, (tpl, ca) in enumerate(zip(cands, ca_best, strict=True)):

        def residual(params, t=tpl):
            pred = _nobb_model_fnu_jy(arr.cache, t, params)
            if not np.isfinite(pred).all():
                return np.full(obs.shape, 1000000.0)
            if not cens.any():
                return (obs - pred) / sigma
            out = np.empty(obs.shape)
            out[gauss] = (obs[gauss] - pred[gauss]) / sigma[gauss]
            out[cens] = np.sqrt(np.clip(arr.cens_terms(pred), 0.0, None))
            return out

        x0 = np.array(
            [INITIAL_PARAMS[0], INITIAL_PARAMS[3], float(np.clip(ca, -300.0, 300.0))],
            dtype=float,
        )
        try:
            opt_res = opt.least_squares(residual, x0, bounds=(_LB3, _UB3), x_scale=_XS3)
            pred = _nobb_model_fnu_jy(arr.cache, tpl, opt_res.x)
            derived = _derived_nobb(opt_res.x, tpl)
        except Exception:
            continue
        if not _accepted(opt_res, pred, derived, 3):
            continue
        chi2 = _chi2_gauss(arr, pred)
        dev = float(arr.cens_terms(pred).sum()) if cens.any() else 0.0
        if not np.isfinite(chi2) or not np.isfinite(dev):
            continue
        bb_diff = _bb_zero_identity(arr.cache, tpl, opt_res.x)
        if bb_diff != 0.0:
            raise AssertionError(
                f"BB-zero identity violated for {tpl.filename}: {bb_diff}"
            )
        accepted.append(
            {
                "cand_index": ci,
                "opt_res": opt_res,
                "pred": pred,
                "derived": derived,
                "chi2": chi2,
                "cens_deviance": dev,
                "objective": chi2 + dev,
                "bb_zero_max_abs_diff": bb_diff,
            }
        )
    return accepted


def _public_best_nobb(trial: dict, tpl: Cat3dTemplate, grid: Grid, base) -> dict:
    x = np.asarray(trial["opt_res"].x, dtype=float)
    d = {k: float(v) for k, v in trial["derived"].items()}
    int_closure = _integral_closure_nobb(x, tpl)
    if int_closure >= 1e-12:
        raise AssertionError(f"no-BB integral closure failed: rel {int_closure:.2e}")
    degeneracy_flags = {}
    if d["log_l5100"] < base.log_l5100 - 1.0:
        degeneracy_flags["disk_collapse_gt_1dex_below_baseline"] = True
    if abs(d["av_smc"] - float(_UB[3])) <= grid.av_bound_atol:
        degeneracy_flags["av_at_production_hi_bound_0p5"] = True
    return {
        "template_file": tpl.filename,
        "template_params": tpl.params,
        "incl_deg": tpl.incl_deg,
        "params3": [float(v) for v in x],
        "param_names": ["disk_amp", "av_smc", "cold_dust"],
        "chi2": float(trial["chi2"]),
        "cens_deviance": float(trial["cens_deviance"]),
        "objective": float(trial["objective"]),
        "derived": d,
        "log_cf_cat3d_nobb": d["log_cf"],
        "l13_torus_erg_s": d["l_dust_1to3"],
        "boundary_flags": _boundary_flags(grid, tpl),
        "degeneracy_flags": degeneracy_flags,
        "integral_closure_rel_diff": float(int_closure),
        "bb_zero_max_abs_diff": float(trial["bb_zero_max_abs_diff"]),
    }


def fit_one_nobb_fitsbase(
    grid: Grid, phot, kernel_map, base, *, cosmo, refine_ns, main_n, coarse_slack
) -> dict:
    """Fit a source with a disk and torus model, using an existing baseline fit."""
    t_start = time.perf_counter()
    arr = _FitArrays(phot, kernel_map, cosmo)
    base_obj = float(base.chi2 + base.cens_deviance)
    cm = _CoarseMachine(grid, arr, phot.z, cosmo)
    closure = cm.closure_check(arr, phot.z)
    t0 = time.perf_counter()
    scan = _coarse_scan_nobb(grid, arr, phot, base, cm)
    t_coarse = time.perf_counter() - t0
    obj = scan["best_obj"]
    n_max = max(refine_ns)
    j_flat = np.argsort(obj, axis=None)[:n_max]
    j_idx, i_idx = np.unravel_index(j_flat, obj.shape)
    cands = [
        Cat3dTemplate(grid, int(j), int(grid.type1_indices[int(i)]))
        for j, i in zip(j_idx, i_idx, strict=True)
    ]
    ca_best = [float(scan["ca_best"][j, i]) for j, i in zip(j_idx, i_idx, strict=True)]
    t0 = time.perf_counter()
    trials = _refine_candidates_nobb(arr, cands, ca_best)
    t_refine = time.perf_counter() - t0
    sensitivity = {}
    winners = []
    for n in refine_ns:
        sub = [t for t in trials if t["cand_index"] < n]
        bt = _best(sub)
        if bt is None:
            sensitivity[str(n)] = {
                "n_candidates": n,
                "n_accepted_trials": 0,
                "best": None,
            }
            winners.append(None)
            continue
        tpl_n = cands[bt["cand_index"]]
        sensitivity[str(n)] = {
            "n_candidates": n,
            "n_accepted_trials": len(sub),
            "best": {
                "objective": float(bt["objective"]),
                "template_file": tpl_n.filename,
                "incl_deg": tpl_n.incl_deg,
                "coarse_rank": int(bt["cand_index"]),
                "log_cf": float(bt["derived"]["log_cf"]),
                "delta_logcf_vs_baseline": float(bt["derived"]["log_cf"] - base.log_cf),
            },
        }
        winners.append((tpl_n.filename, tpl_n.incl_deg))
    winner_identity_stable = len({w for w in winners if w is not None}) <= 1
    main_trials = [t for t in trials if t["cand_index"] < main_n]
    best_trial = _best(main_trials)
    bb_worst = max((t["bb_zero_max_abs_diff"] for t in trials), default=0.0)
    row = {
        "baseline": {
            "model": "adopted five-parameter reference fit",
            "chi2": float(base.chi2),
            "cens_deviance": float(base.cens_deviance),
            "objective": base_obj,
            "log_cf": float(base.log_cf),
            "l_dust_1to3": float(base.l_dust_1to3),
            "log_l5100": float(base.log_l5100),
            "dust_model": int(base.dust_model),
        },
        "coarse": {
            "model": "disk(frozen at FitTable baseline) + CAT3D template, NO hot BB",
            "n_file_times_type1_incl": int(obj.size),
            "objective_min": float(obj.min()),
            "objective_median": float(np.median(obj)),
            "closure_check": closure,
        },
        "refine": {
            "model": "disk and torus template with three free parameters",
            "n_candidates_refined": len(cands),
            "n_accepted_trials": len(trials),
            "bb_zero_identity_max_abs_diff": float(bb_worst),
        },
        "topn_sensitivity": {
            "note": f"ranked prefixes of {n_max} refined candidates",
            "per_n": sensitivity,
            "winner_identity_stable_across_N": bool(winner_identity_stable),
        },
        "timing_seconds": {
            "coarse_scan": float(t_coarse),
            "refinement": float(t_refine),
            "total": float(time.perf_counter() - t_start),
        },
    }
    if best_trial is None:
        row["best"] = None
        row["gate_source"] = {"all_refined": False}
        return row
    wj, wi = (j_idx[best_trial["cand_index"]], i_idx[best_trial["cand_index"]])
    seed_obj = float(obj[wj, wi])
    tpl = cands[best_trial["cand_index"]]
    best = _public_best_nobb(best_trial, tpl, grid, base)
    best["delta_log_l13_over_agn5100_vs_baseline"] = float(
        best["log_cf_cat3d_nobb"] - base.log_cf
    )
    best["delta_objective_vs_baseline"] = float(best["objective"] - base_obj)
    best["winner_coarse_rank"] = int(best_trial["cand_index"])
    row["best"] = best
    row["gate_source"] = {
        "bandpass_closure": bool(closure["max_rel_diff"] < 1e-10),
        "bb_exactly_zero": bool(bb_worst == 0.0),
        "integral_closure": bool(best["integral_closure_rel_diff"] < 1e-12),
        "all_refined": True,
        "refine_not_worse_than_own_coarse_seed": bool(
            best["objective"] <= seed_obj + coarse_slack
        ),
        "winner_seed_coarse_objective": seed_obj,
    }
    return row

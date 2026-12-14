"""Figure 2: z-corrected SFR and A_V^eff vs CF."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from hotdust_clock.attenuation import Sequence, av_with_linear_ends
from hotdust_clock.figures.axes import padded_lim
from hotdust_clock.figures.style import FIR, OII, PURPLE, apply_style, panel_label


def panel_limits(oii: Sequence, fir: Sequence, aval, alo, ahi) -> dict:
    """Data-driven limits including error bars (SFR log, A_V linear, CF reversed)."""
    sfr = np.concatenate(
        [oii.sfr - oii.lo, oii.sfr + oii.hi, fir.sfr - fir.lo, fir.sfr + fir.hi]
    )
    av = np.concatenate([np.asarray(aval) - alo, np.asarray(aval) + ahi])
    cf = padded_lim(np.concatenate([oii.log_cf, fir.log_cf]), pad=0.06, reverse=True)
    return {
        "sfr": padded_lim(sfr, log=True, pad=0.10),
        "av": padded_lim(av, pad=0.10),
        "cf": cf,  # reversed: high CF on the left
    }


def av_cf_fit(x, aval, alo, ahi) -> dict:
    """Weighted straight line A_V = a * logCF + b through the Fig. 2B points.

    Weights 1/sigma with sigma = mean of the asymmetric A_V errors; covariance
    ``cov='unscaled'``: formal errors from the supplied point errors only,
    treating the points as independent (no chi2 rescaling; the covariance from
    interpolating one [O II] sequence and the shared redshift shift is NOT
    modelled)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(aval, dtype=float)
    sig = 0.5 * (np.asarray(alo, dtype=float) + np.asarray(ahi, dtype=float))
    p, cov = np.polyfit(x, y, 1, w=1.0 / sig, cov="unscaled")
    chi2 = float(np.sum(((y - np.polyval(p, x)) / sig) ** 2))
    dof = int(x.size - 2)
    _p, cov_scaled = np.polyfit(x, y, 1, w=1.0 / sig, cov=True)
    return {
        "slope": float(p[0]),
        "intercept": float(p[1]),
        "slope_se": float(np.sqrt(cov[0, 0])),
        "intercept_se": float(np.sqrt(cov[1, 1])),
        "cov": cov.tolist(),
        "chi2": chi2,
        "dof": dof,
        "reduced_chi2": chi2 / dof,
        "residual_scaled_slope_se": float(np.sqrt(cov_scaled[0, 0])),
        "residual_scaled_intercept_se": float(np.sqrt(cov_scaled[1, 1])),
        "n_points": int(x.size),
        "convention": "np.polyfit(w=1/sigma, cov='unscaled'); sigma = mean of "
        "asymmetric A_V errors; formal independent-point errors; does not model "
        "the covariance from the shared [O II] interpolation or the shared "
        "redshift shift",
    }


def render_fig2(
    oii: Sequence, fir: Sequence, path: Path, *, usetex: bool, layout=None
) -> Path:
    apply_style(usetex=usetex)
    fig, axes = plt.subplots(
        2,
        1,
        figsize=(5.2, 5.8),
        sharex=True,
        gridspec_kw={"height_ratios": [1.35, 1.0], "hspace": 0},
    )
    ax = axes[0]
    oii_artist = ax.errorbar(
        oii.log_cf,
        oii.sfr,
        yerr=[oii.lo, oii.hi],
        fmt="o-",
        color=OII,
        ms=5.0,
        lw=1.4,
        capsize=2.2,
        elinewidth=0.9,
        label=r"$[\mathrm{O\,II}]$",
    )
    fir_artist = ax.errorbar(
        fir.log_cf,
        fir.sfr,
        yerr=[fir.lo, fir.hi],
        fmt="o-",
        color=FIR,
        ms=5.0,
        lw=1.4,
        capsize=2.2,
        elinewidth=0.9,
        label="FIR",
    )
    ax.set_yscale("log")
    ax.set_ylabel(r"$\mathrm{SFR}\ (M_\odot\,\mathrm{yr}^{-1})$")
    ax.legend(
        handles=[oii_artist, fir_artist],
        fontsize=8.2,
        loc="center left",
        bbox_to_anchor=(0.03, 0.44),
        ncol=1,
        handlelength=1.4,
        frameon=False,
    )
    ax.tick_params(labelbottom=False)
    panel_label(ax, "A")

    ax = axes[1]
    # Same physical points as Fig. 3, including a linear end when a FIR bin
    # sits just outside the [O II] covering-factor range. No reverse grid.
    x, aval, alo, ahi = av_with_linear_ends(oii, fir)
    ax.errorbar(
        x,
        aval,
        yerr=[alo, ahi],
        fmt="o",
        color=PURPLE,
        ms=4.8,
        capsize=2.2,
        elinewidth=0.9,
    )
    fit = av_cf_fit(x, aval, alo, ahi)
    p = np.array([fit["slope"], fit["intercept"]])
    cov = np.asarray(fit["cov"])
    xx = np.linspace(x.min(), x.max(), 100)
    yy = np.polyval(p, xx)
    ax.plot(xx, yy, color=PURPLE, lw=1.25)
    yy_var = cov[0, 0] * xx**2 + 2 * cov[0, 1] * xx + cov[1, 1]
    yy_sigma = np.sqrt(np.maximum(yy_var, 0))
    ax.fill_between(xx, yy - yy_sigma, yy + yy_sigma, color=PURPLE, alpha=0.12, lw=0)
    ax.set_ylabel(r"$A_V^{\rm eff}\ (\mathrm{mag})$")
    ax.set_xlabel(r"$\log \mathrm{CF}_{\rm hot-dust}$")
    panel_label(ax, "B")
    lims = panel_limits(oii, fir, aval, alo, ahi)
    axes[0].set_ylim(*lims["sfr"])
    axes[1].set_ylim(*lims["av"])
    axes[1].set_xlim(*lims["cf"])
    for a in axes:
        a.tick_params(which="both", length=3.5)
    fig.subplots_adjust(left=0.18, right=0.98, bottom=0.12, top=0.97, hspace=0)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if layout is not None:
        layout(fig)
    fig.savefig(path)
    plt.close(fig)
    return path

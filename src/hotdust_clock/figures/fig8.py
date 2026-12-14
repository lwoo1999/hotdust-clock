"""Figure 8: stacked infrared photometry and its SED decomposition.

Each bin is plotted against rest-frame wavelength at the median redshift of
its members (bottom axis), with the observed-frame wavelength on the top axis.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import LogFormatterMathtext, LogLocator, NullFormatter
from qsokit.fir.mbb import ALL_BANDS_9

from hotdust_clock.figures.style import FIR, PURPLE, apply_style

COLD_COLOR = "#3A923A"
XLIM_REST = (1.0, 300.0)


def flux_ylim(flux: np.ndarray, err: np.ndarray) -> tuple[float, float]:
    """Common y range: the positive ends of all error bars, padded."""
    lo = np.asarray(flux - err, dtype=float).ravel()
    hi = np.asarray(flux + err, dtype=float).ravel()
    values = np.r_[lo, hi]
    values = values[np.isfinite(values) & (values > 0)]
    return float(values.min()) * 0.45, float(values.max()) * 2.2


def render_fig8(
    flux: np.ndarray,
    err: np.ndarray,
    total: np.ndarray,
    cold: np.ndarray,
    nuclear: np.ndarray,
    lam_um: np.ndarray,
    z_median: np.ndarray,
    log_cf: np.ndarray,
    path: Path,
    *,
    usetex: bool,
) -> Path:
    """One panel per bin: stacked photometry plus the three model curves."""
    flux, err, total, cold, nuclear = (
        np.asarray(a, dtype=float) for a in (flux, err, total, cold, nuclear)
    )
    n_bins = flux.shape[0]
    for array in (err, total, cold, nuclear, z_median, log_cf):
        if np.shape(array)[0] != n_bins:
            raise ValueError("input arrays disagree on the number of bins")
    lam_um = np.asarray(lam_um, dtype=float)
    apply_style(usetex=usetex)
    fig, axes = plt.subplots(2, 4, figsize=(6.96, 4.15), sharex=True, sharey=True)
    ymin, ymax = flux_ylim(flux, err)
    for i, ax in enumerate(axes.ravel()):
        if i >= n_bins:
            ax.axis("off")
            continue
        scale = 1.0 + float(z_median[i])
        lam_rest = lam_um / scale
        ax.plot(
            lam_rest,
            cold[i],
            color=COLD_COLOR,
            lw=1.1 * 0.82,
            ls="--",
            zorder=2,
            label="Cold dust (SF)",
        )
        ax.plot(
            lam_rest,
            nuclear[i],
            color=PURPLE,
            lw=1.1 * 0.82,
            ls=":",
            zorder=3,
            label="AGN dust",
        )
        ax.plot(
            lam_rest, total[i], color=FIR, lw=1.5 * 0.82, zorder=4, label="Total model"
        )
        ax.errorbar(
            np.asarray(ALL_BANDS_9) / scale,
            flux[i],
            yerr=err[i],
            fmt="o",
            color="black",
            ms=3.5 * 0.86,
            capsize=1.5,
            elinewidth=0.7,
            zorder=5,
            label="Stacked photometry",
        )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(*XLIM_REST)
        ax.set_ylim(ymin, ymax)
        ax.tick_params(which="both", labelsize=7.8, length=3)
        ax.tick_params(axis="x", which="both", top=False)
        if i >= 4:
            ax.set_xlabel(r"$\lambda_{\rm rest}\ (\mu\mathrm{m})$", fontsize=8.2)
        if i % 4 == 0:
            ax.set_ylabel(r"$S_\nu\ (\mathrm{mJy})$", fontsize=8.2)

        top = ax.secondary_xaxis(
            "top", functions=(lambda x, s=scale: x * s, lambda x, s=scale: x / s)
        )
        top.xaxis.set_major_locator(LogLocator(base=10.0, numticks=10))
        top.xaxis.set_minor_locator(
            LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1, numticks=12)
        )
        top.xaxis.set_major_formatter(LogFormatterMathtext(base=10.0))
        top.xaxis.set_minor_formatter(NullFormatter())
        top.tick_params(which="both", direction="in", labelsize=7.8, length=3)
        if i < 4:
            top.set_xlabel(
                r"$\lambda_{\rm obs}\ (\mu\mathrm{m})$", fontsize=8.2, labelpad=3.5
            )

        label = (
            rf"Bin {i + 1} ($z_{{\rm med}}={z_median[i]:.2f}$)"
            + "\n"
            + r"med. $\log\mathrm{CF}_{\rm hot-dust}$"
            + "\n"
            + rf"$= {log_cf[i]:.2f}$"
        )
        ax.text(
            0.06,
            0.94,
            label,
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=6.5,
            linespacing=1.15,
        )

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        fontsize=7.0,
        loc="upper center",
        bbox_to_anchor=(0.54, 0.995),
        ncol=4,
        handlelength=2.1,
        columnspacing=1.2,
    )
    fig.subplots_adjust(
        left=0.09, right=0.99, bottom=0.10, top=0.79, wspace=0.16, hspace=0.22
    )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path

"""Figure 6: [O II] and [Ne V] decompositions of the composite spectra."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedLocator
from qsokit.spectra.composite import WW
from qsokit.spectra.gauss import multi_gauss
from qsokit.spectra.lines import (
    NEV_CENTER_A,
    OII_CENTER_A,
    get_line_args,
    to_gaussian_components,
)

from hotdust_clock.figures.style import FIR, OII, PURPLE, apply_style

C_KMS = 299792.458
LAM0 = {0: OII_CENTER_A, 1: NEV_CENTER_A}
VLIM = 2000.0
VTICKS = [-1000, 0, 1000]
XTICKS = {0: [3720, 3730, 3740], 1: [3410, 3430]}


def render_fig6(payload, path: Path, *, usetex: bool, layout=None) -> Path:
    apply_style(usetex=usetex)
    cf = np.asarray(payload["cf"])
    bins = payload["bins"]
    fig, axes = plt.subplots(4, 5, figsize=(10.4, 8.1), sharey="row")
    limits: dict[int, list] = {0: [], 1: []}
    colors = [OII, "#3A923A", PURPLE]
    n_show = min(10, len(bins))
    for ibin in range(n_show):
        rec = bins[ibin]
        flux = np.asarray(rec["flux"])
        err = np.asarray(rec.get("err", rec.get("error")))
        wave = np.asarray(rec.get("wave", WW))
        draws = np.asarray(rec["draws"])
        lines = get_line_args(flux, err, ww=wave)
        group, col = divmod(ibin, 5)
        for line_kind, line in enumerate(lines):
            row = group * 2 + line_kind
            ax = axes[row, col]
            x, y, ye = line
            xx = np.linspace(x.min(), x.max(), 500)
            ax.errorbar(
                x * 1e4,
                y,
                yerr=ye,
                fmt=".",
                color="black",
                ms=1.7,
                lw=0.35,
                alpha=0.70,
                label="Composite",
            )
            ncomp = 2 if line_kind == 0 else 3
            labels = (
                ["[O II] 3726", "[O II] 3729"]
                if line_kind == 0
                else ["Narrow [Ne V]", "Intermediate", "Broad"]
            )
            posterior_totals = []
            posterior_components: list[list] = [[] for _ in range(ncomp)]
            for params in draws:
                pars = to_gaussian_components(params)[line_kind]
                total = multi_gauss(xx, *pars)
                posterior_totals.append(total)
                for k in range(ncomp):
                    posterior_components[k].append(
                        multi_gauss(xx, *pars[3 * k : 3 * k + 3])
                    )
            median_total = np.median(posterior_totals, axis=0)
            ax.plot(
                xx * 1e4, median_total, color=FIR, lw=1.25, label="Posterior median"
            )
            for k in range(ncomp):
                component = np.median(posterior_components[k], axis=0)
                ax.plot(
                    xx * 1e4,
                    component,
                    color=colors[k],
                    lw=0.9,
                    ls="--",
                    label=labels[k],
                )
            limits[line_kind].append(y)
            limits[line_kind].append(np.asarray(posterior_totals).ravel())
            l0 = LAM0[line_kind]
            ax.set_xlim(l0 * (1.0 - VLIM / C_KMS), l0 * (1.0 + VLIM / C_KMS))
            # Velocity axis only on the top row of each bin group: the scale
            # is identical for every panel of a line kind, so repeating it on
            # all 20 cells is redundant.
            if row in (0, 2):
                sec = ax.secondary_xaxis(
                    "top",
                    functions=(
                        lambda lam, l0=l0: C_KMS * (lam / l0 - 1.0),
                        lambda vel, l0=l0: l0 * (1.0 + vel / C_KMS),
                    ),
                )
                sec.xaxis.set_major_locator(FixedLocator(VTICKS))
                sec.minorticks_off()
                ax.tick_params(axis="x", top=False)
                sec.tick_params(which="both", labelsize=11, length=3, direction="in")
            ax.xaxis.set_major_locator(FixedLocator(XTICKS[line_kind]))
            if line_kind == 0:
                ax.text(
                    0.03,
                    0.96,
                    rf"Bin {ibin + 1}: {cf[ibin]:.2f}",
                    transform=ax.transAxes,
                    ha="left",
                    va="top",
                    fontsize=11,
                )
            if col == 0:
                name = r"[O II]" if line_kind == 0 else r"[Ne V]"
                ax.set_ylabel(name + " flux")
            ax.tick_params(which="both", labelsize=11.5, length=3)
    for line_kind, rows in [(0, (0, 2)), (1, (1, 3))]:
        values = np.concatenate(limits[line_kind])
        lo, hi = np.nanpercentile(values, [0.05, 99.95])
        pad = 0.06 * (hi - lo)
        for row in rows:
            for ax in axes[row]:
                ax.set_ylim(lo - pad, hi + pad)
    # One shared legend in the bottom margin instead of per-panel legends
    # covering the spectra.
    seen: dict[str, object] = {}
    for leg_ax in (axes[0, 0], axes[1, 0]):
        for handle, label in zip(*leg_ax.get_legend_handles_labels(), strict=True):
            seen.setdefault(label, handle)
    fig.legend(
        list(seen.values()),
        list(seen.keys()),
        fontsize=10.5,
        loc="lower center",
        bbox_to_anchor=(0.53, 0.0),
        ncol=4,
        handlelength=1.6,
        columnspacing=1.0,
        frameon=False,
    )
    fig.text(
        0.018, 0.55, "Continuum-subtracted flux", rotation=90, va="center", ha="center"
    )
    fig.text(0.55, 0.997, r"Velocity (km s$^{-1}$)", ha="center", va="top", fontsize=13)
    fig.text(
        0.55,
        0.075,
        r"Rest wavelength $(\mathrm{\AA})$",
        ha="center",
        va="bottom",
        fontsize=13,
    )
    fig.subplots_adjust(
        left=0.10, right=0.995, bottom=0.13, top=0.945, wspace=0, hspace=0.34
    )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if layout is not None:
        layout(fig)
    fig.savefig(path)
    plt.close(fig)
    return path

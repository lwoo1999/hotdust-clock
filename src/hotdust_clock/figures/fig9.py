"""Figure 9: FIR SFRs and A_V^eff with alternative AGN dust SEDs."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, NullFormatter

from hotdust_clock.attenuation import garn_best_av
from hotdust_clock.figures.style import apply_style, garn_best_label, tex_bold
from hotdust_clock.robustness.agn_templates import FIDUCIAL, Fig9Data

FIDUCIAL_COLOR = "#EFA694"
MULLANEY_COLOR = "#7656A3"
SYMEONIDIS_COLOR = "#A66A2C"
ENVELOPE_COLOR = "#C9CED3"
MULLANEY = "mullaney2011_high"
SYMEONIDIS = "symeonidis2016"


def _finish(ax, label: str) -> None:
    ax.tick_params(which="both", labelsize=7.8, length=3.5)
    ax.tick_params(which="minor", length=2.0)
    ax.xaxis.label.set_size(8.2)
    ax.yaxis.label.set_size(8.2)
    ax.text(
        0.02,
        0.96,
        tex_bold(label),
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=8.2,
    )


def render_fig9(data: Fig9Data, path: Path, *, log_mstar: float, usetex: bool) -> Path:
    """A: FIR SFR along the hot-dust sequence; B: the A_V^eff-SFR plane."""
    apply_style(usetex=usetex)
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.75))
    fig.subplots_adjust(left=0.075, right=0.99, bottom=0.16, top=0.97, wspace=0.24)
    logcf = data.log_cf

    for i in range(len(logcf)):
        a.plot(
            [logcf[i]] * 2,
            [data.envelope_lo[i], data.envelope_hi[i]],
            color=ENVELOPE_COLOR,
            lw=4.5,
            solid_capstyle="butt",
            zorder=0,
        )
    spec = [
        (FIDUCIAL, FIDUCIAL_COLOR, "o", 4.3, "FIR (Fig. 2A)"),
        (MULLANEY, MULLANEY_COLOR, "^", 4.3, "FIR (Mullaney et al. 2011 AGN SED)"),
        (
            SYMEONIDIS,
            SYMEONIDIS_COLOR,
            "D",
            3.6,
            "FIR (Symeonidis et al. 2016 AGN SED)",
        ),
    ]
    handles = []
    for k, (name, color, marker, ms, label) in enumerate(spec):
        handles.append(
            a.errorbar(
                logcf + (k - 1) * 0.008,
                data.sfr[name],
                yerr=[data.lo[name], data.hi[name]],
                fmt=marker + "-",
                color=color,
                ms=ms,
                lw=1.15,
                capsize=2.2,
                elinewidth=0.9,
                zorder=3 - 0.1 * k,
                label=label,
            )
        )
    handles.append(
        Line2D(
            [],
            [],
            color=ENVELOPE_COLOR,
            lw=4.5,
            label="FIR (free torus SED, range of best fits)",
        )
    )
    a.set_yscale("log")
    a.set_ylim(3.6, 260)
    a.yaxis.set_major_locator(FixedLocator([5, 10, 20, 50, 100, 200]))
    a.set_yticklabels(["5", "10", "20", "50", "100", "200"])
    a.yaxis.set_minor_formatter(NullFormatter())
    a.set_xlim(0.12, -0.64)
    a.xaxis.set_major_locator(FixedLocator([0.0, -0.2, -0.4, -0.6]))
    a.set_xlabel(r"$\log \mathrm{CF}_{\rm hot-dust}$")
    a.set_ylabel(r"$\mathrm{SFR}\ (M_\odot\,\mathrm{yr}^{-1})$")
    a.legend(
        handles=handles,
        fontsize=7.0,
        loc="lower left",
        bbox_to_anchor=(0.01, 0.01),
        handlelength=1.4,
        frameon=False,
    )
    _finish(a, "A")

    xg = np.logspace(np.log10(6), np.log10(400), 300)
    g, sc = garn_best_av(xg, log_mstar=log_mstar)
    b.fill_between(xg, g - sc, g + sc, color="#BFC5CB", alpha=0.42, lw=0, zorder=0)
    b.plot(xg, g, color="#777777", lw=1.4, ls=(0, (5, 3)), zorder=1)
    b.errorbar(
        data.sfr[FIDUCIAL],
        data.av[FIDUCIAL],
        xerr=[data.lo[FIDUCIAL], data.hi[FIDUCIAL]],
        yerr=[data.av_lo, data.av_hi],
        fmt="o-",
        color="#202020",
        mfc="#202020",
        mec="white",
        ms=5.3,
        lw=1.2,
        capsize=2.0,
        elinewidth=0.9,
        zorder=4,
    )
    for name, color, marker, ms in (
        (MULLANEY, MULLANEY_COLOR, "^", 5.0),
        (SYMEONIDIS, SYMEONIDIS_COLOR, "D", 4.4),
    ):
        b.plot(
            data.sfr[name],
            data.av[name],
            marker + "-",
            color=color,
            ms=ms,
            lw=1.2,
            mec="white",
            mew=0.5,
            zorder=3,
        )
    b.set_xscale("log")
    b.set_xlim(260, 7.5)
    b.set_ylim(0.0, 3.0)
    b.xaxis.set_major_locator(FixedLocator([10, 15, 20, 30, 50, 100, 200]))
    b.set_xticklabels(["10", "15", "20", "30", "50", "100", "200"])
    b.xaxis.set_minor_formatter(NullFormatter())
    b.set_xlabel(r"SFR ($M_\odot$ yr$^{-1}$)")
    b.set_ylabel(r"$A_V^{\rm eff}$ (mag)")
    legend_handles = [
        Line2D([], [], color="#202020", marker="o", ms=5.3, mec="white"),
        Line2D([], [], color=MULLANEY_COLOR, marker="^", ms=5.0, mec="white", mew=0.5),
        Line2D(
            [], [], color=SYMEONIDIS_COLOR, marker="D", ms=4.4, mec="white", mew=0.5
        ),
        (
            Patch(fc="#BFC5CB", alpha=0.42),
            Line2D([], [], color="#777777", ls=(0, (5, 3)), lw=1.4),
        ),
    ]
    legend_labels = [
        "Canonical (Fig. 3)",
        "Mullaney et al. (2011)",
        "Symeonidis et al. (2016)",
        garn_best_label(log_mstar),
    ]
    b.legend(
        legend_handles,
        legend_labels,
        handler_map={tuple: HandlerTuple(ndivide=1)},
        loc="lower left",
        bbox_to_anchor=(0.01, 0.01),
        fontsize=7.0,
        handlelength=2.3,
        labelspacing=0.45,
        frameon=False,
    )
    _finish(b, "B")

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path

"""Figure 3: A_V^eff vs SFR_FIR."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator

from hotdust_clock.attenuation import Sequence, av_with_linear_ends, garn_best_av
from hotdust_clock.figures.style import INK, apply_style, garn_best_label, tex_bold


def fig3_ylim(oii: Sequence, fir: Sequence) -> tuple[float | None, float | None]:
    """Fig. 3 y-limits: 0.6 when no A_V lower error bar would fall below
    0.62, and an upper limit rounded up to 0.05 only when an upper error bar
    exceeds 2.9; ``None`` keeps the default of ``render_fig3``."""
    _cf, aval, alo, ahi = av_with_linear_ends(oii, fir)
    lo_min = float(np.min(np.asarray(aval, dtype=float) - np.asarray(alo, dtype=float)))
    hi_max = float(np.max(np.asarray(aval, dtype=float) + np.asarray(ahi, dtype=float)))
    ylim_lo = 0.6 if lo_min > 0.62 else None
    ylim_hi = None if hi_max <= 2.9 else float(np.ceil(hi_max * 20.0) / 20.0)
    return ylim_lo, ylim_hi


def render_fig3(
    oii: Sequence,
    fir: Sequence,
    path: Path,
    *,
    usetex: bool,
    layout=None,
    log_mstar: float,
    cf_stat: str,
    ylim_lo: float | None = None,
    ylim_hi: float | None = None,
) -> Path:
    """``cf_stat`` names the statistic of the FIR bin CF coordinates (colour).
    ``ylim_lo``/``ylim_hi`` override the 0.1--2.9 default (estimator B)."""
    apply_style(usetex=usetex)
    cf, aval, alo, ahi = av_with_linear_ends(oii, fir)
    fig, ax = plt.subplots(figsize=(6.6, 5.2))
    x_normal = np.logspace(np.log10(10), np.log10(320), 400)
    a_v_normal, scatter = garn_best_av(x_normal, log_mstar=log_mstar)
    ax.fill_between(
        x_normal,
        a_v_normal - scatter,
        a_v_normal + scatter,
        color="#BFC5CB",
        alpha=0.42,
        lw=0,
        zorder=0,
    )
    ax.plot(x_normal, a_v_normal, color="#777777", lw=1.7, ls=(0, (5, 3)), zorder=1)
    norm = Normalize(vmin=float(cf.min()), vmax=float(cf.max()))
    cmap = plt.get_cmap("viridis")
    sequence = np.argsort(cf)[::-1]
    ax.plot(
        fir.sfr[sequence],
        aval[sequence],
        color=INK,
        lw=0.9,
        alpha=0.45,
        zorder=2,
    )
    # Guide arrow mirrored into the empty right-middle area (below the Garn &
    # Best band, clear of the points), still pointing along the sequence from
    # high SFR/high A_V toward low SFR/low A_V; it is not a measurement.
    arrow_tail = (0.595, 0.505)
    arrow_tip = (0.855, 0.210)
    ax.annotate(
        "",
        xy=arrow_tip,
        xytext=arrow_tail,
        xycoords="axes fraction",
        arrowprops=dict(
            arrowstyle="simple,tail_width=1.0,head_width=1.7,head_length=1.1",
            mutation_scale=28,
            facecolor="#B3BCC4",
            edgecolor="none",
            lw=0,
            alpha=1.0,
        ),
        zorder=1.5,
    )
    # Label inside the wide shaft, same-family darker tone, bold like Fig. 1
    # (tex_bold -> \textbf under usetex); centred on the rectangular shaft
    # section (not the head-inclusive bbox), parallel to the shaft. The colorbar
    # steals ~8% of the axes width, so the on-screen shaft angle is ~38.4 deg,
    # not the naive full-width 36 deg.
    # (slope/size/x unchanged) to clear the Garn & Best band. Text rotation is
    # NOT hardcoded: it is set after the final layout from the display-space
    # shaft vector (see below), so the label is exactly parallel to the arrow.
    txt = ax.text(
        0.694,
        0.393,
        tex_bold("Evolution"),
        transform=ax.transAxes,
        ha="center",
        va="center",
        rotation=0.0,  # placeholder; exact shaft angle assigned post-layout
        rotation_mode="anchor",
        fontsize=12.5,
        color="#4B5964",
    )
    for xx_, yy_, xl, xh, yl, yh, cfi in zip(
        fir.sfr, aval, fir.lo, fir.hi, alo, ahi, cf, strict=True
    ):
        color = cmap(norm(cfi))
        ax.errorbar(
            xx_,
            yy_,
            xerr=[[xl], [xh]],
            yerr=[[yl], [yh]],
            fmt="o",
            ms=6.7,
            mfc=color,
            mec="white",
            mew=0.7,
            ecolor=color,
            elinewidth=1.0,
            capsize=2.4,
            zorder=3,
        )
    sm = ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, pad=0.025, fraction=0.055)
    cbar.set_label(cf_stat + r" $\log\mathrm{CF}_{\rm hot-dust}$", fontsize=10.5)
    cbar.ax.tick_params(labelsize=9, length=3)
    ax.set_xscale("log")
    ax.set_xlim(250, 10)  # X-REVERSED: high SFR left, low SFR right
    ax.set_ylim(
        0.1 if ylim_lo is None else ylim_lo, 2.9 if ylim_hi is None else ylim_hi
    )
    ax.xaxis.set_major_locator(FixedLocator([15, 20, 30, 50, 100, 200]))
    ax.set_xticklabels(["15", "20", "30", "50", "100", "200"])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel(
        r"Intrinsic SFR $\equiv \mathrm{SFR}_{\rm FIR}$ "
        r"($M_\odot\,\mathrm{yr}^{-1}$)"
    )
    ax.set_ylabel(r"$A_V^{\rm eff}\ (\mathrm{mag})$")
    quasar_handle = Line2D(
        [0],
        [0],
        color=INK,
        lw=1.0,
        marker="o",
        markersize=6.8,
        markerfacecolor=cmap(norm(float(np.median(cf)))),
        markeredgecolor="white",
        markeredgewidth=0.7,
    )
    normal_band_handle = Patch(facecolor="#BFC5CB", edgecolor="none", alpha=0.42)
    normal_line_handle = Line2D([0], [0], color="#777777", lw=1.7, ls=(0, (5, 3)))
    ax.legend(
        handles=[quasar_handle, (normal_band_handle, normal_line_handle)],
        labels=[
            "Quasar hosts",
            garn_best_label(log_mstar),
        ],
        handler_map={tuple: HandlerTuple(ndivide=1)},
        loc="lower left",  # X-REVERSED: whitespace mirrored to lower left
        bbox_to_anchor=(0.02, 0.02),
        fontsize=9,
        handlelength=2.2,
    )
    ax.tick_params(which="both", length=4)
    fig.subplots_adjust(left=0.14, right=0.90, bottom=0.14, top=0.97)
    # Exact shaft angle in display space, measured AFTER the final layout. Uses
    # the settled axes bbox (explicit subplots_adjust, no layout manager) rather
    # than canvas.draw(), which would need dvipng under usetex.
    pos = ax.get_position()
    fig_w, fig_h = fig.get_size_inches()
    dx = (arrow_tip[0] - arrow_tail[0]) * pos.width * fig_w
    dy = (arrow_tip[1] - arrow_tail[1]) * pos.height * fig_h
    shaft_deg = float(np.degrees(np.arctan2(dy, dx)))
    txt.set_rotation(shaft_deg)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if layout is not None:
        layout(fig)
    fig.savefig(path)
    plt.close(fig)
    return path

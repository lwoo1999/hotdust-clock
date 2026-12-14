"""Figure 5: z, L_bol and M_BH distributions per [O II] bin."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from hotdust_clock.figures.style import apply_style, panel_label


def bin_median_log_cf(bin_id, log_cf, *, n_bins: int) -> np.ndarray:
    bin_id = np.asarray(bin_id)
    log_cf = np.asarray(log_cf, dtype=float)
    return np.array([np.median(log_cf[bin_id == i]) for i in range(n_bins)])


def render_fig5(
    bin_id,
    redshift,
    log_lbol,
    log_mbh,
    log_cf,
    path: Path,
    *,
    n_bins: int,
    usetex: bool,
    layout=None,
) -> Path:
    """Violins with 5th/50th/95th percentile bars; ticks are bin median log CF."""
    apply_style(usetex=usetex)
    bin_id = np.asarray(bin_id)
    bin_cf = bin_median_log_cf(bin_id, log_cf, n_bins=n_bins)
    fig, axes = plt.subplots(
        3, 1, figsize=(6.2, 6.3), sharex=True, gridspec_kw={"hspace": 0}
    )
    series = [
        (redshift, r"$z$", "#4C78A8"),
        (log_lbol, r"$\log L_{\rm bol}\ (\mathrm{erg\,s^{-1}})$", "#E45756"),
        (log_mbh, r"$\log(M_{\rm BH}/M_\odot)$", "#6A9F58"),
    ]
    for ax, (values, ylabel, color), letter in zip(
        axes, series, ["A", "B", "C"], strict=True
    ):
        groups = [np.asarray(values)[bin_id == i] for i in range(n_bins)]
        vp = ax.violinplot(
            groups,
            positions=np.arange(n_bins),
            widths=0.82,
            showextrema=False,
            showmedians=False,
        )
        for body in vp["bodies"]:
            body.set_facecolor(color)
            body.set_edgecolor(color)
            body.set_alpha(0.30)
            body.set_linewidth(0.9)
        for i, g in enumerate(groups):
            if g.size == 0:
                continue
            q5, med, q95 = np.percentile(g, [5, 50, 95])
            ax.plot(
                [i - 0.26, i + 0.26],
                [med, med],
                color=color,
                lw=1.5,
                solid_capstyle="butt",
                zorder=3,
            )
            ax.plot([i, i], [q5, q95], color=color, lw=1.1, zorder=2)
        ax.set_ylabel(ylabel)
        ax.tick_params(which="both", length=3.2)
        panel_label(ax, letter)
    axes[-1].set_xticks(np.arange(n_bins))
    axes[-1].set_xticklabels(
        [f"{x:.2f}" for x in bin_cf], rotation=35, ha="right", fontsize=9
    )
    axes[-1].set_xlabel(r"Median $\log\mathrm{CF}_{\rm hot-dust}$ of bin")
    fig.subplots_adjust(left=0.17, right=0.98, bottom=0.15, top=0.98, hspace=0)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if layout is not None:
        layout(fig)
    fig.savefig(path)
    plt.close(fig)
    return path

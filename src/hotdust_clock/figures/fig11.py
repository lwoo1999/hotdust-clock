"""Figure 11: robustness of the attenuation-SFR track."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgba
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Polygon
from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator

from hotdust_clock.attenuation import garn_best_av
from hotdust_clock.figures.axes import padded_lim
from hotdust_clock.figures.style import apply_style, garn_best_label, panel_label

CANONICAL = "#202020"
ENERGY = "#D55E00"
C_COLOR = "#7B3294"
R_COLOR = "#008A8A"
NULL = "#326DA8"
# The canonical track keeps grey error-bar caps, as in the published figure.
CANONICAL_CAPS = "#666666"
REFERENCE_BAND = "#BFC5CB"
REFERENCE_LINE = "#777777"


@dataclass(frozen=True)
class Track:
    """One SFR-attenuation track, with optional asymmetric errors."""

    x: np.ndarray
    y: np.ndarray
    xlo: np.ndarray | None = None
    xhi: np.ndarray | None = None
    ylo: np.ndarray | None = None
    yhi: np.ndarray | None = None


@dataclass(frozen=True)
class Fig11Data:
    """Everything the two panels draw."""

    canonical: Track
    energy: Track
    c_low: Track
    c_high: Track
    r_low: Track
    r_high: Track
    null_log_sfr: np.ndarray
    null_av: np.ndarray
    null_regions: list[dict]
    alternatives: tuple[tuple[str, Track], ...]


def null_truth_label(usetex: bool) -> str:
    """Legend entry of the reference relation in the null panel."""
    amp = r"\&" if usetex else "&"
    return rf"Garn {amp} Best null truth; $\pm1\sigma$ scatter"


def _curve(
    ax, track: Track, *, color, marker, lw, ms, filled=True, zorder=3, caps=None
):
    container = ax.errorbar(
        track.x,
        track.y,
        xerr=None
        if track.xlo is None
        else [np.asarray(track.xlo), np.asarray(track.xhi)],
        yerr=None
        if track.ylo is None
        else [np.asarray(track.ylo), np.asarray(track.yhi)],
        fmt=marker + "-",
        color=color,
        ms=ms,
        lw=lw,
        capsize=2.2,
        elinewidth=0.85,
        mfc=color if filled else "white",
        mec="white" if filled else color,
        mew=0.6 if filled else 1.1,
        zorder=zorder,
    )
    if caps is not None:
        for cap in container[1]:
            cap.set_markeredgecolor(caps)


def _envelope(ax, low: Track, high: Track, *, color, fill, alpha, linestyle, zorder):
    ax.fill(
        np.concatenate([low.x, high.x[::-1]]),
        np.concatenate([low.y, high.y[::-1]]),
        facecolor=fill,
        edgecolor="none",
        alpha=alpha,
        lw=0,
        zorder=zorder,
    )
    for track in (low, high):
        ax.plot(
            track.x,
            track.y,
            color=color,
            lw=1.35,
            ls=linestyle,
            zorder=zorder + 0.1,
        )


def _ellipse(ax, region: dict) -> None:
    centre = np.asarray(region["center"], dtype=float)
    cov = np.asarray(region["covariance"], dtype=float)
    radius_squared = float(region["radius_squared"])
    eig, vec = np.linalg.eigh(cov)
    angle = np.linspace(0, 2 * np.pi, 361)
    circle = np.stack([np.cos(angle), np.sin(angle)])
    # Same grouping as the production expression, so the vertices agree.
    points = (
        centre[:, None] + np.sqrt(radius_squared) * vec @ np.diag(np.sqrt(eig)) @ circle
    )
    ax.add_patch(
        Polygon(
            np.column_stack([10.0 ** points[0], points[1]]),
            closed=True,
            facecolor=to_rgba(NULL, 0.08),
            edgecolor=to_rgba(NULL, 0.85),
            lw=0.9,
            zorder=1.2,
        )
    )


def _reference(ax, log_mstar: float, grid: np.ndarray) -> None:
    median, scatter = garn_best_av(grid, log_mstar=log_mstar)
    ax.fill_between(
        grid,
        median - scatter,
        median + scatter,
        color=REFERENCE_BAND,
        alpha=0.42,
        lw=0,
        zorder=0,
    )
    ax.plot(grid, median, color=REFERENCE_LINE, lw=1.7, ls=(0, (5, 3)), zorder=1)


def _style_axes(ax) -> None:
    ax.set_xscale("log")
    ax.set_ylabel(r"$A_V^{\rm eff}\ (\mathrm{mag})$")
    ax.xaxis.set_major_locator(FixedLocator([10, 15, 20, 30, 50, 100, 200, 300]))
    ax.set_xticklabels(["10", "15", "20", "30", "50", "100", "200", "300"])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.tick_params(which="both", length=4)


def _limits(*tracks: Track, null_log_sfr=None, null_av=None):
    """Limits from every drawn coordinate, then widened for the null cloud.

    The coordinate set is the one the plotted artists actually span, errors
    included; the null cloud sits outside it, so the limits are widened to
    hold all its draws with a four per cent margin.
    """
    xs, ys = [], []
    for track in tracks:
        x = np.asarray(track.x, dtype=float)
        y = np.asarray(track.y, dtype=float)
        xs.append(x)
        ys.append(y)
        if track.xlo is not None:
            xs.extend(
                [
                    x - np.asarray(track.xlo, dtype=float),
                    x + np.asarray(track.xhi, dtype=float),
                ]
            )
            ys.extend(
                [
                    y - np.asarray(track.ylo, dtype=float),
                    y + np.asarray(track.yhi, dtype=float),
                ]
            )
    lo, hi = padded_lim(np.concatenate(xs), log=True, pad=0.06)
    ylo, yhi = padded_lim(np.concatenate(ys), pad=0.06)
    if null_log_sfr is not None:
        draws = 10.0 ** np.asarray(null_log_sfr, dtype=float).ravel()
        hi = max(hi, float(draws.max()) * 1.04)
        lo = min(lo, float(draws.min()) * 0.96)
    if null_av is not None:
        yhi = max(yhi, float(np.max(null_av)) + 0.09)
    return (hi, lo), (ylo, yhi)


def render_fig11(
    data: Fig11Data,
    path: Path,
    *,
    log_mstar: float,
    usetex: bool,
    layout=None,
) -> Path:
    """Top panel: energy balance, its sensitivity ranges and the null cloud.

    Bottom panel: the three alternative sequences. Both panels share the same
    limits, with star-formation rate increasing to the left.
    """
    apply_style(usetex=usetex)
    fig, (upper, lower) = plt.subplots(
        2, 1, figsize=(6.2, 8.8), sharex=True, sharey=True
    )
    grid = np.logspace(np.log10(1), np.log10(2000), 600)
    for ax in (upper, lower):
        _reference(ax, log_mstar, grid)
        _style_axes(ax)

    _curve(
        upper,
        data.canonical,
        color=CANONICAL,
        marker="o",
        lw=1.5,
        ms=6.2,
        caps=CANONICAL_CAPS,
    )
    _envelope(
        upper,
        data.c_low,
        data.c_high,
        color=C_COLOR,
        fill=C_COLOR,
        alpha=0.14,
        linestyle="--",
        zorder=1.5,
    )
    _envelope(
        upper,
        data.r_low,
        data.r_high,
        color=R_COLOR,
        fill="#BEE3E3",
        alpha=0.45,
        linestyle="-.",
        zorder=1.7,
    )
    log_sfr = np.asarray(data.null_log_sfr, dtype=float)
    av = np.asarray(data.null_av, dtype=float)
    for b, region in enumerate(data.null_regions):
        upper.scatter(
            10.0 ** log_sfr[:, b],
            av[:, b],
            s=1.5,
            color=NULL,
            alpha=0.11,
            edgecolors="none",
            zorder=1.1,
            rasterized=True,
        )
        _ellipse(upper, region)
    _curve(
        upper,
        data.energy,
        color=ENERGY,
        marker="D",
        lw=1.7,
        ms=6.5,
        filled=False,
        zorder=3.1,
    )
    upper.legend(
        handles=[
            Line2D([], [], color=CANONICAL, marker="o", ms=6.2, mec="white"),
            Line2D(
                [],
                [],
                color=ENERGY,
                marker="D",
                ms=6.5,
                mfc="white",
                mec=ENERGY,
                mew=1.1,
            ),
            (
                Patch(fc=C_COLOR, alpha=0.14),
                Line2D([], [], color=C_COLOR, ls="--", lw=1.35),
            ),
            (
                Patch(fc="#BEE3E3", alpha=0.45),
                Line2D([], [], color=R_COLOR, ls="-.", lw=1.35),
            ),
            (Patch(fc=NULL, alpha=0.12), Line2D([], [], color=NULL, lw=0.9)),
            (
                Patch(fc=REFERENCE_BAND, alpha=0.42),
                Line2D([], [], color=REFERENCE_LINE, ls=(0, (5, 3)), lw=1.7),
            ),
        ],
        labels=[
            "Canonical (Fig. 3)",
            r"Energy balance ($c=2$, $r=0.5$)",
            r"$c=1$--$2.55$ at $r=0.5$",
            r"$r=0$--$1.5$ at $c=2$",
            r"Null MC: 1,000 draws; 68\% joint regions",
            null_truth_label(usetex),
        ],
        handler_map={tuple: HandlerTuple(ndivide=1)},
        loc="lower left",
        bbox_to_anchor=(0.02, 0.02),
        fontsize=9,
        handlelength=2.3,
        labelspacing=0.45,
        frameon=False,
    )
    panel_label(upper, "A")

    _curve(
        lower,
        data.canonical,
        color=CANONICAL,
        marker="o",
        lw=1.5,
        ms=6.2,
        caps=CANONICAL_CAPS,
    )
    colours = ("tab:blue", "tab:green", "tab:red")
    handles = [
        Line2D(
            [],
            [],
            color=CANONICAL,
            lw=1.5,
            marker="o",
            ms=6.2,
            mec="white",
            label="Canonical (Fig. 3)",
        )
    ]
    for (label, track), colour in zip(data.alternatives, colours, strict=True):
        _curve(lower, track, color=colour, marker="s", lw=1.3, ms=5.6)
        handles.append(
            Line2D(
                [],
                [],
                color=colour,
                lw=1.3,
                marker="s",
                ms=5.6,
                mec="white",
                label=label,
            )
        )
    handles.append(
        (
            Patch(fc=REFERENCE_BAND, edgecolor="none", alpha=0.42),
            Line2D([], [], color=REFERENCE_LINE, lw=1.7, ls=(0, (5, 3))),
        )
    )
    labels = [handle.get_label() for handle in handles[:-1]]
    labels.append(garn_best_label(log_mstar))
    lower.legend(
        handles=handles,
        labels=labels,
        handler_map={tuple: HandlerTuple(ndivide=1)},
        loc="lower left",
        bbox_to_anchor=(0.02, 0.02),
        fontsize=9.5,
        handlelength=2.0,
        frameon=False,
    )
    panel_label(lower, "B")
    lower.set_xlabel(r"$\mathrm{SFR}\ (M_\odot\,\mathrm{yr}^{-1})$")

    tracks = (
        data.canonical,
        data.energy,
        data.c_low,
        data.c_high,
        data.r_low,
        data.r_high,
        *(track for _, track in data.alternatives),
    )
    xlim, ylim = _limits(*tracks, null_log_sfr=data.null_log_sfr, null_av=data.null_av)
    for ax in (upper, lower):
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
    fig.subplots_adjust(left=0.14, right=0.98, bottom=0.075, top=0.975, hspace=0.06)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if layout is not None:
        layout(fig)
    fig.savefig(path)
    plt.close(fig)
    return path

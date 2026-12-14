"""Figure 10: robustness of the SFR sequences.

Two panels:

- Panel A: baseline z-corrected [O II] and FIR sequences, the FIR matched
  sample and the narrow-[Ne V] ratio sensitivity band.
- Panel B: the two redshift half-samples, both shown WITHOUT any redshift
  correction.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from matplotlib.ticker import FixedFormatter, FixedLocator, NullFormatter

from hotdust_clock.attenuation import Sequence
from hotdust_clock.figures.axes import padded_lim
from hotdust_clock.figures.style import FIR, GREY, OII, apply_style, panel_label


def _collect(seqs) -> tuple[list, list]:
    xs, ys = [], []
    for seq in seqs:
        if seq is None:
            continue
        xs.append(np.asarray(seq.log_cf, dtype=float))
        ys.extend((seq.sfr, seq.sfr - seq.lo, seq.sfr + seq.hi))
    return xs, ys


def _plain_log_ticks(ax) -> None:
    """Label a short log y-range at 1-2-5 values when it holds <2 decades."""
    lo, hi = ax.get_ylim()
    cand = [m * 10**e for e in range(-1, 5) for m in (1, 2, 5)]
    ticks = [t for t in cand if lo <= t <= hi]
    if len(ticks) >= 2:
        ax.yaxis.set_major_locator(FixedLocator(ticks))
        ax.yaxis.set_major_formatter(FixedFormatter([f"{t:g}" for t in ticks]))
        ax.yaxis.set_minor_formatter(NullFormatter())


def split_label(z_split: float | None) -> str:
    """Legend text for the redshift split: two decimals, display only.

    The halves are cut at the exact ``z_split``; only the label is rounded.
    """
    return f"{1.54 if z_split is None else float(z_split):.2f}"


def render_fig10(
    oii: Sequence,
    fir: Sequence,
    path: Path,
    *,
    usetex: bool,
    layout=None,
    w3q: Sequence | None = None,
    matched: Sequence | None = None,
    z_low: Sequence | None = None,
    z_high: Sequence | None = None,
    r_cf=None,
    r_lo=None,
    r_hi=None,
    z_split: float | None = None,
    fir_all: Sequence | None = None,
) -> Path:
    apply_style(usetex=usetex)
    fig, axes = plt.subplots(2, 1, figsize=(5.6, 6.9), sharex=True)
    ax_a, ax_b = axes

    handles_a = [
        ax_a.errorbar(
            oii.log_cf,
            oii.sfr,
            yerr=[oii.lo, oii.hi],
            fmt="o-",
            color="#85B8DC",
            ms=5.0,
            lw=1.4,
            capsize=2.2,
            elinewidth=0.9,
            label=r"$[\mathrm{O\,II}]\ r=0.5$",
        )
    ]
    if r_cf is not None and r_lo is not None and r_hi is not None:
        order = np.argsort(r_cf)
        ax_a.fill_between(
            r_cf[order],
            r_lo[order],
            r_hi[order],
            color=OII,
            alpha=0.18,
            lw=0,
            zorder=1,
        )
        for edge in (r_lo, r_hi):
            ax_a.plot(
                r_cf[order], edge[order], "-", color=OII, lw=1.0, alpha=0.75, zorder=2
            )
        handles_a.append(
            Patch(
                facecolor=OII,
                edgecolor="none",
                alpha=0.18,
                label=r"$[\mathrm{O\,II}]\ r=0$--$1.5$",
            )
        )
    handles_a.append(
        ax_a.errorbar(
            fir.log_cf,
            fir.sfr,
            yerr=[fir.lo, fir.hi],
            fmt="o-",
            color="#EFA694",
            ms=5.0,
            lw=1.4,
            capsize=2.2,
            elinewidth=0.9,
            label="FIR (full sample, redshift-adjusted)",
        )
    )
    if matched is not None:
        handles_a.append(
            ax_a.errorbar(
                matched.log_cf,
                matched.sfr,
                yerr=[matched.lo, matched.hi],
                fmt="o",
                mfc="none",
                mec=FIR,
                ecolor=FIR,
                ms=4.5,
                capsize=2,
                elinewidth=0.8,
                label=r"FIR ($0.8<z<1.3$ subset)",
            )
        )
    if w3q is not None:
        handles_a.append(
            ax_a.errorbar(
                w3q.log_cf,
                w3q.sfr,
                yerr=[w3q.lo, w3q.hi],
                fmt="o",
                mfc="none",
                mec=OII,
                ecolor=OII,
                ms=5.5,
                capsize=2,
                elinewidth=0.8,
                label=r"$[\mathrm{O\,II}]$, W3 $\mathrm{SNR}\geq3$",
            )
        )
    xs_a, ys_a = _collect((oii, fir, matched, w3q))
    if r_cf is not None and r_lo is not None and r_hi is not None:
        xs_a.append(np.asarray(r_cf, dtype=float))
        ys_a.extend((np.asarray(r_lo, dtype=float), np.asarray(r_hi, dtype=float)))
    ax_a.set_yscale("log")
    ax_a.set_ylim(*padded_lim(np.concatenate(ys_a), log=True, pad=0.12))
    ax_a.legend(
        handles=handles_a,
        fontsize=8,
        loc="center left",
        bbox_to_anchor=(0.03, 0.48),
        ncol=1,
        handlelength=1.4,
        frameon=False,
    )
    ax_a.set_ylabel(r"$\mathrm{SFR}\ (M_\odot\,\mathrm{yr}^{-1})$")
    panel_label(ax_a, "A")

    z_txt = split_label(z_split)
    handles_b = []
    if fir_all is not None:
        order_all = np.argsort(fir_all.log_cf)
        handles_b.append(
            ax_b.plot(
                fir_all.log_cf[order_all],
                fir_all.sfr[order_all],
                "-",
                color=GREY,
                lw=1.1,
                alpha=0.85,
                zorder=2,
                label="FIR (full sample)",
            )[0]
        )
    for seq, lab, mk, col in (
        (z_low, rf"FIR ($z<{z_txt}$)", "o", OII),
        (z_high, rf"FIR ($z>{z_txt}$)", "s", FIR),
    ):
        if seq is None:
            continue
        handles_b.append(
            ax_b.errorbar(
                seq.log_cf,
                seq.sfr,
                yerr=[seq.lo, seq.hi],
                fmt=mk + "-",
                mfc="none",
                mec=col,
                ecolor=col,
                color=col,
                ms=5.4,
                lw=0.8,
                capsize=2,
                elinewidth=0.8,
                label=lab,
            )
        )
    xs_b, ys_b = _collect((z_low, z_high, fir_all))
    ax_b.set_yscale("log")
    if ys_b:
        ax_b.set_ylim(*padded_lim(np.concatenate(ys_b), log=True, pad=0.12))
        _plain_log_ticks(ax_b)
    if handles_b:
        ax_b.legend(
            handles=handles_b,
            fontsize=8,
            loc="upper right",
            bbox_to_anchor=(0.97, 0.97),
            ncol=1,
            handlelength=1.4,
            frameon=False,
        )
    ax_b.set_ylabel(r"$\mathrm{SFR}\ (M_\odot\,\mathrm{yr}^{-1})$")
    ax_b.set_xlabel(r"$\log \mathrm{CF}_{\rm hot-dust}$")
    panel_label(ax_b, "B")

    for ax in axes:
        ax.tick_params(which="both", length=3.5)
    xs_all = xs_a + xs_b
    if xs_all:
        ax_b.set_xlim(*padded_lim(np.concatenate(xs_all), reverse=True, pad=0.12))
    fig.subplots_adjust(left=0.16, right=0.97, bottom=0.09, top=0.98, hspace=0.12)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if layout is not None:
        layout(fig)
    fig.savefig(path)
    plt.close(fig)
    return path

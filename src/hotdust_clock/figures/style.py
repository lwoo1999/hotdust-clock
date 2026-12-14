"""Shared figure style: Palatino through ``mathpazo`` when TeX is used."""

from __future__ import annotations

import matplotlib as mpl

OII = "#2878B5"
FIR = "#D95F4B"
PURPLE = "#7656A3"
GREY = "#777777"
INK = "#20252B"
BROWN = "#A66A2C"


def apply_style(*, usetex: bool) -> None:
    mpl.rcParams.update(
        {
            "text.usetex": usetex,
            "font.family": "serif",
            "font.serif": ["Palatino"],
            "font.size": 13,
            "text.latex.preamble": r"\usepackage{mathpazo}" if usetex else "",
            "axes.linewidth": 0.8,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "legend.frameon": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.bbox": "tight",
        }
    )


def tex_bold(text: str) -> str:
    if mpl.rcParams["text.usetex"]:
        return rf"\textbf{{{text}}}"
    return text


def garn_best_label(log_mstar: float) -> str:
    amp = r"\&" if mpl.rcParams["text.usetex"] else "&"
    return (
        rf"Garn {amp} Best: $\log M_\star={log_mstar:.2f}$"
        "\n"
        r"evolution model, median $\pm1\sigma$"
    )


def panel_label(ax, label) -> None:
    kwargs = dict(transform=ax.transAxes, ha="left", va="top", fontsize=14)
    if mpl.rcParams["text.usetex"]:
        ax.text(0.02, 0.96, rf"\textbf{{{label}}}", **kwargs)
    else:
        ax.text(0.02, 0.96, str(label), fontweight="bold", **kwargs)

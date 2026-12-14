"""Figure 1: schematic of the hot-dust clock (illustrative curves, no data)."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from hotdust_clock.figures.style import BROWN, FIR, INK, apply_style, tex_bold

# The schematic's random accretion episodes are drawn from a fixed seed so the
# figure is reproducible; it has no physical meaning.
SCHEMATIC_SEED = 27


def schematic_curves(seed: int):
    """Return ``(t, activity, cf)`` on a 6000-point evolutionary-time grid."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 1.0, 6000)
    activity = np.full_like(t, 0.012)
    centers = []
    c = 0.092
    while c < 0.955:
        centers.append(c)
        c += rng.uniform(0.012, 0.031)
    for cen in centers:
        envelope = 1.0 if cen < 0.80 else 0.27 * np.exp(-(cen - 0.80) / 0.05)
        amp = envelope * rng.uniform(0.55, 1.15)
        width = rng.uniform(0.0022, 0.0065)
        episode = amp * np.exp(-0.5 * ((t - cen) / width) ** 2)
        activity = np.maximum(activity, episode)
    cf = np.ones_like(t)
    decline = (t > 0.08) & (t < 0.94)
    u = (t[decline] - 0.08) / (0.94 - 0.08)
    cf[decline] = 1.0 - (3.0 * u**2 - 2.0 * u**3)
    cf[t >= 0.94] = 0.0
    return t, activity, cf


def render_fig1(path: Path, *, usetex: bool, layout=None) -> Path:
    apply_style(usetex=usetex)
    t, activity, cf = schematic_curves(SCHEMATIC_SEED)
    fig, axes = plt.subplots(
        2,
        1,
        figsize=(10.4, 5.7),
        sharex=True,
        gridspec_kw={"height_ratios": [1.28, 1.0], "hspace": 0.06},
    )
    ax1, ax2 = axes
    phases = [
        (0.00, 0.08, "", "#ECEFF1", 0.58),
        (0.08, 0.36, "Obscured phase", "#F5E4C9", 0.45),
        (0.36, 0.80, "Unobscured phase", "#A9CDE9", 0.80),
        (0.80, 1.00, "Fading / off", "#ECEFF1", 0.58),
    ]
    for left, right, _, color, alpha in phases:
        for ax in axes:
            ax.axvspan(left, right, color=color, alpha=alpha, lw=0, zorder=0)
    phase_label_colors = ["#B98A45", "#5E93C2", "#98A4AE"]
    for (left, right, label, _, _), lab_color in zip(
        phases[1:], phase_label_colors, strict=True
    ):
        ax1.text(
            0.5 * (left + right),
            0.93,
            tex_bold(label),
            transform=ax1.get_xaxis_transform(),
            ha="center",
            va="center",
            fontsize=15,
            color=lab_color,
        )
    ax1.text(
        0.04,
        0.965,
        tex_bold("Non-active phase"),
        transform=ax1.get_xaxis_transform(),
        rotation=90,
        ha="center",
        va="top",
        fontsize=15,
        color="#98A4AE",
    )
    threshold = 0.32
    ax1.fill_between(t, 0, activity, color=FIR, alpha=0.20, lw=0, zorder=2)
    ax1.plot(t, activity, color=FIR, lw=1.15, zorder=3)
    ax1.axhline(threshold, color=INK, lw=1.0, ls=(0, (5, 3)), zorder=4)
    ax1.text(
        0.998,
        threshold + 0.025,
        "Quasar luminosity threshold",
        ha="right",
        va="bottom",
        fontsize=9.5,
        color=INK,
    )
    ax1.text(
        0.36,
        0.55,
        "rapid flickering episodes",
        ha="center",
        va="center",
        fontsize=10,
        color=FIR,
        zorder=5,
        bbox=dict(
            boxstyle="round,pad=0.35", facecolor="white", edgecolor="none", alpha=0.85
        ),
    )
    ax1.set_ylim(0, 1.34)
    ax1.set_yticks([])
    ax1.set_ylabel("Instantaneous\nAGN activity")
    t_clock = t[t >= 0.08]
    cf_clock = cf[t >= 0.08]
    ax2.fill_between(t_clock, 0, cf_clock, color=BROWN, alpha=0.22, lw=0, zorder=2)
    ax2.plot(t_clock, cf_clock, color=BROWN, lw=2.4, zorder=3)
    ax2.text(
        0.52,
        0.62,
        "slow clearing: the hot-dust clock",
        ha="left",
        va="center",
        fontsize=10,
        color="#7A481A",
        zorder=5,
        bbox=dict(
            boxstyle="round,pad=0.35", facecolor="white", edgecolor="none", alpha=0.85
        ),
    )
    ax2.set_ylim(-0.03, 1.08)
    ax2.set_yticks([])
    ax2.set_ylabel("Hot-dust covering factor")
    ax2.set_xlabel("Evolutionary time")
    ax2.set_xticks([])
    for ax in axes:
        ax.set_xlim(0, 1)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(length=3.5)
    ax1.spines["bottom"].set_visible(False)
    ax1.tick_params(axis="x", bottom=False)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if layout is not None:
        layout(fig)
    fig.savefig(path)
    plt.close(fig)
    return path

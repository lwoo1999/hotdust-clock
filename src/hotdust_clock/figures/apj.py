"""Print layout of the published (ApJ Letters, two-column) figures.

Each figure module draws its figure; the functions here then set the printed
size, the font sizes (axis labels 8.2 pt, tick labels 7.8 pt, legends and
annotations 7.0 pt) and a few figure-specific placements. They change only
the appearance: ``apply_print_geometry`` checks that every plotted value
(points, curves, images, colour scales, axis limits) is unchanged.

``LAYOUTS`` maps the renderer name used in ``hotdust_clock.reproduce`` to the
hook passed as ``layout=`` to that renderer.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from functools import partial

import numpy as np


def numeric_fingerprint(fig) -> str:
    """sha256 over the axis limits and the data of every plotted artist."""
    arrays = []
    for ax in fig.axes:
        arrays.extend([np.asarray(ax.get_xlim()), np.asarray(ax.get_ylim())])
        arrays.extend(np.asarray(line.get_xydata()) for line in ax.lines)
        for collection in ax.collections:
            arrays.append(np.asarray(collection.get_offsets()))
            arrays.extend(np.asarray(path.vertices) for path in collection.get_paths())
            if collection.get_array() is not None:
                arrays.append(np.asarray(collection.get_array()))
        for image in ax.images:
            arrays.append(np.asarray(image.get_array()))
            arrays.append(np.asarray(image.get_clim()))
        for patch in ax.patches:
            if hasattr(patch, "get_xy"):
                arrays.append(np.asarray(patch.get_xy()))
            elif hasattr(patch, "get_center"):
                arrays.append(np.asarray(patch.get_center()))
                arrays.append(np.asarray(patch.get_radius()))
            else:
                arrays.append(np.asarray(patch.get_path().vertices))
    digest = hashlib.sha256()
    for array in arrays:
        contiguous = np.ascontiguousarray(array)
        digest.update(str(contiguous.shape).encode())
        digest.update(contiguous.tobytes())
    return digest.hexdigest()


def apply_print_geometry(fig, size: tuple[float, float], margins: dict) -> str:
    """Printed size, font sizes and margins; returns the numeric fingerprint."""
    before = numeric_fingerprint(fig)
    fig.set_size_inches(*size)
    for parent in fig.axes:
        for ax in (parent, *parent.child_axes):
            ax.xaxis.label.set_size(8.2)
            ax.yaxis.label.set_size(8.2)
            ax.title.set_size(8.0)
            ax.tick_params(which="both", labelsize=7.8)
            for axis in (ax.xaxis, ax.yaxis):
                for label in axis.get_ticklabels():
                    label.set_fontsize(7.8)
        # ``ax`` is the last of ``parent`` and its child axes, as in the
        # layout used for the published figures.
        for text in ax.texts:
            text.set_fontsize(8.2 if text.get_fontsize() >= 12 else 7.2)
        for line in ax.lines:
            line.set_linewidth(max(0.45, line.get_linewidth() * 0.82))
            line.set_markersize(max(1.8, line.get_markersize() * 0.86))
        legend = ax.get_legend()
        if legend is not None:
            for text in legend.get_texts():
                text.set_fontsize(7.0)
    for legend in fig.legends:
        for text in legend.get_texts():
            text.set_fontsize(7.0)
    for text in fig.texts:
        text.set_fontsize(min(text.get_fontsize(), 8.0))
    fig.subplots_adjust(**margins)
    if numeric_fingerprint(fig) != before:
        raise RuntimeError("numerical artists changed during the print layout")
    return before


def _print_layout(
    fig,
    *,
    size: tuple[float, float],
    margins: dict,
    customize: Callable | None = None,
) -> None:
    fingerprint = apply_print_geometry(fig, size, margins)
    if customize is not None:
        customize(fig)
    if numeric_fingerprint(fig) != fingerprint:
        raise RuntimeError("numerical artists changed during the custom layout")


def _fig1(fig) -> None:
    for ax in fig.axes:
        for text in ax.texts:
            if "Quasar luminosity threshold" in text.get_text():
                text.set_bbox(
                    {
                        "boxstyle": "round,pad=0.35",
                        "facecolor": "white",
                        "edgecolor": "none",
                        "alpha": 0.85,
                    }
                )


def _panel_labels_upper_right(fig) -> None:
    for ax in fig.axes:
        for text in ax.texts:
            if text.get_text() in (r"\textbf{A}", r"\textbf{B}", "A", "B"):
                text.set_position((0.96, 0.96))
                text.set_ha("right")


_SED_LEGEND = {
    "Fitted total (AGN only)": "AGN total",
    "Accretion disk": "Disk",
    "Reference host (2.5 Gyr SSP; KH + Ding)": "Reference host (KH + Ding)",
    "Photometry (SDSS ugriz, W1--W3)": "Photometry",
    "Band-integrated model": "Band model",
}


def _sed_decomposition(fig) -> None:
    ax = fig.axes[0]
    handles, labels = ax.get_legend_handles_labels()
    labels = [_SED_LEGEND.get(label, label) for label in labels]
    ax.legend(
        handles,
        labels,
        fontsize=7.0,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.20),
        ncol=2,
        handlelength=1.4,
        columnspacing=0.8,
    )


def _controls(fig) -> None:
    for ax in fig.axes:
        for label in ax.get_xticklabels():
            label.set_text(label.get_text().replace("-", "−"))
        ax.set_xlabel(ax.get_xlabel().replace(" of bin", ""))


def _line_fits(fig) -> None:
    for ax in fig.axes:
        for text in ax.texts:
            if text.get_text().startswith("Bin "):
                text.set_text(text.get_text().replace("-", "−"))
                text.set_fontsize(7.2)
                text.set_position((0.03, 0.90))
    for ax in fig.axes[10:15]:
        for child in ax.child_axes:
            child.set_visible(False)
    for legend in fig.legends:
        legend.set_bbox_to_anchor((0.53, 0.025))
    for text in fig.texts:
        if "Rest wavelength" in text.get_text():
            text.set_y(0.16)


LAYOUTS: dict[str, Callable] = {
    "conceptual": partial(
        _print_layout,
        size=(5.33, 2.95),
        margins={
            "left": 0.10,
            "right": 0.98,
            "bottom": 0.12,
            "top": 0.96,
            "hspace": 0.06,
        },
        customize=_fig1,
    ),
    "host_response": partial(
        _print_layout,
        size=(3.4, 3.85),
        margins={"left": 0.18, "right": 0.98, "bottom": 0.12, "top": 0.97, "hspace": 0},
        customize=_panel_labels_upper_right,
    ),
    "attenuation_sfr": partial(
        _print_layout,
        size=(4.97, 4.0),
        margins={"left": 0.14, "right": 0.90, "bottom": 0.14, "top": 0.97},
    ),
    "sed_decomposition": partial(
        _print_layout,
        size=(3.4, 3.7),
        margins={"left": 0.16, "right": 0.97, "bottom": 0.30, "top": 0.97},
        customize=_sed_decomposition,
    ),
    "controls": partial(
        _print_layout,
        size=(3.4, 3.8),
        margins={"left": 0.17, "right": 0.98, "bottom": 0.18, "top": 0.98, "hspace": 0},
        customize=_controls,
    ),
    "line_fits": partial(
        _print_layout,
        size=(6.96, 5.45),
        margins={
            "left": 0.10,
            "right": 0.995,
            "bottom": 0.22,
            "top": 0.945,
            "wspace": 0,
            "hspace": 0.34,
        },
        customize=_line_fits,
    ),
    "fir_stacks": partial(
        _print_layout,
        size=(6.96, 4.77),
        margins={
            "left": 0.07,
            "right": 0.91,
            "bottom": 0.06,
            "top": 0.86,
            "wspace": 0.04,
            "hspace": 0.05,
        },
    ),
    "sfr_robustness": partial(
        _print_layout,
        size=(3.4, 4.35),
        margins={
            "left": 0.17,
            "right": 0.97,
            "bottom": 0.10,
            "top": 0.98,
            "hspace": 0.12,
        },
    ),
    "property_evolution": partial(
        _print_layout,
        size=(4.62, 6.05),
        margins={
            "left": 0.12,
            "right": 0.98,
            "bottom": 0.08,
            "top": 0.97,
            "hspace": 0.12,
        },
    ),
}

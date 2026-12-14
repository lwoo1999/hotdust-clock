"""Figure 7: stacked H-ATLAS images along the hot-dust sequence."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle
from qsokit.fir.stacking import BAND_INFO
from scipy.ndimage import gaussian_filter

from hotdust_clock.figures.style import apply_style

BANDS = ("100um", "160um", "250um", "350um", "500um")
FOV_ARCSEC = 85.0
CONTOUR_LEVELS = (0.35, 0.60, 0.85)


def load_stamps(stamp_dir: str | Path) -> dict[tuple[int, str], np.ndarray]:
    """Stacked images of one campaign, keyed by (bin, band)."""
    stamp_dir = Path(stamp_dir)
    out: dict[tuple[int, str], np.ndarray] = {}
    for bin_dir in sorted(stamp_dir.glob("bin*"), key=lambda p: int(p.name[3:])):
        b = int(bin_dir.name[3:])
        for band in BANDS:
            path = bin_dir / f"{band}.npy"
            if path.is_file():
                out[(b, band)] = np.load(path)
    if not out:
        raise FileNotFoundError(f"no stacked images in {stamp_dir}")
    return out


def render_fig7(
    stamps: dict[tuple[int, str], np.ndarray],
    log_cf,
    path: Path,
    *,
    usetex: bool,
    layout=None,
    cf_stat: str = "Median",
) -> Path:
    """Draw the bins as columns and the five H-ATLAS bands as rows."""
    if not all(isinstance(key, tuple) for key in stamps):
        raise TypeError("stamps must be keyed by (bin, band)")
    apply_style(usetex=usetex)
    bins = sorted({key[0] for key in stamps})
    bands = [b for b in BANDS if any(key[1] == b for key in stamps)]
    log_cf = np.asarray(log_cf, dtype=float)
    fig, axes = plt.subplots(len(bands), len(bins), figsize=(12.0, 8.0), squeeze=False)
    fig.subplots_adjust(
        left=0.07, right=0.91, bottom=0.06, top=0.86, wspace=0.04, hspace=0.05
    )
    for row, band in enumerate(bands):
        pix = float(BAND_INFO[band]["pixscale"])
        beam = float(BAND_INFO[band]["fwhm"])
        values = np.concatenate(
            [
                np.asarray(stamps[(b, band)]).ravel() * 1e3
                for b in bins
                if (b, band) in stamps
            ]
        )
        lo, hi = np.nanpercentile(values, [3, 99.7])
        image = None
        for col, b in enumerate(bins):
            ax = axes[row, col]
            img = stamps.get((b, band))
            if img is None:
                ax.axis("off")
                continue
            image = np.asarray(img, dtype=float) * 1e3
            half = image.shape[0] // 2 * pix
            extent = [-half, half, -half, half]
            image_artist = ax.imshow(
                image,
                origin="lower",
                extent=extent,
                cmap="magma",
                vmin=lo,
                vmax=hi,
                interpolation="nearest",
            )
            smoothed = gaussian_filter(image, 0.8)
            yy, xx = np.indices(smoothed.shape)
            radius = (
                np.hypot(
                    xx - smoothed.shape[1] // 2,
                    yy - smoothed.shape[0] // 2,
                )
                * pix
            )
            smoothed = np.where(radius <= 45, smoothed, np.nan)
            peak = smoothed[smoothed.shape[0] // 2, smoothed.shape[1] // 2]
            background = np.nanmedian(smoothed)
            sigma = 1.4826 * np.nanmedian(np.abs(smoothed - background))
            if np.isfinite(peak) and peak - background > 3 * sigma:
                ax.contour(
                    smoothed,
                    levels=background + (peak - background) * np.array(CONTOUR_LEVELS),
                    colors="white",
                    linewidths=0.4,
                    origin="lower",
                    extent=extent,
                )
            if col == 0:
                ax.add_patch(
                    Circle((-65, -65), beam / 2, fill=False, color="white", lw=0.7)
                )
            ax.axhline(0, xmin=0.47, xmax=0.53, color="white", lw=0.7)
            ax.axvline(0, ymin=0.47, ymax=0.53, color="white", lw=0.7)
            ax.set_xlim(-FOV_ARCSEC, FOV_ARCSEC)
            ax.set_ylim(-FOV_ARCSEC, FOV_ARCSEC)
            ax.set_aspect("equal")
            if row == 0:
                title = f"Bin {b + 1}"
                if col < log_cf.size:
                    title += "\n" + rf"${log_cf[col]:.2f}$"
                ax.set_title(title, fontsize=13)
            if row == len(bands) - 1:
                ax.set_xlabel(r"$\Delta\alpha$", fontsize=12.5)
            else:
                ax.tick_params(labelbottom=False)
            if col == 0:
                ax.set_ylabel(
                    rf"${band[:-2]}\,\mu\mathrm{{m}}$" + "\n" + r"$\Delta\delta$",
                    fontsize=13,
                )
            else:
                ax.tick_params(labelleft=False)
            ax.set_xticks([-60, 0, 60])
            ax.set_yticks([-60, 0, 60])
            ax.tick_params(labelsize=12, length=2.5)
        if image is not None:
            position = axes[row, -1].get_position()
            cax = fig.add_axes([0.925, position.y0, 0.008, position.height])
            colorbar = fig.colorbar(image_artist, cax=cax)
            colorbar.ax.tick_params(labelsize=11.5, length=2.5)
            colorbar.set_label(
                "mJy/pixel" if BAND_INFO[band]["kind"] == "pacs" else "mJy/beam",
                fontsize=12.5,
            )
    fig.text(
        0.50,
        0.995,
        (
            r"Increasing median $\log\mathrm{CF}_{\rm hot-dust}$"
            if cf_stat == "Median"
            else r"Increasing $\langle\log\mathrm{CF}_{\rm hot-dust}\rangle$"
        ),
        ha="center",
        va="top",
        fontsize=14,
    )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if layout is not None:
        layout(fig)
    fig.savefig(path)
    plt.close(fig)
    return path

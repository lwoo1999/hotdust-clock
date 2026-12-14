"""Figure 4: SED decomposition of a representative quasar with the reference host."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from hotdust_clock.figures.style import apply_style


def render_fig4(
    wave,
    components,
    photometry,
    path: Path,
    *,
    usetex: bool,
    layout=None,
    ylim_lo: float,
) -> Path:
    """Draw continuum components, reference host and band photometry."""
    apply_style(usetex=usetex)
    wave = np.asarray(wave)
    fig, ax = plt.subplots(figsize=(6.2, 4.8))
    fig.subplots_adjust(left=0.14, right=0.97, bottom=0.14, top=0.97)
    unit = 1e45
    for key, color, ls, lw, label in (
        ("total", "black", "-", 1.8, "Fitted total (AGN only)"),
        ("disk", "#2878B5", "--", 1.25, "Accretion disk"),
        ("hot", "#E6863B", "-", 1.25, "Blackbody"),
        ("cool", "#8C6D31", "-", 1.25, "Torus"),
    ):
        ax.plot(
            wave,
            np.asarray(components[key]) / unit,
            color=color,
            ls=ls,
            lw=lw,
            label=label,
        )
    ax.axvspan(1, 3, color="#D95F4B", alpha=0.10, lw=0)
    ax.plot(
        wave,
        np.asarray(components["host"]) / unit,
        color="#5B8C5A",
        lw=1.3,
        label="Reference host (2.5 Gyr SSP; KH + Ding)",
    )
    x, y, err = (np.asarray(photometry[k]) for k in ("wave", "value", "error"))
    detected = np.asarray(photometry["detected"], dtype=bool)
    ax.errorbar(
        x[detected],
        y[detected] / unit,
        yerr=err[detected] / unit,
        fmt="o",
        mfc="white",
        mec="#222222",
        ecolor="#222222",
        ms=4.2,
        capsize=2.2,
        elinewidth=0.9,
        mew=1.0,
        zorder=6,
        label="Photometry (SDSS ugriz, W1--W3)",
    )
    for xx, yy in zip(x[~detected], y[~detected] / unit, strict=True):
        ax.errorbar(
            [xx],
            [yy],
            yerr=0.28 * yy,
            uplims=True,
            fmt="none",
            color="#B2182B",
            ecolor="#B2182B",
            elinewidth=1.1,
            capsize=0,
            zorder=6,
        )
        ax.plot(
            [xx],
            [yy],
            marker="v",
            mfc="none",
            mec="#B2182B",
            ls="none",
            ms=4.5,
            mew=1.1,
            zorder=6,
            label=r"W4 $3\sigma$ upper limit",
        )
    ax.plot(
        x,
        np.asarray(photometry["model"]) / unit,
        "s",
        mfc="none",
        mec="#888888",
        ms=4.6,
        mew=1.0,
        ls="none",
        zorder=5,
        label="Band-integrated model",
    )
    ax.text(
        1.55,
        0.662,
        r"$L_{\rm dust}(1\!-\!3\,\mu{\rm m})$",
        transform=ax.get_xaxis_transform(),
        ha="center",
        va="top",
        color="#A84335",
        fontsize=9,
    )
    y5100 = float(np.interp(0.51, wave, components["disk"]) / unit)
    ax.plot(0.51, y5100, "o", color="#2878B5", ms=4, zorder=5)
    ax.text(
        0.51,
        y5100 * 0.72,
        r"$L_{5100}$",
        ha="center",
        va="top",
        color="#2878B5",
        fontsize=9,
    )
    ax.set(
        xscale="log",
        yscale="log",
        xlim=(0.15, 13),
        ylim=(ylim_lo, 15),
        xlabel=r"Rest-frame wavelength ($\mu\mathrm{m}$)",
        ylabel=r"$\lambda L_\lambda\ (10^{45}\,\mathrm{erg\,s^{-1}})$",
    )
    ax.legend(
        fontsize=6.6,
        loc="upper center",
        bbox_to_anchor=(0.68, 1.0),
        handlelength=1.5,
        borderaxespad=0.1,
    )
    ax.tick_params(which="both", length=3.3)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if layout is not None:
        layout(fig)
    fig.savefig(path)
    plt.close(fig)
    return path


def prepare_reference_sed(
    wave, fit, photometry, template, *, log_host_mass, kernels, cosmology
):
    """Prepare model curves and band luminosities for a reference SED."""
    from qsokit.constants import C_CM_S, CM_PER_MPC
    from qsokit.sed.linear_fit import model_fnu_jy
    from qsokit.sed.models import blackbody, disk_powlaw, dust_models, ec

    wave = np.asarray(wave, dtype=float)
    z = float(fit["z"])
    params = [
        float(fit[k])
        for k in ("disk_amp", "dust_temp", "dust_lbol", "av_smc", "cold_dust")
    ]
    model = dust_models[int(fit["dust_model"])]
    extinction = np.exp(ec(wave) * params[3])
    disk = disk_powlaw(wave, 10 ** params[0]) * extinction
    hot = blackbody(wave, params[1], 10 ** params[2]) * extinction
    cool = 10 ** params[4] * model(wave) * extinction
    curves = {
        "total": disk + hot + cool,
        "disk": disk,
        "hot": hot,
        "cool": cool,
        "host": template(wave) * 10**log_host_mass,
    }
    kernel_tuple = tuple(kernels[row["band"]] for row in photometry)
    pivots = np.array([kernel.pivot_um for kernel in kernel_tuple])
    distance_cm = float(cosmology.luminosity_distance(z).value) * CM_PER_MPC
    conv = 4 * np.pi * distance_cm**2 * (C_CM_S / (pivots * 1e-4)) * 1e-23
    fnu = np.array([row["fnu_jy"] for row in photometry])
    sigma = np.array([row["sigma_stat_jy"] for row in photometry])
    cal = np.array([row["cal_frac"] for row in photometry], dtype=float)
    detected = np.array([row["kind"] == "gaussian" for row in photometry])
    values = fnu * conv
    for i, row in enumerate(photometry):
        if row["kind"] == "upper_limit":
            values[i] = row["limit_nsigma"] * row["sigma_stat_jy"] * conv[i]
        elif row["kind"] != "gaussian":
            raise ValueError("unsupported photometry kind")
    points = {
        "wave": pivots / (1 + z),
        "value": values,
        "error": np.hypot(sigma, cal * np.abs(fnu)) * conv,
        "detected": detected,
        "model": model_fnu_jy(params, z, kernel_tuple, model, cosmo=cosmology) * conv,
    }
    return curves, points

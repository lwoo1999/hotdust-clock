"""Level 1: all figures and manuscript numbers from the derived products.

    python -m hotdust_clock.reproduce --paths config/paths.yaml \
        --config config/paper.yaml --tex      # or --no-tex

``--paths`` gives ``derived`` (the unpacked derived products) and ``output``.
Figures are written to ``<output>/figures/``; the numbers to
``<output>/numbers.json`` and ``<output>/numbers.md``. ``--only`` restricts
the run to some figures (``numbers`` for the numbers).
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import yaml  # noqa: E402

from hotdust_clock.attenuation import reference_log_mstar  # noqa: E402
from hotdust_clock.config import Config, load_config  # noqa: E402
from hotdust_clock.derived import DerivedDir, Number  # noqa: E402
from hotdust_clock.figures.apj import LAYOUTS  # noqa: E402
from hotdust_clock.fir import derived as fir  # noqa: E402
from hotdust_clock.oii import derived as oii  # noqa: E402
from hotdust_clock.robustness import (
    agn_templates,  # noqa: E402
    nlr_attenuation,  # noqa: E402
)
from hotdust_clock.robustness import derived as robustness  # noqa: E402
from hotdust_clock.sample import derived as sample  # noqa: E402
from hotdust_clock.sample.table import (  # noqa: E402
    LOG_CF,
    LOG_LBOL,
    LOG_MBH,
    OII_BIN,
    OUT_OF_SAMPLE,
    Z,
)


def log_mstar_reference(cfg: Config) -> float:
    m = cfg.section("attenuation.reference_mass")
    return reference_log_mstar(
        m.get("log_mstar_local"),
        gamma=m.get("evolution.gamma"),
        z_ref=m.get("evolution.z_ref"),
        slope=m.get("evolution.slope"),
    )


def main_sequences(d: DerivedDir):
    """[O II] (r = 0.5) and redshift-shifted FIR sequences of Figs. 2 and 3."""
    return (
        oii.oii_sequence(d, ratio="fiducial"),
        fir.fir_sequence(d, "main8", shifted=True),
    )


def _fig1(d, cfg, path, usetex, layout):
    from hotdust_clock.figures.fig1 import render_fig1

    render_fig1(path, usetex=usetex, layout=layout)


def _fig2(d, cfg, path, usetex, layout):
    from hotdust_clock.figures.fig2 import render_fig2

    render_fig2(*main_sequences(d), path, usetex=usetex, layout=layout)


def _fig3(d, cfg, path, usetex, layout):
    from hotdust_clock.figures.fig3 import fig3_ylim, render_fig3

    o, f = main_sequences(d)
    lo, hi = fig3_ylim(o, f)
    render_fig3(
        o,
        f,
        path,
        usetex=usetex,
        layout=layout,
        log_mstar=log_mstar_reference(cfg),
        cf_stat="Median",
        ylim_lo=lo,
        ylim_hi=hi,
    )


def _fig4(d, cfg, path, usetex, layout):
    from hotdust_clock.figures.fig4 import render_fig4

    a = oii.fig4_inputs(d)
    render_fig4(
        a["wave"],
        a["components"],
        a["photometry"],
        path,
        usetex=usetex,
        layout=layout,
        ylim_lo=cfg.get("reference_sed.ylim_lo"),
    )


def _fig6(d, cfg, path, usetex, layout):
    from hotdust_clock.figures.fig6 import render_fig6

    render_fig6(oii.fig6_payload(d), path, usetex=usetex, layout=layout)


def _fig5(d, cfg, path, usetex, layout):
    from hotdust_clock.figures.fig5 import render_fig5

    t = sample.load_sources(d)
    t = t[t[OII_BIN] != OUT_OF_SAMPLE]
    render_fig5(
        t[OII_BIN].to_numpy(int),
        t[Z].to_numpy(float),
        t[LOG_LBOL].to_numpy(float),
        t[LOG_MBH].to_numpy(float),
        t[LOG_CF].to_numpy(float),
        path,
        n_bins=cfg.get("bins.oii"),
        usetex=usetex,
        layout=layout,
    )


def _fig7(d, cfg, path, usetex, layout):
    from hotdust_clock.figures.fig7 import render_fig7

    a = fir.fig7_inputs(d)
    render_fig7(a["stamps"], a["log_cf"], path, usetex=usetex, layout=layout)


def _fig8(d, cfg, path, usetex, layout):
    from hotdust_clock.figures.fig8 import render_fig8

    a = fir.fig8_inputs(d, cfg)
    render_fig8(
        a["flux"],
        a["err"],
        a["total"],
        a["cold"],
        a["nuclear"],
        a["lam_um"],
        a["z_median"],
        a["log_cf"],
        path,
        usetex=usetex,
    )


def fig9_data(d: DerivedDir):
    """Figure 9 data on the scale of the fiducial sequences of Figs. 2 and 3."""
    return agn_templates.figure_data(d, *main_sequences(d))


def _fig9(d, cfg, path, usetex, layout):
    from hotdust_clock.figures.fig9 import render_fig9

    render_fig9(fig9_data(d), path, log_mstar=log_mstar_reference(cfg), usetex=usetex)


def _fig10(d, cfg, path, usetex, layout):
    from hotdust_clock.figures.fig10 import render_fig10

    o, f = main_sequences(d)
    r_cf, r_lo, r_hi = oii.ratio_band(d)
    render_fig10(
        o,
        f,
        path,
        usetex=usetex,
        layout=layout,
        matched=fir.fir_sequence(d, "zmatch", shifted=False),
        z_low=fir.fir_sequence(d, "zsplit_low", shifted=False),
        z_high=fir.fir_sequence(d, "zsplit_high", shifted=False),
        r_cf=r_cf,
        r_lo=r_lo,
        r_hi=r_hi,
        z_split=fir.z_split(d),
        fir_all=fir.fir_sequence(d, "main8", shifted=False),
    )


def _fig11(d, cfg, path, usetex, layout):
    from hotdust_clock.figures.fig11 import render_fig11

    render_fig11(
        fir.fig11_data(d, cfg),
        path,
        log_mstar=log_mstar_reference(cfg),
        usetex=usetex,
        layout=layout,
    )


# Output name -> (renderer, print layout), in the order of the published
# figures (ApJ Letters, Figures 1-11).
FIGURES: dict[str, tuple[Callable, str | None]] = {
    "fig1": (_fig1, "conceptual"),
    "fig2": (_fig2, "host_response"),
    "fig3": (_fig3, "attenuation_sfr"),
    "fig4": (_fig4, "sed_decomposition"),
    "fig5": (_fig5, "controls"),
    "fig6": (_fig6, "line_fits"),
    "fig7": (_fig7, "fir_stacks"),
    "fig8": (_fig8, None),
    "fig9": (_fig9, None),
    "fig10": (_fig10, "sfr_robustness"),
    "fig11": (_fig11, "property_evolution"),
}


def all_numbers(d: DerivedDir, cfg: Config) -> list[Number]:
    """Every manuscript number computed by this package, keyed uniquely."""
    out: list[Number] = []
    for module in (sample, oii, fir, robustness, nlr_attenuation):
        out.extend(module.numbers(d, cfg))
    out.extend(agn_templates.numbers(fig9_data(d)))
    keys = [n.key for n in out]
    duplicated = sorted({k for k in keys if keys.count(k) > 1})
    if duplicated:
        raise ValueError(f"duplicated number keys: {duplicated}")
    return out


def _markdown(numbers: list[Number]) -> str:
    lines = ["| key | value | printed | computed by |", "|---|---|---|---|"]
    for n in numbers:
        printed = n.printed if n.printed is not None else ""
        lines.append(f"| `{n.key}` | {n.value:.6g} | {printed} | `{n.where}` |")
    return "\n".join(lines) + "\n"


def run(paths: Path, config: Path, *, usetex: bool, only: list[str]) -> dict:
    p = yaml.safe_load(paths.read_text(encoding="utf-8"))
    d = DerivedDir(Path(p["derived"]))
    d.verify()
    out = Path(p["output"])
    cfg = load_config(config)
    timings = {}
    for name, (render, layout) in FIGURES.items():
        if only and name not in only:
            continue
        t0 = time.perf_counter()
        target = out / "figures" / f"{name}.pdf"
        target.parent.mkdir(parents=True, exist_ok=True)
        render(d, cfg, target, usetex, LAYOUTS.get(layout))
        plt.close("all")
        timings[name] = round(time.perf_counter() - t0, 2)
    if not only or "numbers" in only:
        numbers = all_numbers(d, cfg)
        out.mkdir(parents=True, exist_ok=True)
        (out / "numbers.json").write_text(
            json.dumps([n.as_dict() for n in numbers], indent=1) + "\n",
            encoding="utf-8",
        )
        (out / "numbers.md").write_text(_markdown(numbers), encoding="utf-8")
        timings["numbers"] = len(numbers)
    return timings


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--paths", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    tex = parser.add_mutually_exclusive_group(required=True)
    tex.add_argument("--tex", dest="usetex", action="store_true")
    tex.add_argument("--no-tex", dest="usetex", action="store_false")
    parser.add_argument("--only", nargs="*", default=[], choices=[*FIGURES, "numbers"])
    args = parser.parse_args(argv)
    print(json.dumps(run(args.paths, args.config, usetex=args.usetex, only=args.only)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

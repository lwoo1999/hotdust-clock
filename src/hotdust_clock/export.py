"""Export the derived products (level 1 input) from the full-pipeline outputs.

    python -m hotdust_clock.export --inputs config/export.yaml \
        --config config/paper.yaml --out data/derived [--only sample fir]

``--inputs`` is a YAML file of input paths, one section per step (see
``config/export.example.yaml``). Each step writes its files under ``--out``
and returns a provenance record (input files and their sha256); the manifest
of the whole directory is rewritten after every run, keeping the records of
steps that were not rerun.
"""

from __future__ import annotations

import argparse
import importlib
import json
import platform
import sys
from importlib import metadata
from pathlib import Path

from hotdust_clock.config import load_config
from hotdust_clock.derived import MANIFEST, DerivedDir

# Step name -> "module:function". Steps run in this order.
STEPS = {
    "sample": "hotdust_clock.sample.derived:export",
    "oii": "hotdust_clock.oii.derived:export",
    "fir": "hotdust_clock.fir.derived:export",
    "robustness": "hotdust_clock.robustness.derived:export",
    "agn_templates": "hotdust_clock.robustness.agn_templates:export",
}


def _step(name: str):
    module, func = STEPS[name].split(":")
    return getattr(importlib.import_module(module), func)


def _environment() -> dict:
    versions = {}
    for name in ("numpy", "scipy", "pandas", "pyarrow", "astropy", "emcee", "qsokit"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = __import__(name).__version__
    return {"python": platform.python_version(), "platform": sys.platform, **versions}


def run(inputs_path: Path, config_path: Path, out: Path, only: list[str]) -> dict:
    inputs = load_config(inputs_path)
    cfg = load_config(config_path)
    d = DerivedDir(out)
    previous = d.json(MANIFEST)["provenance"] if d.path(MANIFEST).exists() else {}
    steps = dict(previous.get("steps", {}))
    for name in STEPS:
        if only and name not in only:
            continue
        steps[name] = {
            "record": _step(name)(inputs.section(name), d, cfg),
            "environment": _environment(),
        }
    provenance = {"steps": steps}
    d.write_manifest(provenance)
    return provenance


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--only", nargs="*", choices=tuple(STEPS), default=[])
    args = parser.parse_args(argv)
    provenance = run(args.inputs, args.config, args.out, args.only)
    print(json.dumps(sorted(provenance["steps"]), indent=None))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

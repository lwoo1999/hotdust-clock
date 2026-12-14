"""Paper configuration (``config/paper.yaml``) and local data paths.

Keys are addressed with dotted names, e.g. ``cfg.get("sample.av_max")``. A
missing key raises; there are no fallback values.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

import yaml
from astropy import cosmology as _cosmology

REPO_ROOT = Path(__file__).resolve().parents[2]
PAPER_YAML = REPO_ROOT / "config" / "paper.yaml"

_COSMOLOGIES = ("Planck15", "Planck18")


class ConfigError(KeyError):
    """A configuration key is missing or has the wrong type."""


def _freeze(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType({k: _freeze(v) for k, v in value.items()})
    if isinstance(value, list):
        return tuple(_freeze(v) for v in value)
    return value


@dataclass(frozen=True)
class Config:
    """Read-only view of a YAML mapping."""

    data: Mapping[str, Any]
    source: str

    def get(self, key: str) -> Any:
        node: Any = self.data
        for part in key.split("."):
            if not isinstance(node, Mapping) or part not in node:
                raise ConfigError(f"{self.source}: missing key {key!r}")
            node = node[part]
        return node

    def section(self, key: str) -> Config:
        node = self.get(key)
        if not isinstance(node, Mapping):
            raise ConfigError(f"{self.source}: {key!r} is not a mapping")
        return Config(node, f"{self.source}:{key}")

    def interval(self, key: str) -> tuple[float, float]:
        lo, hi = self.get(key)
        return float(lo), float(hi)

    def cosmology(self, key: str):
        name = self.get(key)
        if name not in _COSMOLOGIES:
            raise ConfigError(f"{self.source}: {key!r}={name!r} not in {_COSMOLOGIES}")
        return getattr(_cosmology, name)


def load_config(path: str | Path) -> Config:
    path = Path(path)
    with path.open(encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, Mapping):
        raise ConfigError(f"{path}: top level must be a mapping")
    return Config(_freeze(data), str(path))


def load_paper_config(path: str | Path = PAPER_YAML) -> Config:
    return load_config(path)

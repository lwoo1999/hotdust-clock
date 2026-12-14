"""Directory of derived products (level 1 input) and its checksum manifest.

A derived directory holds small tables and arrays exported from the full
pipeline. Every file is listed in ``MANIFEST.json`` with its size and sha256;
``verify`` refuses a directory whose files do not match. Readers address files
by their path relative to the root, e.g. ``d.table("sources.parquet")``.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

MANIFEST = "MANIFEST.json"


def sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _plain(value):
    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_plain(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("JSON products must not contain NaN or infinity")
    return value


class ManifestError(RuntimeError):
    """The files of a derived directory do not match its manifest."""


@dataclass(frozen=True)
class DerivedDir:
    """Read and write the files of one derived-product directory."""

    root: Path

    def __post_init__(self):
        object.__setattr__(self, "root", Path(self.root))

    def path(self, rel: str) -> Path:
        p = self.root / rel
        if self.root.resolve() not in p.resolve().parents:
            raise ValueError(f"{rel!r} is outside the derived directory")
        return p

    def _out(self, rel: str) -> Path:
        p = self.path(rel)
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def write_table(self, rel: str, frame: pd.DataFrame) -> Path:
        p = self._out(rel)
        frame.to_parquet(p, index=False)
        return p

    def table(self, rel: str, columns: Iterable[str] | None = None) -> pd.DataFrame:
        cols = None if columns is None else list(columns)
        return pd.read_parquet(self.path(rel), columns=cols)

    def write_json(self, rel: str, value) -> Path:
        p = self._out(rel)
        text = json.dumps(_plain(value), indent=1, sort_keys=True, allow_nan=False)
        p.write_text(text + "\n", encoding="utf-8")
        return p

    def json(self, rel: str):
        return json.loads(self.path(rel).read_text(encoding="utf-8"))

    def write_arrays(self, rel: str, **arrays) -> Path:
        p = self._out(rel)
        np.savez(p, **{k: np.asarray(v) for k, v in arrays.items()})
        return p

    def arrays(self, rel: str) -> dict[str, np.ndarray]:
        with np.load(self.path(rel), allow_pickle=False) as data:
            return {k: data[k] for k in data.files}

    def files(self) -> list[str]:
        return sorted(
            p.relative_to(self.root).as_posix()
            for p in self.root.rglob("*")
            if p.is_file() and p.name != MANIFEST and not p.name.startswith(".")
        )

    def write_manifest(self, provenance: Mapping[str, object]) -> Path:
        """List every file with size and sha256, plus how the set was made."""
        entries = {
            rel: {
                "bytes": self.path(rel).stat().st_size,
                "sha256": sha256(self.path(rel)),
            }
            for rel in self.files()
        }
        return self.write_json(MANIFEST, {"files": entries, "provenance": provenance})

    def verify(self) -> dict:
        """Check every listed file and refuse unlisted ones; return the manifest."""
        if not self.path(MANIFEST).exists():
            raise ManifestError(f"{self.root}: no {MANIFEST}")
        manifest = self.json(MANIFEST)
        listed = manifest["files"]
        extra = sorted(set(self.files()) - set(listed))
        if extra:
            raise ManifestError(f"files not in the manifest: {extra[:5]}")
        for rel, entry in listed.items():
            p = self.path(rel)
            if not p.exists():
                raise ManifestError(f"missing file: {rel}")
            if p.stat().st_size != entry["bytes"] or sha256(p) != entry["sha256"]:
                raise ManifestError(f"checksum mismatch: {rel}")
        return manifest


@dataclass(frozen=True)
class Number:
    """One quantitative result of the manuscript, as computed by this package.

    ``key`` is a stable identifier, ``printed`` the value as typeset (or
    ``None`` for an intermediate), ``where`` the producing function.
    """

    key: str
    value: float
    printed: str | None
    where: str

    def as_dict(self) -> dict:
        return asdict(self)

"""Shared fixtures.

Tests that read the derived products use the ``derived`` fixture. It takes
the directory from ``config/paths.yaml`` (or the example file when no local
copy exists) and skips when the products have not been downloaded.
"""

from pathlib import Path

import pytest
import yaml

from hotdust_clock.config import REPO_ROOT
from hotdust_clock.derived import DerivedDir


def _derived_root() -> Path:
    local = REPO_ROOT / "config" / "paths.yaml"
    paths = local if local.exists() else REPO_ROOT / "config" / "paths.example.yaml"
    root = Path(yaml.safe_load(paths.read_text(encoding="utf-8"))["derived"])
    return root if root.is_absolute() else REPO_ROOT / root


@pytest.fixture(scope="session")
def derived() -> DerivedDir:
    root = _derived_root()
    if not (root / "MANIFEST.json").exists():
        pytest.skip(f"derived products not found under {root} (see data/README.md)")
    d = DerivedDir(root)
    d.verify()
    return d

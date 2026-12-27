"""Assets kept in the repository, so a run never downloads anything.

- ``simready/``: NVIDIA SimReady props (CC-BY 4.0) from the Hugging Face dataset ``nvidia/simready-assets``, at the
  revision in ``simready/manifest.json``. ``scripts/vendor_simready.py`` writes them, and Git LFS stores the binaries.

Task files reach these through ``phd_cap.harness.simready``.

Imports: the standard library only.
"""

from __future__ import annotations

import json
from functools import cache
from pathlib import Path

SIMREADY = Path(__file__).resolve().parent / "simready"
VENDOR = "scripts/vendor_simready.py"


@cache
def simready_manifest() -> dict:
    """The manifest of the vendored props: dataset, revision, and each package's files with size and sha256."""
    path = SIMREADY / "manifest.json"
    if not path.is_file():
        raise FileNotFoundError(f"No {path}. Vendor the props with {VENDOR}")
    return json.loads(path.read_text())


def check(package: str | None = None) -> None:
    """Raise unless every vendored file of ``package`` (default: of every package) is on disk at its manifest size.

    A Git LFS pointer (a file that ``git lfs pull`` never replaced) has the wrong size. ``tests/test_assets.py`` also
    compares the sha256.
    """
    packages = simready_manifest()["packages"]
    for name in [package] if package else packages:
        for rel, meta in packages[name]["files"].items():
            path = SIMREADY / name / rel
            if not path.is_file():
                raise FileNotFoundError(f"Missing {path}. Run {VENDOR} {name}")
            if path.stat().st_size != meta["size"]:
                raise OSError(f"{path} has the wrong size (a Git LFS pointer?). Run: git lfs pull")


def simready_usd(package: str, usd: str) -> Path:
    """The vendored root USD of SimReady ``package`` (``usd`` is its file name in ``simready_usd/``).

    Nothing is downloaded: a package that is not vendored, or checked out as Git LFS pointers, raises.
    """
    root = f"simready_usd/{usd}"
    if root not in simready_manifest()["packages"].get(package, {}).get("files", {}):
        raise FileNotFoundError(f"SimReady {package}/{root} is not vendored. Run {VENDOR} {package}")
    check(package)
    return SIMREADY / package / root

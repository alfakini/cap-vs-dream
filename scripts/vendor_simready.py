"""Vendor NVIDIA SimReady props into phd_cap.assets with huggingface_hub, so no run downloads anything.

    uv run python scripts/vendor_simready.py power_battery_9v_a01 box_cardboard_open_a06 --revision latest
    uv run python scripts/vendor_simready.py --revision latest      # move the vendored packages to the newest commit

The revision ("latest", a branch or a commit) is resolved to a commit, which the manifest records. Each package's file
list comes from the dataset at that commit (the dataset's whole tree is over 180,000 files, so it is never listed),
and huggingface_hub fetches the files into its own cache (~/.cache/huggingface): a file it already has is not
fetched again. Every file is checked against the dataset's own hash: sha256 for Git LFS files, the git blob id for the
others. Then the packages replace what was vendored, so files a new revision dropped go too. The props are CC-BY 4.0.

Kept per package: the USD layers, textures and MDL under simready_usd/, and .metadata/LICENSE.txt. Left out:
thumbnails and simready_usd/source_assets/*.png (copies of the textures in Textures/).

The manifest (src/phd_cap/assets/simready/manifest.json) records the revision and every file's size and sha256.
tests/test_assets.py checks the vendored files against it. huggingface_hub sends HF_TOKEN when it is set.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from collections.abc import Callable
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.utils import filter_repo_objects
from huggingface_hub.utils.sha import git_hash

from phd_cap.assets import SIMREADY

REPO = "nvidia/simready-assets"


def patterns(packages: list[str]) -> dict[str, list[str]]:
    """What to fetch: each package's simready_usd/ and licence, without thumbnails and texture copies."""
    return {
        "allow_patterns": [p for pkg in packages for p in (f"{pkg}/simready_usd/*", f"{pkg}/.metadata/LICENSE.txt")],
        "ignore_patterns": ["*/.thumbs/*", "*/simready_usd/source_assets/*.png"],
    }


def sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def vendor(
    packages: list[str],
    revision: str,
    root: Path = SIMREADY,
    api: HfApi | None = None,
    fetch: Callable = hf_hub_download,
) -> dict:
    """Bring ``packages`` to ``revision`` ("latest", a branch or a commit) under ``root`` and return the new manifest,
    written. Packages already vendored and not listed are kept, and must be at the same revision."""
    api = api or HfApi()
    manifest_path = root / "manifest.json"
    old = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {"packages": {}}
    revision = api.resolve_revision(REPO, repo_type="dataset", revision=None if revision == "latest" else revision)
    revision = revision.resolved  # a branch or tag moves: the manifest records the commit it points at now
    others = sorted(set(old["packages"]) - set(packages))
    if others and old.get("revision") != revision:
        vendored = ", ".join(others)
        raise ValueError(f"{vendored} vendored at {old['revision'][:8]}: list them too, so all share one revision")

    trees = (api.list_repo_tree(REPO, path_in_repo=pkg, recursive=True, repo_type="dataset", revision=revision)
             for pkg in packages)  # fmt: skip
    listed = {entry.path: entry for tree in trees for entry in tree if hasattr(entry, "blob_id")}  # files only
    files = sorted(filter_repo_objects(listed, **patterns(packages)))
    missing = [pkg for pkg in packages if not any(f.startswith(f"{pkg}/") for f in files)]
    if missing:
        raise FileNotFoundError(f"{REPO}@{revision[:8]} has no package {', '.join(missing)}")
    print(f"{len(files)} files, {sum(listed[f].size for f in files) / 1e6:.1f} MB at {revision[:8]}")
    local = {f: Path(fetch(REPO, f, repo_type="dataset", revision=revision)) for f in files}
    kept = {pkg: old["packages"][pkg] for pkg in others}
    manifest = {"repo": REPO, "revision": revision, "license": "CC-BY-4.0", "packages": kept}
    for pkg in packages:
        manifest["packages"][pkg] = {"files": {}}
    bad = []
    for f in files:
        entry, path = listed[f], local[f]
        digest = sha256(path)
        # Git LFS files by the dataset's sha256, the others by their git blob id (the cache may hold a bad copy too).
        if entry.lfs.sha256 != digest if entry.lfs else entry.blob_id != git_hash(path.read_bytes()):
            bad.append(f)
        pkg, rel = f.split("/", 1)
        manifest["packages"][pkg]["files"][rel] = {"size": path.stat().st_size, "sha256": digest}
    if bad:
        raise OSError(f"checksum mismatch: {', '.join(bad)}")

    # Copy into a staging folder first, so a failed copy leaves the vendored packages and the manifest as they were.
    staging = root / ".vendor-staging"
    shutil.rmtree(staging, ignore_errors=True)
    try:
        for f in files:
            dest = staging / f
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(local[f], dest)
        for pkg in packages:
            shutil.rmtree(root / pkg, ignore_errors=True)
            (staging / pkg).rename(root / pkg)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    manifest["packages"] = dict(sorted(manifest["packages"].items()))
    tmp = manifest_path.with_name(manifest_path.name + ".part")
    tmp.write_text(json.dumps(manifest, indent=2) + "\n")
    tmp.replace(manifest_path)
    print(f"vendored {', '.join(packages)} into {root}")
    return manifest


def main(argv: list[str] | None = None, api: HfApi | None = None, fetch: Callable = hf_hub_download) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("packages", nargs="*", help="package folders in the dataset (default: the vendored ones)")
    parser.add_argument("--revision", default=None, help='"latest", a branch or a commit (default: the vendored one)')
    parser.add_argument("--root", type=Path, default=SIMREADY, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    manifest_path = args.root / "manifest.json"
    old = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
    packages = args.packages or sorted(old.get("packages", {}))
    if not packages:
        parser.error("name the packages to vendor")
    revision = args.revision or old.get("revision") or "latest"
    vendor(sorted(set(packages)), revision, args.root, api, fetch)
    return 0


if __name__ == "__main__":
    sys.exit(main())

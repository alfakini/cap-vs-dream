"""The vendored SimReady props: complete, unchanged since vendoring, and resolved without downloading."""

from __future__ import annotations

import hashlib
import json

import pytest

from phd_cap import assets


def test_every_vendored_file_matches_the_manifest():
    manifest = assets.simready_manifest()
    for package, entry in manifest["packages"].items():
        for rel, meta in entry["files"].items():
            data = (assets.SIMREADY / package / rel).read_bytes()
            assert len(data) == meta["size"], f"{package}/{rel}: wrong size (a Git LFS pointer? run: git lfs pull)"
            assert hashlib.sha256(data).hexdigest() == meta["sha256"], f"{package}/{rel} changed since vendoring"


def test_nothing_unlisted_is_vendored():
    manifest = assets.simready_manifest()
    on_disk = {
        str(p.relative_to(assets.SIMREADY)) for p in assets.SIMREADY.rglob("*") if p.is_file() and p.name != ".DS_Store"
    }
    listed = {f"{pkg}/{rel}" for pkg, entry in manifest["packages"].items() for rel in entry["files"]}
    assert on_disk - {"manifest.json"} == listed


def test_the_battery_tasks_props_resolve():
    assets.check()
    battery = assets.simready_usd("power_battery_9v_a01", "sm_power_battery_9v_a01_01.usd")
    bin_ = assets.simready_usd("box_cardboard_open_a06", "sm_box_cardboard_open_a06_01.usd")
    assert battery.is_file() and bin_.is_file()


def test_a_missing_package_raises_instead_of_downloading():
    with pytest.raises(FileNotFoundError, match=r"vendor_simready\.py"):
        assets.simready_usd("not_a_package_a01", "sm_x.usd")


def test_check_catches_a_git_lfs_pointer(tmp_path, monkeypatch):
    (tmp_path / "toy_a01" / "simready_usd").mkdir(parents=True)
    (tmp_path / "toy_a01" / "simready_usd" / "t.png").write_text("version https://git-lfs.github.com/spec/v1\n")
    manifest = {"revision": "1" * 40, "packages": {"toy_a01": {"files": {"simready_usd/t.png": {"size": 4096}}}}}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    monkeypatch.setattr(assets, "SIMREADY", tmp_path)
    assets.simready_manifest.cache_clear()
    try:
        with pytest.raises(OSError, match="git lfs pull"):
            assets.check()
    finally:
        assets.simready_manifest.cache_clear()

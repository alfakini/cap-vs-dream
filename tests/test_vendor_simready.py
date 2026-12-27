"""scripts/vendor_simready.py against a fake Hugging Face (no network). The script filters the files with
huggingface_hub's own pattern matcher, so the patterns are tested as the library applies them."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("huggingface_hub")  # a dev tool: the instance's Arena venv may not have it

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "vendor_simready.py"
spec = importlib.util.spec_from_file_location("vendor_simready", SCRIPT)
vendor_simready = importlib.util.module_from_spec(spec)
spec.loader.exec_module(vendor_simready)

PKG = "toy_a01"
REV1, REV2 = "1" * 40, "2" * 40
FILES = {
    f"{PKG}/simready_usd/sm_toy.usd": b"#usda 1.0\n",
    f"{PKG}/simready_usd/Textures/t_alb.png": b"\x89PNG texture bytes",
    f"{PKG}/simready_usd/source_assets/t_alb.png": b"\x89PNG texture bytes",  # a copy: left out
    f"{PKG}/simready_usd/source_assets/OmniPBR.mdl": b"mdl 1.4;",
    f"{PKG}/simready_usd/.thumbs/256x256/sm_toy.usd.png": b"thumb",  # left out
    f"{PKG}/.metadata/LICENSE.txt": b"CC-BY 4.0",
    f"{PKG}/README.md": b"left out",
}
LFS = {f"{PKG}/simready_usd/sm_toy.usd", f"{PKG}/simready_usd/Textures/t_alb.png"}


class FakeHub:
    """The parts of huggingface_hub the script uses: resolve_revision, list_repo_tree and hf_hub_download."""

    def __init__(self, tmp: Path, files: dict[str, bytes], latest: str = REV2):
        self.cache, self.files, self.latest = tmp / "cache", files, latest
        self.sha256 = {path: hashlib.sha256(data).hexdigest() for path, data in files.items() if path in LFS}
        self.blob_id = {path: hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest() for path, data in files.items()}

    def resolve_revision(self, repo_id, repo_type, revision):
        return SimpleNamespace(resolved=revision if revision and len(revision) == 40 else self.latest)

    def list_repo_tree(self, repo_id, path_in_repo, recursive, repo_type, revision):
        return [
            SimpleNamespace(
                path=path,
                size=len(data),
                blob_id=self.blob_id[path],
                lfs=SimpleNamespace(sha256=self.sha256[path]) if path in LFS else None,
            )
            for path, data in self.files.items()
            if path.startswith(f"{path_in_repo}/")
        ]

    def fetch(self, repo_id, filename, repo_type, revision):
        local = self.cache / revision / filename
        local.parent.mkdir(parents=True, exist_ok=True)
        local.write_bytes(self.files[filename])
        return str(local)


def run(tmp_path, hub, *argv):
    return vendor_simready.main([*argv, "--root", str(tmp_path / "assets")], api=hub, fetch=hub.fetch)


def test_the_patterns_keep_layers_textures_mdl_and_the_licence(tmp_path):
    run(tmp_path, FakeHub(tmp_path, FILES), PKG, "--revision", "latest")
    manifest = json.loads((tmp_path / "assets" / "manifest.json").read_text())
    assert sorted(manifest["packages"][PKG]["files"]) == [
        ".metadata/LICENSE.txt",
        "simready_usd/Textures/t_alb.png",
        "simready_usd/sm_toy.usd",
        "simready_usd/source_assets/OmniPBR.mdl",
    ]


def test_vendoring_writes_the_files_and_a_manifest(tmp_path):
    run(tmp_path, FakeHub(tmp_path, FILES), PKG, "--revision", "latest")
    manifest = json.loads((tmp_path / "assets" / "manifest.json").read_text())
    assert (manifest["revision"], manifest["license"]) == (REV2, "CC-BY-4.0")
    usd = FILES[f"{PKG}/simready_usd/sm_toy.usd"]
    assert manifest["packages"][PKG]["files"]["simready_usd/sm_toy.usd"] == {
        "size": len(usd),
        "sha256": hashlib.sha256(usd).hexdigest(),
    }
    assert (tmp_path / "assets" / PKG / "simready_usd" / "Textures" / "t_alb.png").read_bytes() == FILES[
        f"{PKG}/simready_usd/Textures/t_alb.png"
    ]


def test_a_new_revision_replaces_the_package(tmp_path):
    run(tmp_path, FakeHub(tmp_path, FILES), PKG, "--revision", REV1)
    newer = {path: data for path, data in FILES.items() if "LICENSE" not in path}
    run(tmp_path, FakeHub(tmp_path, newer), "--revision", "latest")
    assert not (tmp_path / "assets" / PKG / ".metadata" / "LICENSE.txt").exists()
    assert json.loads((tmp_path / "assets" / "manifest.json").read_text())["revision"] == REV2


def test_a_checksum_mismatch_writes_nothing(tmp_path):
    hub = FakeHub(tmp_path, FILES)
    hub.sha256[f"{PKG}/simready_usd/Textures/t_alb.png"] = "0" * 64
    with pytest.raises(OSError, match="checksum mismatch"):
        run(tmp_path, hub, PKG, "--revision", REV2)
    assert not (tmp_path / "assets").exists()


def test_a_file_outside_git_lfs_is_checked_by_its_git_blob_id(tmp_path):
    hub = FakeHub(tmp_path, FILES)
    hub.blob_id[f"{PKG}/.metadata/LICENSE.txt"] = "0" * 40
    with pytest.raises(OSError, match=r"checksum mismatch: .*LICENSE\.txt"):
        run(tmp_path, hub, PKG, "--revision", REV2)
    assert not (tmp_path / "assets").exists()


def test_a_failed_copy_keeps_the_vendored_package(tmp_path, monkeypatch):
    run(tmp_path, FakeHub(tmp_path, FILES), PKG, "--revision", REV1)
    usd = tmp_path / "assets" / PKG / "simready_usd" / "sm_toy.usd"
    manifest = (tmp_path / "assets" / "manifest.json").read_text()

    def disk_full(src, dst):
        raise OSError("No space left on device")

    monkeypatch.setattr(vendor_simready.shutil, "copyfile", disk_full)
    with pytest.raises(OSError, match="No space"):
        run(tmp_path, FakeHub(tmp_path, FILES), "--revision", REV2)
    assert usd.is_file() and (tmp_path / "assets" / "manifest.json").read_text() == manifest
    assert not (tmp_path / "assets" / ".vendor-staging").exists()


def test_a_branch_is_recorded_as_its_commit(tmp_path):
    run(tmp_path, FakeHub(tmp_path, FILES), PKG, "--revision", "main")
    assert json.loads((tmp_path / "assets" / "manifest.json").read_text())["revision"] == REV2


def test_an_unknown_package_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="no package nope_a01"):
        run(tmp_path, FakeHub(tmp_path, FILES), "nope_a01", "--revision", REV2)


def test_packages_at_another_revision_must_move_together(tmp_path):
    run(tmp_path, FakeHub(tmp_path, FILES), PKG, "--revision", REV1)
    with pytest.raises(ValueError, match="share one revision"):
        run(tmp_path, FakeHub(tmp_path, FILES), "other_a01", "--revision", REV2)

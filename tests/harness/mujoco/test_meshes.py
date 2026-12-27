"""The props as MuJoCo meshes: converted from the vendored USD on first use, shaped as the props are, the bin with its
inside kept, and cached by what they were made from. The first run converts the bin (about 20 s)."""

from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pytest

# The dependency group mujoco: this Mac only, never the instance's Arena venv.
pytest.importorskip("pxr")
pytest.importorskip("coacd")
pytest.importorskip("PIL")

from scipy.spatial import ConvexHull

from phd_cap.harness.mujoco import meshes

BIN = ("box_cardboard_open_a06", "sm_box_cardboard_open_a06_01.usd")
BATTERY = ("power_battery_9v_a01", "sm_power_battery_9v_a01_01.usd")


def corners(path: Path) -> np.ndarray:
    """The corners of a binary STL's triangles."""
    data = path.read_bytes()
    record = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")])
    count = int.from_bytes(data[80:84], "little")
    return np.frombuffer(data, dtype=record, count=count, offset=84)["v"].reshape(-1, 3).astype(float)


def inside(point, hull: ConvexHull) -> bool:
    return bool(np.all(hull.equations[:, :3] @ point + hull.equations[:, 3] <= 1e-9))


def test_the_bin_collides_as_its_shape_with_its_inside_kept():
    prop = meshes.prop(*BIN, parts=True)
    assert np.allclose(np.ptp(prop.hull, axis=0), (0.611, 0.505, 0.302), atol=0.002)  # the box, unscaled
    assert len(prop.visual) == 3  # one per material
    parts = [ConvexHull(corners(prop.folder / part)) for part in prop.parts]
    assert len(parts) > 1
    x, y, _ = (prop.hull.min(axis=0) + prop.hull.max(axis=0)) / 2  # the middle of its footprint
    assert not any(inside((x, y, 0.15), part) for part in parts)  # halfway up: one hull would fill the bin
    assert any(inside((x, y, 0.002), part) for part in parts)  # in its 4 mm floor


def test_a_convex_prop_is_not_decomposed():
    prop = meshes.prop(*BATTERY, parts=False)
    assert prop.parts == () and len(prop.visual) == 1
    assert np.allclose(np.ptp(prop.hull, axis=0), (0.0175, 0.027, 0.0534), atol=0.001)


def test_a_prop_is_converted_once(monkeypatch):
    first = meshes.prop(*BATTERY, parts=False)

    def convert(*args):
        raise AssertionError("converted again")

    monkeypatch.setattr(meshes, "_convert", convert)
    assert meshes.prop(*BATTERY, parts=False).folder == first.folder


def test_a_change_of_settings_makes_a_new_conversion(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    before = meshes.prop(*BATTERY, parts=False).folder
    monkeypatch.setattr(meshes, "FORMAT", meshes.FORMAT + 1)
    after = meshes.prop(*BATTERY, parts=False).folder
    assert before != after
    assert sorted(before.parent.iterdir()) == sorted([before, after])  # no half-made folder left behind
    assert before.parent == tmp_path / "phd-cap" / "mujoco" / "power_battery_9v_a01"


def test_a_material_with_more_triangles_than_mujoco_reads_is_cut_into_slabs(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    whole = meshes.prop(*BATTERY, parts=False)
    count = len(corners(whole.folder / whole.visual[0][0])) // 3
    monkeypatch.setattr(meshes, "MAX_FACES", count // 3 + 1)
    monkeypatch.setattr(meshes, "FORMAT", meshes.FORMAT + 1)  # a new conversion
    cut = meshes.prop(*BATTERY, parts=False)
    assert len(cut.visual) == 3 and {rgb for _, rgb in cut.visual} == {whole.visual[0][1]}
    pieces = [corners(cut.folder / file) for file, _ in cut.visual]
    assert sum(len(p) for p in pieces) // 3 == count and all(len(p) // 3 <= meshes.MAX_FACES for p in pieces)
    # cut across the battery's height (its longest side): the slabs' triangle centres follow one another up it
    heights = [p.reshape(-1, 3, 3).mean(axis=1)[:, 2] for p in pieces]
    assert all(low.max() <= high.min() + 1e-6 for low, high in itertools.pairwise(heights))


def test_a_prop_that_is_not_vendored_is_refused():
    with pytest.raises(FileNotFoundError, match=r"vendor_simready\.py"):
        meshes.prop("not_a_package_a01", "sm_x.usd", parts=False)

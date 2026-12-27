"""``yam_arena_rec``: the stock embodiment plus published states and a trace of the objects."""

from __future__ import annotations

import importlib
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from inspect_robots.types import Observation, StepResult
from yam_arena import inspect_embodiment, task_file

from phd_cap.harness import embodiment, hooks
from phd_cap.harness.runs import TASKS

T1 = TASKS / "T1" / "task.py"


def states(x):
    zero = np.zeros(3)
    pos = np.array([x, 0.0, 0.8])
    return {
        name: task_file.ObjectState(pos, np.array([0, 0, 0, 1.0]), zero, zero, pos - 0.01, pos + 0.01)
        for name in task_file.load(T1).names
    }


@pytest.fixture
def rec(monkeypatch):
    """The embodiment with the simulator's reset and step replaced: each step moves the objects 1 cm. What it
    publishes is forgotten after the test."""
    monkeypatch.setattr(embodiment, "_LIVE", {})
    emb = embodiment.yam_arena_rec_embodiment(task=str(T1), trace_every=2)
    world = {"x": 0.1}
    monkeypatch.setattr(emb, "_read_states", lambda: states(world["x"]))
    monkeypatch.setattr(inspect_embodiment.YamArenaEmbodiment, "reset", lambda self, scene, *, seed=None: Observation())

    def step(self, action):
        world["x"] += 0.01
        return StepResult(observation=Observation(), info={"score": 0.5})

    monkeypatch.setattr(inspect_embodiment.YamArenaEmbodiment, "step", step)
    return emb


def test_it_is_the_stock_embodiment_under_its_own_name_and_needs_a_task_file():
    emb = embodiment.yam_arena_rec_embodiment(task=str(T1))
    assert emb.info.name == "yam_arena_rec" and emb.info.environment_id.endswith("-task-task")
    assert task_file.lookup(emb.info.environment_id) is not None  # the policy finds the task through this
    with pytest.raises(ValueError, match="task file"):
        embodiment.yam_arena_rec_embodiment()
    with pytest.raises(ValueError, match="trace_every"):
        embodiment.yam_arena_rec_embodiment(task=str(T1), trace_every=0)


def test_reset_and_every_step_publish_the_objects_exact_states(rec):
    env_id = rec.info.environment_id
    with pytest.raises(LookupError):
        embodiment.live_states("nothing-published-for-this")
    rec.reset(None)
    assert embodiment.live_states(env_id)["battery"].pos[0] == pytest.approx(0.1)
    rec.step(None)
    assert embodiment.live_states(env_id)["battery"].pos[0] == pytest.approx(0.11)


def test_every_nth_step_adds_the_free_objects_positions_to_info_and_keeps_the_rest(rec):
    rec.reset(None)
    first, second, third = rec.step(None), rec.step(None), rec.step(None)
    assert "objects" not in first.info and "objects" not in third.info
    assert second.info["score"] == 0.5  # the stock embodiment's info is kept
    assert set(second.info["objects"]) == set(task_file.load(T1).free_objects)
    assert second.info["objects"]["battery"] == [0.12, 0.0, 0.8]
    rec.reset(None)  # the count starts again
    assert "objects" not in rec.step(None).info and "objects" in rec.step(None).info


# -- frames at a render size of their own (-E frame_width, -E frame_height) -------------------------------------------


def test_a_render_size_needs_both_sides_and_positive_ones():
    assert embodiment.yam_arena_rec_embodiment(task=str(T1)).frame_size is None
    assert embodiment.yam_arena_rec_embodiment(task=str(T1), frame_width=1280, frame_height=720).frame_size == (
        1280,
        720,
    )
    with pytest.raises(ValueError, match="together"):
        embodiment.yam_arena_rec_embodiment(task=str(T1), frame_width=1280)
    with pytest.raises(ValueError, match="positive"):
        embodiment.yam_arena_rec_embodiment(task=str(T1), frame_width=1280, frame_height=0)


ARMS = """
class BimanualYamEmbodiment:
    def __init__(self, enable_cameras=False, cam_height=360, cam_width=640, rig=None):
        self.size = (cam_width, cam_height)
"""


@pytest.fixture
def arms_module(tmp_path, monkeypatch):
    """A stand-in for yam_arena.embodiment (which needs Isaac Sim): a module on the path, not imported yet."""
    name = f"fake_arms_{tmp_path.name}"
    (tmp_path / f"{name}.py").write_text(ARMS)
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(embodiment, "ARMS_MODULE", name)
    yield name
    sys.modules.pop(name, None)


def test_the_cameras_are_built_at_the_render_size_when_yam_arena_imports_them_and_put_back_after(arms_module):
    with embodiment.render_size(1280, 720):
        module = importlib.import_module(arms_module)  # as yam_arena's sim start imports it, after Isaac Sim is up
        assert module.BimanualYamEmbodiment(enable_cameras=True, rig="station").size == (1280, 720)
    assert module.BimanualYamEmbodiment().size == (640, 360)  # the stock class again
    assert not any(isinstance(f, hooks._PatchOnImport) and f.name == arms_module for f in sys.meta_path)


def test_a_module_already_imported_is_patched_at_once_and_put_back_after(arms_module):
    module = importlib.import_module(arms_module)
    with embodiment.render_size(1280, 720):
        assert module.BimanualYamEmbodiment().size == (1280, 720)
    assert module.BimanualYamEmbodiment().size == (640, 360)


class Buffer:
    """Isaac Lab's ProxyArray: the data behind ``.torch``, here a NumPy array (``frames`` accepts either)."""

    def __init__(self, array):
        self.torch = np.asarray(array)


def camera(width, height, x):
    rgba = np.zeros((1, height, width, 4), dtype=np.uint8)
    rgba[..., 0] = 200
    data = SimpleNamespace(
        output={"rgb": Buffer(rgba)},
        pos_w=Buffer([[x, 0.0, 1.2]]),
        quat_w_ros=Buffer([[0.0, 0.0, 0.0, 1.0]]),
        intrinsic_matrices=Buffer([np.diag([780.0, 780.0, 1.0])]),
    )
    return SimpleNamespace(data=data)


def test_live_frames_reads_each_camera_at_its_render_size_with_its_pose_and_intrinsics(rec):
    rec.frame_size = (64, 36)  # set as -E frame_width/frame_height would
    rec._base = SimpleNamespace(scene={name: camera(64, 36, i) for i, name in enumerate(embodiment.DEFAULT_CAMERAS)})
    with pytest.raises(LookupError):
        embodiment.live_frames("nothing-rendered-for-this")
    rec.reset(None)
    frames = embodiment.live_frames(rec.info.environment_id)
    assert set(frames) == {"top_cam", "left_cam", "right_cam"}
    top = frames["top_cam"]
    assert top.rgb.shape == (36, 64, 3) and top.rgb.dtype == np.uint8 and top.rgb[0, 0, 0] == 200  # alpha dropped
    assert frames["left_cam"].pos == pytest.approx([1.0, 0.0, 1.2]) and top.k[0, 0] == 780.0
    assert top.rot_xyzw == pytest.approx([0, 0, 0, 1.0])
    rec.close()  # the simulator is gone: no frames to read
    with pytest.raises(LookupError):
        embodiment.live_frames(rec.info.environment_id)


def test_the_frames_are_copied_at_each_step_so_the_program_never_reads_the_cameras(rec):
    """The CaP program reads frames from its own thread: what it gets was copied on the simulator's, at the step."""
    rec.frame_size = (64, 36)
    cameras = {name: camera(64, 36, i) for i, name in enumerate(embodiment.DEFAULT_CAMERAS)}
    rec._base = SimpleNamespace(scene=cameras)
    rec.reset(None)
    rec._base = None  # reading the simulator now would fail
    assert embodiment.live_frames(rec.info.environment_id)["top_cam"].rgb[0, 0, 0] == 200


def test_a_run_without_a_render_size_publishes_no_frames(rec):
    rec.reset(None)
    with pytest.raises(LookupError, match="frame_width"):
        embodiment.live_frames(rec.info.environment_id)

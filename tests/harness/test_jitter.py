"""Yaw jitter: a seeded reset turns the loose parts by their task file's ``YAW_JITTER``, from a generator of its own,
on both yam_arena embodiments, and leaves a fixed layout fixed."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest
from yam_arena import inspect_embodiment, task_file

from phd_cap.harness import embodiment, jitter
from phd_cap.harness.runs import TASKS

T1 = TASKS / "T1" / "task.py"


def module(objects, yaw_jitter=None):
    """A stand-in task file's module: ``objects`` as (name, loose) pairs."""
    out = SimpleNamespace(OBJECTS=[SimpleNamespace(name=n, free=loose) for n, loose in objects])
    if yaw_jitter is not None:
        out.YAW_JITTER = yaw_jitter
    return out


def test_one_range_turns_every_loose_part_and_a_dict_the_parts_it_names():
    objects = [("bin", False), ("battery", True), ("block", True)]
    assert jitter.ranges(module(objects, math.pi)) == {"battery": math.pi, "block": math.pi}
    assert jitter.ranges(module(objects, {"battery": 1.0})) == {"battery": 1.0, "block": 0.0}
    assert jitter.ranges(module(objects)) == {"battery": 0.0, "block": 0.0}  # without YAW_JITTER, nothing turns


def test_a_range_out_of_bounds_or_for_a_fixed_object_is_refused():
    objects = [("bin", False), ("battery", True)]
    with pytest.raises(ValueError, match="not loose"):
        jitter.ranges(module(objects, {"bin": 1.0}))
    with pytest.raises(ValueError, match=r"\[0, pi\]"):
        jitter.ranges(module(objects, -0.1))
    with pytest.raises(ValueError, match=r"\[0, pi\]"):
        jitter.ranges(module(objects, {"battery": 4.0}))


def test_the_turns_come_from_their_own_generator_and_stay_within_each_parts_range():
    objects = [("a", True), ("b", True), ("c", True)]
    wide, narrow = module(objects, math.pi), module(objects, {"a": math.pi, "b": 0.1})
    turns = jitter.draws(wide, 7)
    rng = np.random.default_rng([7, 1])
    assert turns == pytest.approx({n: rng.uniform(-1.0, 1.0) * math.pi for n in "abc"})
    assert jitter.draws(wide, 7) == turns and jitter.draws(wide, 8) != turns  # the seed decides
    # A part's turn does not depend on the others' ranges: each is its own draw, scaled.
    assert jitter.draws(narrow, 7)["a"] == turns["a"]
    assert abs(jitter.draws(narrow, 7)["b"]) <= 0.1 and jitter.draws(narrow, 7)["c"] == 0.0


def test_a_turn_is_about_the_vertical_and_composes_with_the_orientation_it_starts_from():
    def yaw_of(q):
        x, y, z, w = q
        return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))

    q = jitter.turn_xyzw((0.0, 0.0, 0.0, 1.0), 0.7)
    assert q == pytest.approx((0.0, 0.0, math.sin(0.35), math.cos(0.35)))
    start = (0.0, 0.0, math.sin(math.pi / 4), math.cos(math.pi / 4))  # spawned turned a quarter (T4's relay)
    assert yaw_of(jitter.turn_xyzw(start, 0.5)) == pytest.approx(math.pi / 2 + 0.5)
    # Tipped 0.6 rad about x, then turned 1 rad about the world's vertical: the turn's quaternion times the tilt's.
    # The other order would turn it about its own tipped axis, and y would come out negative.
    tipped = np.array([math.sin(0.3), 0.0, 0.0, math.cos(0.3)])
    turned = jitter.turn_xyzw(tipped, 1.0)
    c, s = math.cos(0.5), math.sin(0.5)
    assert turned == pytest.approx((c * math.sin(0.3), s * math.sin(0.3), s * math.cos(0.3), c * math.cos(0.3)))
    assert jitter.turn_xyzw(np.stack([start, tipped]), 0.5).shape == (2, 4)  # an array of orientations


@pytest.mark.parametrize("path", sorted(TASKS.glob("T*/task.py")), ids=lambda path: path.parent.name)
def test_every_task_turns_its_loose_parts_and_never_its_boxes(path):
    task = task_file.load(path)
    ranges = jitter.ranges(task)
    assert set(ranges) == set(task.free_objects)
    assert all(r > 0 for r in ranges.values()), "a loose part never turns"


def test_the_hook_is_on_the_stock_embodiments_class_so_both_embodiments_turn_the_parts():
    task_file.load(T1)  # a task file imports phd_cap.harness.jitter
    assert getattr(inspect_embodiment.YamArenaEmbodiment.reset, "turns_parts", False)
    assert embodiment.YamArenaRecEmbodiment.reset is not inspect_embodiment.YamArenaEmbodiment.reset  # it calls super


class Tensor(np.ndarray):
    """A NumPy array with the few torch methods the hook calls on a pose."""

    device = "cpu"

    def clone(self):
        return self.copy()

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return np.asarray(self)


def test_a_turned_part_is_written_at_yam_arenas_shift_for_the_seed_turned_and_still():
    """The hook writes a turned part's whole pose, so it draws yam_arena's shifts again: one per loose object, in the
    task file's order, from ``default_rng(seed)``. The block comes first and does not turn: its draw is taken all the
    same, and nothing is written for it. Isaac Lab's scene and torch are stood in for by NumPy."""
    written = {}

    def part(name, xyz, quat):
        pose = np.array([[*xyz, *quat]]).view(Tensor)
        data = SimpleNamespace(
            default_root_pose=SimpleNamespace(torch=pose), default_root_vel=SimpleNamespace(torch=np.ones((1, 6)))
        )
        return SimpleNamespace(
            data=data,
            write_root_pose_to_sim_index=lambda root_pose: written.update({(name, "pose"): root_pose}),
            write_root_velocity_to_sim_index=lambda root_velocity: written.update({(name, "velocity"): root_velocity}),
        )

    class Scene(dict):
        env_origins = np.array([[10.0, 20.0, 0.0]]).view(Tensor)  # where this environment stands in the world

    quarter = (0.0, 0.0, math.sin(math.pi / 4), math.cos(math.pi / 4))  # spawned turned a quarter (T4's relay)
    scene = Scene(
        block=part("block", (0.0, 0.15, 0.77), (0.0, 0.0, 0.0, 1.0)), relay=part("relay", (0.2, -0.1, 0.76), quarter)
    )
    torch = SimpleNamespace(
        tensor=lambda data, dtype=None, device=None: np.asarray(data, dtype=dtype).view(Tensor),
        zeros_like=np.zeros_like,
    )
    emb = SimpleNamespace(
        _torch=torch, _base=SimpleNamespace(scene=scene), _free_objects=["block", "relay"], object_jitter=0.03
    )
    jitter._write_turns(emb, 3, {"block": 0.0, "relay": 0.5})
    rng = np.random.default_rng(3)
    rng.uniform(-0.03, 0.03, size=2)  # the block's shift, which yam_arena draws first
    shift = rng.uniform(-0.03, 0.03, size=2)
    assert set(written) == {("relay", "pose"), ("relay", "velocity")}  # the block stays as yam_arena put it
    pose = written["relay", "pose"]
    assert pose[0, :3] == pytest.approx((10.2 + shift[0], 19.9 + shift[1], 0.76))
    assert pose[0, 3:] == pytest.approx((0.0, 0.0, math.sin(math.pi / 4 + 0.25), math.cos(math.pi / 4 + 0.25)))
    assert not written["relay", "velocity"].any()  # at rest, whatever speed the last trial left it
    assert scene["relay"].data.default_root_pose.torch[0, :3] == pytest.approx((0.2, -0.1, 0.76))  # a copy was moved


class FakeEnv:
    """Records the order of what the reset does to the env."""

    def __init__(self, log):
        self.log = log

    def reset(self):
        self.log.append("env.reset")

    def step(self, action):
        self.log.append("env.step")


@pytest.fixture
def stock(monkeypatch):
    """yam_arena's T1 embodiment with its Isaac Sim reset replaced by one that logs what it does in order: it resets
    the env, shifts the parts (when seeded and jittered), then steps to settle."""
    log: list[str] = []
    emb = inspect_embodiment.yam_arena_embodiment(task=str(T1))
    emb._env = FakeEnv(log)
    monkeypatch.setattr(emb, "_ensure_sim", lambda goal: None)  # fails if yam_arena renames what the hook calls

    def isaac_reset(self, scene, *, seed=None):
        self._env.reset()
        if seed is not None and self.object_jitter > 0:
            log.append("shift")
        for _ in range(3):
            self._env.step(None)
        return "observation"

    monkeypatch.setattr(inspect_embodiment.YamArenaEmbodiment, "reset", isaac_reset)  # undone after the test
    jitter._patch(inspect_embodiment)  # hook the stand-in as the module's import hooks yam_arena's own
    monkeypatch.setattr(jitter, "_write_turns", lambda e, seed, yaws: log.append(("turn", seed, len(yaws))))
    return emb, log


def test_a_seeded_reset_turns_the_parts_after_the_shift_and_before_the_settle(stock):
    emb, log = stock
    assert emb.reset(SimpleNamespace(instruction="x"), seed=3) == "observation"
    assert log == ["env.reset", "shift", ("turn", 3, 5), "env.step", "env.step", "env.step"]
    assert isinstance(emb._env, FakeEnv)  # the env is the embodiment's own again


def test_an_unseeded_or_unjittered_reset_turns_nothing(stock):
    emb, log = stock
    emb.reset(SimpleNamespace(instruction="x"))
    assert log == ["env.reset", "env.step", "env.step", "env.step"]
    log.clear()
    emb.object_jitter = 0.0  # the demo's fixed layout
    emb.reset(SimpleNamespace(instruction="x"), seed=3)
    assert log == ["env.reset", "env.step", "env.step", "env.step"]

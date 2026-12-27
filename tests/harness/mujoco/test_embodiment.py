"""``yam_mujoco``: yam_arena's contract in MuJoCo. A seed gives yam_arena's layout, a step lasts one control period,
and the object states are what the task files read."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("mujoco")  # the dependency group mujoco: this Mac only, never the instance's Arena venv

from inspect_robots.types import Action
from inspect_robots_yam.packing import pack
from yam_arena import inspect_embodiment, task_file
from yam_arena.constants import READY

from phd_cap.harness import jitter
from phd_cap.harness.mujoco.embodiment import yam_mujoco_embodiment
from phd_cap.harness.runs import TASKS

T1 = TASKS / "T1" / "task.py"
T = task_file.load(T1).module
SCENE = SimpleNamespace(instruction="Put the 9-volt battery in the cardboard picking bin.", target=None)
CAMERAS = {"cam_width": 320, "cam_height": 176, "control_hz": 20}
MM = 0.001


@pytest.fixture(scope="module")
def t1():
    emb = yam_mujoco_embodiment(task=str(T1), **CAMERAS)
    yield emb
    emb.close()


def hold_ready() -> Action:
    return Action(data=pack(np.r_[READY, 1.0], np.r_[READY, 1.0]))


def test_the_contract_is_yam_arenas():
    ours = yam_mujoco_embodiment(task=str(T1), **CAMERAS).info
    stock = inspect_embodiment.yam_arena_embodiment(task=str(T1), **CAMERAS).info  # no Isaac Sim until a reset
    assert np.array_equal(ours.action_space.low, stock.action_space.low)
    assert np.array_equal(ours.action_space.high, stock.action_space.high)
    assert ours.observation_space == stock.observation_space
    assert (ours.control_hz, ours.capabilities, ours.environment_revision) == (
        stock.control_hz,
        stock.capabilities,
        stock.environment_revision,
    )
    assert ours.name == "yam_mujoco" and ours.environment_id.startswith("mujoco-")
    assert "-station-" in ours.environment_id  # where yam_scripted finds the station's arm bases
    assert task_file.lookup(ours.environment_id).path == T1


def test_a_task_file_is_required():
    with pytest.raises(ValueError, match="task file"):
        yam_mujoco_embodiment()


def test_a_reset_settles_every_object_where_the_task_puts_it(t1):
    obs = t1.reset(SCENE)
    states = t1.object_states()
    battery = states["battery"]
    assert np.allclose(battery.pos, (*T.BATTERY_XY, T.TOP + T.BATTERY_SIZE[2] / 2), atol=2 * MM)
    assert np.allclose(battery.high - battery.low, T.BATTERY_SIZE, atol=MM)
    for block in T.BLOCKS:
        assert np.allclose(states[block.name].pos, block.pos, atol=2 * MM)
        assert np.allclose(states[block.name].high - states[block.name].low, block.size, atol=0.1 * MM)
    bin_ = states["picking_bin"]
    assert np.allclose(bin_.pos[:2], T.BIN_XY, atol=2 * MM)
    assert np.allclose(bin_.high - bin_.low, (2 * T.BIN_HALF[0], 2 * T.BIN_HALF[1], T.BIN_BACK), atol=2 * MM)
    assert bin_.low[2] == pytest.approx(T.TOP, abs=MM)
    assert all(states[name].resting() for name in t1.task.free_objects)
    assert t1.task.score(states) == 0.0
    images = {name: (img.shape, img.dtype) for name, img in obs.images.items()}
    assert images == dict.fromkeys(("top_cam", "left_cam", "right_cam"), ((176, 320, 3), np.uint8))
    assert np.allclose(obs.state["joint_pos"], pack(np.r_[READY, 1.0], np.r_[READY, 1.0]), atol=0.02)
    assert obs.state_time == 0.0


def test_a_seed_shifts_the_loose_objects_as_yam_arena_does(t1):
    """yam_arena draws one shift per free object from default_rng(seed), in the task file's order: same layouts."""
    t1.reset(SCENE, seed=3)
    states = t1.object_states()
    rng = np.random.default_rng(3)
    for name in t1.task.free_objects:
        spec = next(o for o in t1.task.objects if o.name == name)
        shift = rng.uniform(-t1.object_jitter, t1.object_jitter, size=2)
        assert np.allclose(states[name].pos[:2], np.array(spec.pos[:2]) + shift, atol=2 * MM), name
    assert np.allclose(states["picking_bin"].pos[:2], T.BIN_XY, atol=2 * MM)  # fixed: never shifted


def _yaw(quat_xyzw) -> float:
    x, y, z, w = quat_xyzw
    return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def test_a_seed_turns_the_loose_objects_as_the_hook_on_yam_arena_does(t1):
    """phd_cap.harness.jitter turns each loose part by its draw for the seed, about the vertical."""
    t1.reset(SCENE, seed=3)
    states = t1.object_states()
    turns = jitter.draws(t1.task, 3)
    assert any(abs(t) > 0.1 for t in turns.values())
    for name in t1.task.free_objects:
        spec = next(o for o in t1.task.objects if o.name == name)
        assert np.cos(_yaw(states[name].quat_xyzw) - spec.yaw - turns[name]) == pytest.approx(1.0, abs=1e-4), name
    t1.reset(SCENE)  # no seed: no turn
    states = t1.object_states()
    for name in t1.task.free_objects:
        spec = next(o for o in t1.task.objects if o.name == name)
        assert np.cos(_yaw(states[name].quat_xyzw) - spec.yaw) == pytest.approx(1.0, abs=1e-4), name


def test_a_step_lasts_one_control_period_and_scores_the_task(t1):
    t1.reset(SCENE)
    result = t1.step(hold_ready())
    assert result.observation.state_time == pytest.approx(1 / 20)
    assert result.info == {"success": False, "score": 0.0}
    assert not result.terminated


def test_targets_beyond_the_joint_limits_are_clipped(t1):
    t1.reset(SCENE)
    t1.step(Action(data=np.full(14, 100.0)))
    ctrl = t1._data.ctrl
    low, high = t1._model.actuator_ctrlrange.T
    assert np.all((ctrl >= low - 1e-9) & (ctrl <= high + 1e-9))


def test_a_cylinder_and_a_sphere_land_on_the_tabletop_and_measure_their_size(tmp_path):
    """A cylinder and a sphere fall onto the built-in tabletop and measure their size."""
    path = tmp_path / "shapes.py"
    path.write_text(
        '"""A cylinder and a sphere."""\n'
        "from yam_arena.task_file import Cylinder, Sphere\n"
        'SCENE = "tabletop"\n'
        "OBJECTS = [\n"
        '    Cylinder("can", pos=(0.35, 0.1, 0.80), radius=0.03, height=0.1, mass=0.2),\n'
        '    Sphere("ball", pos=(0.35, -0.1, 0.80), radius=0.025, mass=0.05),\n'
        "]\n"
    )
    emb = yam_mujoco_embodiment(task=str(path), **CAMERAS)
    emb.reset(SCENE)
    states = emb.object_states()
    emb.close()
    assert np.allclose(states["can"].high - states["can"].low, (0.06, 0.06, 0.1), atol=MM)
    assert states["can"].low[2] == pytest.approx(0.75, abs=MM)  # on the tabletop's table
    assert np.allclose(states["ball"].high - states["ball"].low, 0.05, atol=1e-9)
    assert states["ball"].low[2] == pytest.approx(0.75, abs=MM)

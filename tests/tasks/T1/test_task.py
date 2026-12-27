"""Offline checks (no GPU, no network): the task file loads, the scorer covers each outcome, the layout leaves room
however a seeded reset shifts and turns the parts, and the primitives can do the task on it."""

from __future__ import annotations

import itertools
import math
import pathlib

import numpy as np
import pytest
from yam_arena.task_file import ObjectState, load

TASK_DIR = pathlib.Path(__file__).resolve().parents[3] / "tasks" / "T1"
TASK = load(TASK_DIR / "task.py")
T = TASK.module


def _state(pos, vel=(0.0, 0.0, 0.0), spin=(0.0, 0.0, 0.0), quat=(0.0, 0.0, 0.0, 1.0)):
    pos = np.asarray(pos, float)
    return ObjectState(
        pos=pos,
        quat_xyzw=np.asarray(quat, float),
        lin_vel=np.asarray(vel, float),
        ang_vel=np.asarray(spin, float),
        low=pos - 0.01,
        high=pos + 0.01,
    )


def _tipped(axis, angle):
    """The quaternion (x, y, z, w) of a turn ``angle`` about the horizontal ``axis`` ("x" or "y")."""
    s = math.sin(angle / 2)
    return (s, 0.0, 0.0, math.cos(angle / 2)) if axis == "x" else (0.0, s, 0.0, math.cos(angle / 2))


FLOOR = T.TOP + T.BIN_FLOOR


def _start(**moved):
    """Every object where it starts (centres), with ``moved`` objects at new centres."""
    out = {
        "picking_bin": _state((*T.BIN_XY, T.TOP + 0.05)),
        "battery": _state((*T.BATTERY_XY, T.TOP + 0.028)),
        **{b.name: _state(b.pos) for b in T.BLOCKS},
    }
    out.update({k: _state(v) if not isinstance(v, ObjectState) else v for k, v in moved.items()})
    return out


def test_loads():
    assert TASK.scene == "station"
    assert set(TASK.free_objects) == {"battery", "red_block", "blue_block", "green_block", "yellow_block"}


def test_the_start_scores_zero():
    assert T.score(_start()) == 0.0
    assert not T.success(_start())


def test_battery_upright_in_bin_succeeds():
    objects = _start(battery=(*T.BIN_XY, T.TOP + T.BIN_FLOOR + 0.027))
    assert T.success(objects) is True and T.score(objects) == 1.0


def test_battery_on_its_side_in_bin_succeeds():
    """Lying on its 17.5 mm side (tipped a quarter about x): 2.7 cm tall, its centre 1.35 cm above the floor."""
    on_side = _state((T.BIN_XY[0] + 0.05, T.BIN_XY[1] - 0.06, FLOOR + 0.0135), quat=_tipped("x", math.pi / 2))
    assert T.success(_start(battery=on_side))


def test_battery_at_rest_on_the_floor_whichever_way_up_succeeds():
    """Leaning on a wall at 30 degrees, its lowest corner on the floor: inside the bin, let go and still."""
    tilt = math.radians(30)
    half_height = (0.027 * math.sin(tilt) + 0.0534 * math.cos(tilt)) / 2
    leaning = _state((T.BIN_XY[0] - 0.08, T.BIN_XY[1], FLOOR + half_height), quat=_tipped("x", tilt))
    assert T.success(_start(battery=leaning)) is True and T.score(_start(battery=leaning)) == 1.0


def test_battery_held_still_in_the_bin_above_its_floor_is_not_let_go():
    """In the fingers below the rim, 2 cm above the floor and motionless: half, as if carried."""
    held = _start(battery=(*T.BIN_XY, FLOOR + 0.0267 + 0.02))
    assert T.success(held) is False and T.score(held) == 0.5


def test_battery_on_its_side_held_above_the_floor_is_not_let_go():
    """Lying on its side its box is 2.7 cm tall, not 5.3: held 2 cm up, its lowest point is 2 cm above the floor.
    Read as upright it would seem to rest there."""
    held = _state((*T.BIN_XY, FLOOR + 0.0135 + 0.02), quat=_tipped("x", math.pi / 2))
    assert T.success(_start(battery=held)) is False and T.score(_start(battery=held)) == 0.5


def test_battery_carried_or_falling_inside_the_bin_is_half():
    objects = _start(battery=_state((*T.BIN_XY, T.TOP + 0.08), vel=(0.0, 0.0, -0.3)))
    assert T.success(objects) is False and T.score(objects) == 0.5


def test_battery_above_the_bins_walls_is_a_plain_false():
    objects = _start(battery=(*T.BIN_XY, T.TOP + T.BIN_BACK + 0.02))
    assert T.success(objects) is False and T.score(objects) == 0.0


def test_battery_moving_or_rocking_on_the_bin_floor_is_half():
    moving = _state((*T.BIN_XY, T.TOP + 0.03), vel=(0.05, 0.0, 0.0))
    assert T.score(_start(battery=moving)) == 0.5
    rocking = _state((*T.BIN_XY, T.TOP + 0.03), spin=(0.0, 1.0, 0.0))
    assert T.score(_start(battery=rocking)) == 0.5


def test_battery_lifted_elsewhere_scores_zero():
    assert T.score(_start(battery=(0.15, 0.0, T.TOP + 0.10))) == 0.0


def test_battery_on_rim_or_outside_is_not_in():
    rim = (T.BIN_XY[0], T.BIN_XY[1] + T.BIN_HALF[1] - T.INSIDE_MARGIN + 0.001, T.TOP + 0.03)
    beside = (T.BIN_XY[0], T.BIN_XY[1] + T.BIN_HALF[1] + 0.02, T.TOP + 0.028)
    for pos in (rim, beside):
        assert T.score(_start(battery=pos)) == 0.0


@pytest.mark.parametrize("block", [b.name for b in T.BLOCKS])
def test_a_block_in_the_bin_scores_zero(block):
    objects = _start(battery=(*T.BIN_XY, T.TOP + 0.028), **{block: (T.BIN_XY[0] + 0.06, T.BIN_XY[1], T.TOP + 0.022)})
    assert not T.success(objects) and T.score(objects) == 0.0


def test_an_object_off_the_table_scores_zero():
    objects = _start(battery=(*T.BIN_XY, T.TOP + 0.028), green_block=(0.4, 0.7, 0.3))
    assert T.score(objects) == 0.0
    assert T.score(_start(battery=(*T.BIN_XY, 0.3))) == 0.0  # fallen under the bin: not "inside" it, moving


def test_a_state_that_is_not_finite_scores_zero():
    """With the battery at rest in the bin, so that the zero is the check's: a position that is no number is neither
    over the bin nor fallen, and without the check the trial would score 1."""
    done = (*T.BIN_XY, FLOOR + 0.0267)
    block = _start()["red_block"].pos
    assert T.score(_start(battery=done)) == 1.0
    assert T.score(_start(battery=done, red_block=(np.nan, *block[1:]))) == 0.0
    assert T.score(_start(battery=done, red_block=_state(block, vel=(np.nan, 0.0, 0.0)))) == 0.0
    assert T.score(_start(battery=(np.nan, 0.0, T.TOP))) == 0.0


# -- the layout ------------------------------------------------------------------------------------------------------

LOOSE = [T.BATTERY, *T.BLOCKS]


def test_every_loose_object_turns(layout):
    assert layout.spread(T, T.BATTERY) == math.pi and all(layout.spread(T, b) == math.pi / 4 for b in T.BLOCKS)


def test_no_two_objects_can_touch_whatever_the_layout(layout):
    for a, b in itertools.combinations(LOOSE, 2):
        gap = layout.gap(layout.placed(T, a), layout.placed(T, b))
        assert gap > layout.GAP, f"{a.name} and {b.name} can touch: gap {gap:.4f}"


def test_the_open_fingers_around_the_battery_stay_clear_of_every_block(layout):
    for block in T.BLOCKS:
        gap = layout.finger_gap(layout.placed(T, T.BATTERY), layout.placed(T, block), T.TOP)
        assert gap > layout.GAP, f"{block.name} can be under a finger: gap {gap:.4f}"


def test_no_object_can_reach_the_bin_or_come_near_an_arms_base(layout):
    bin_ = layout.fixed_box("bin", T.BIN_XY, T.BIN_HALF)
    for obj in LOOSE:
        assert layout.gap(layout.placed(T, obj), bin_) > layout.GAP, obj.name
        assert layout.base_clearance(obj.pos[:2]) > layout.BASE_CLEARANCE, obj.name


def test_an_arm_picks_the_battery_and_lets_it_go_in_the_bin_wherever_and_however_it_lies(layout):
    bin_ = layout.box_located(T.BIN_XY, T.BIN_HALF, T.BIN_BACK, T.TOP)
    for xy, turn in layout.layouts(T.BATTERY_XY, layout.spread(T, T.BATTERY)):
        move = layout.pick_and_drop(T.BATTERY, xy, bin_, T.TOP, turn)
        assert move.arm is not None and move.drop is not None, (xy, turn)


def test_the_demo_grips_the_battery_as_the_primitives_do(layout):
    from yam_arena.station import BASES

    from phd_cap.cap import motion

    demo = load(TASK_DIR / "demo.py").module
    yaw = motion.wrist_yaw(layout.grip(T.BATTERY, 0.0, T.TOP), BASES["right"], T.BATTERY_XY)
    assert yaw == pytest.approx(demo.YAW)
    battery = layout.located(T.BATTERY, T.BATTERY_XY, T.TOP)
    assert motion.grasp_z(battery) == pytest.approx(T.TOP + demo.GRIP_Z, abs=1e-3)


# -- the primitives can do it ----------------------------------------------------------------------------------------


def test_the_primitives_put_the_battery_in_the_bin_on_every_dry_layout(layout):
    for seed in range(5):
        skills = layout.dry_skills(TASK, seed)
        picked = skills.pick("battery")
        placed = skills.place("cardboard picking bin")
        assert picked.ok and placed.ok, f"layout {seed}: pick {picked.reason}, place {placed.reason}"
        assert skills.is_inside("battery", "cardboard picking bin"), f"layout {seed}"

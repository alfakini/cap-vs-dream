"""Offline checks (no GPU, no network): the task file loads, the scorer covers each outcome, the layout leaves room
however a seeded reset shifts and turns the fuses, and the primitives can do the task on it."""

from __future__ import annotations

import itertools
import math
import pathlib

import numpy as np
import pytest
from yam_arena.station import BASES
from yam_arena.task_file import ObjectState, load

from phd_cap.cap import motion
from phd_cap.cap.perception import Located

TASK_DIR = pathlib.Path(__file__).resolve().parents[3] / "tasks" / "T3"
TASK = load(TASK_DIR / "task.py")
T = TASK.module

HALF = np.array(T.ORANGE_SIZE) / 2  # the orange fuse's bounding box, half edges
FLAT_Z = T.TOP + HALF[2]  # its centre when it lies on the table
FLOOR_Z = T.TOP + T.BIN_FLOOR + HALF[2]  # and when it lies on the bin floor


def _state(pos, vel=(0.0, 0.0, 0.0), half=(0.01, 0.01, 0.01), quat=(0.0, 0.0, 0.0, 1.0), spin=(0.0, 0.0, 0.0)):
    pos, half = np.asarray(pos, float), np.asarray(half, float)
    return ObjectState(
        pos=pos,
        quat_xyzw=np.asarray(quat, float),
        lin_vel=np.asarray(vel, float),
        ang_vel=np.asarray(spin, float),
        low=pos - half,
        high=pos + half,
    )


def _start(**moved):
    """Every object where it starts (centres), with ``moved`` objects at new centres."""
    out = {o.name: _state(o.pos) for o in T.OBJECTS}
    out["picking_bin"] = _state((*T.BIN_XY, T.TOP + 0.05))
    out["orange_fuse"] = _state((*T.ORANGE_XY, FLAT_Z), half=HALF)
    out.update({k: v if isinstance(v, ObjectState) else _state(v) for k, v in moved.items()})
    return out


def _orange_at(x, y, z=FLOOR_Z, vel=(0.0, 0.0, 0.0), quat=(0.0, 0.0, 0.0, 1.0)):
    return _state((x, y, z), vel=vel, half=HALF, quat=quat)


ON_END = (math.sin(math.pi / 4), 0.0, 0.0, math.cos(math.pi / 4))  # tipped a quarter about x: its 10.3 cm side up


def test_loads():
    assert TASK.names == ("picking_bin", "orange_fuse", "green_fuse", "yellow_fuse", "white_fuse")
    assert TASK.success is not None and TASK.score is not None and TASK.scene == "station"
    assert TASK.docs.startswith("On the station table")


def test_the_start_scores_zero():
    assert T.success(_start()) is False and T.score(_start()) == 0.0


def test_orange_fuse_still_on_the_bin_floor_succeeds():
    objects = _start(orange_fuse=_orange_at(*T.BIN_XY))
    assert T.success(objects) is True and T.score(objects) == 1.0


def test_orange_fuse_at_rest_propped_on_a_wall_succeeds():
    """Let go on the bin's floor and still is enough, whichever way up, as in T5 and T6."""
    tilt = math.radians(35)  # propped on a wall, its lowest edge on the floor
    rise = (T.ORANGE_SIZE[1] * math.sin(tilt) + T.ORANGE_SIZE[2] * math.cos(tilt)) / 2
    propped = _orange_at(
        *T.BIN_XY, z=T.TOP + T.BIN_FLOOR + rise, quat=(math.sin(tilt / 2), 0.0, 0.0, math.cos(tilt / 2))
    )
    assert T.success(_start(orange_fuse=propped)) is True and T.score(_start(orange_fuse=propped)) == 1.0


def test_orange_fuse_standing_on_its_end_in_the_bin_succeeds():
    standing = _orange_at(*T.BIN_XY, z=T.TOP + T.BIN_FLOOR + T.ORANGE_SIZE[1] / 2, quat=ON_END)  # 10 cm tall
    assert T.score(_start(orange_fuse=standing)) == 1.0


def test_orange_fuse_held_still_in_the_bin_above_its_floor_is_not_let_go():
    """In the fingers at the bin's corner below the rim, 2 cm up and motionless (round 1's Dream-1): half."""
    corner = (T.BIN_XY[0] + 0.07, T.BIN_XY[1] - 0.08)
    held = _orange_at(*corner, z=FLOOR_Z + 0.02)
    assert T.success(_start(orange_fuse=held)) is False and T.score(_start(orange_fuse=held)) == 0.5


def test_orange_fuse_moving_inside_the_bin_is_half():
    moving = _orange_at(*T.BIN_XY, vel=(0.05, 0.0, 0.0))
    assert T.score(_start(orange_fuse=moving)) == 0.5 and not T.success(_start(orange_fuse=moving))
    falling = _orange_at(*T.BIN_XY, z=T.TOP + 0.06, vel=(0.0, 0.0, -0.3))
    assert T.score(_start(orange_fuse=falling)) == 0.5


def test_orange_fuse_rocking_on_the_bin_floor_is_half():
    """Round, it rocks for seconds after it is let go."""
    rocking = _state((*T.BIN_XY, FLOOR_Z), half=HALF, spin=(0.0, 1.0, 0.0))
    assert T.score(_start(orange_fuse=rocking)) == 0.5 and not T.success(_start(orange_fuse=rocking))


def test_orange_fuse_on_a_wall_or_outside_the_bin_is_not_in():
    on_wall = T.BIN_XY[1] + T.BIN_HALF[1] - 0.003
    beside = T.BIN_XY[1] + T.BIN_HALF[1] + 0.03
    for y in (on_wall, beside):
        assert T.score(_start(orange_fuse=_orange_at(T.BIN_XY[0], y))) == 0.0


def test_orange_fuse_carried_above_the_bin_is_not_in():
    assert T.score(_start(orange_fuse=_orange_at(*T.BIN_XY, z=T.TOP + T.BIN_BACK + 0.02))) == 0.0


@pytest.mark.parametrize("name", [d.name for d in T.DISTRACTORS])
def test_the_wrong_fuse_in_the_bin_with_the_orange_one_scores_zero(name):
    wrong = (T.BIN_XY[0] + 0.07, T.BIN_XY[1], T.TOP + 0.02)
    assert T.score(_start(orange_fuse=_orange_at(*T.BIN_XY), **{name: wrong})) == 0.0


def test_an_object_off_the_table_or_not_finite_scores_zero():
    """With the orange fuse at rest in the bin, so that each zero is the violation's: a position that is no number
    is neither over the bin nor fallen, and without the check the trial would score 1."""
    done = _orange_at(*T.BIN_XY)
    green = _start()["green_fuse"].pos
    assert T.score(_start(orange_fuse=done)) == 1.0
    assert T.score(_start(orange_fuse=done, white_fuse=(0.4, 0.7, 0.3))) == 0.0
    assert T.score(_start(orange_fuse=done, green_fuse=(np.nan, *green[1:]))) == 0.0
    assert T.score(_start(orange_fuse=done, green_fuse=_state(green, vel=(np.nan, 0.0, 0.0)))) == 0.0
    assert T.score(_start(orange_fuse=_orange_at(np.nan, 0.0))) == 0.0


def test_an_orange_fuse_lying_at_an_angle_still_counts():
    """Its box is larger then, and the score reads its centre: 5 mm inside the margin by the back wall, where its
    box crosses the wall."""
    x = T.BIN_XY[0] + T.BIN_HALF[0] - T.INSIDE_MARGIN - 0.005
    tilted = _state((x, T.BIN_XY[1], FLOOR_Z), half=(0.07, 0.07, 0.0197))
    assert tilted.high[0] > T.BIN_XY[0] + T.BIN_HALF[0]
    assert T.success(_start(orange_fuse=tilted)) is True


# -- the layout ------------------------------------------------------------------------------------------------------

LOOSE = [T.ORANGE, *T.DISTRACTORS]


def test_every_fuse_turns_any_way_round(layout):
    assert all(layout.spread(T, fuse) == math.pi for fuse in LOOSE)


def test_no_two_fuses_can_touch_whatever_the_layout(layout):
    for a, b in itertools.combinations(LOOSE, 2):
        gap = layout.gap(layout.placed(T, a), layout.placed(T, b))
        assert gap > layout.GAP, f"{a.name} and {b.name} can touch: gap {gap:.4f}"


def _orange_located():
    return Located(pos=np.array([*T.ORANGE_XY, T.TOP + T.ORANGE_SIZE[2] / 2]), size=np.array(T.ORANGE_SIZE))


def test_the_orange_fuse_is_gripped_across_x_and_the_demo_grips_it_the_same_way(layout):
    """As it is laid, the primitives grip the fuse (10.3 cm long along y) across its 3.9 cm side."""
    demo = load(TASK_DIR / "demo.py").module
    grip = layout.grip(T.ORANGE, 0.0, T.TOP)
    assert motion.wrist_yaw(grip, BASES["right"], T.ORANGE_XY) == pytest.approx(math.pi / 2) == demo.YAW
    assert pytest.approx(motion.grasp_z(_orange_located()), abs=1e-3) == demo.T.TOP + demo.GRIP_Z


def test_the_open_fingers_around_the_orange_fuse_stay_clear_of_every_other_fuse(layout):
    for d in T.DISTRACTORS:
        gap = layout.finger_gap(layout.placed(T, T.ORANGE), layout.placed(T, d), T.TOP)
        assert gap > layout.GAP, f"{d.name} can be under a finger: gap {gap:.4f}"


def test_no_fuse_can_reach_the_bin_or_come_near_an_arms_base(layout):
    bin_ = layout.fixed_box("bin", T.BIN_XY, T.BIN_HALF)
    for fuse in LOOSE:
        assert layout.gap(layout.placed(T, fuse), bin_) > layout.GAP, fuse.name
        assert layout.base_clearance(fuse.pos[:2]) > layout.BASE_CLEARANCE, fuse.name


def test_the_right_arm_picks_the_orange_fuse_and_lets_it_go_in_the_bin_wherever_and_however_it_lies(layout):
    bin_ = layout.box_located(T.BIN_XY, T.BIN_HALF, T.BIN_BACK, T.TOP)
    for xy, turn in layout.layouts(T.ORANGE_XY, layout.spread(T, T.ORANGE)):
        move = layout.pick_and_drop(T.ORANGE, xy, bin_, T.TOP, turn)
        assert move.arm == "right" and move.drop is not None, (xy, turn)


# -- the primitives can do it ----------------------------------------------------------------------------------------


def test_the_primitives_pick_the_orange_fuse_and_put_it_in_the_bin_on_every_dry_layout(layout):
    for seed in range(5):
        skills = layout.dry_skills(TASK, seed)
        picked = skills.pick("orange fuse")
        placed = skills.place("cardboard picking bin")
        assert picked.ok and placed.ok, f"layout {seed}: pick {picked.reason}, place {placed.reason}"
        assert skills.is_inside("orange fuse", "cardboard picking bin"), f"layout {seed}"
        assert all(not skills.is_inside(d.name, "cardboard picking bin") for d in T.DISTRACTORS), f"layout {seed}"

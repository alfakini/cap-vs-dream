"""Offline checks (no GPU, no network): the task file loads, the scorer covers each outcome, the layout leaves room
however a seeded reset shifts and turns the parts, and the primitives can do the task on it."""

from __future__ import annotations

import itertools
import math
import pathlib

import numpy as np
import pytest
from yam_arena.task_file import ObjectState, load

TASK_DIR = pathlib.Path(__file__).resolve().parents[3] / "tasks" / "T2"
TASK = load(TASK_DIR / "task.py")
T = TASK.module

MM_HALF = np.array(T.MULTIMETER_SIZE) / 2  # the multimeter's bounding box, half edges
FLAT_Z = T.TOP + 0.013  # its centre when it lies flat on the table
FLOOR_Z = T.TOP + T.BIN_FLOOR + 0.013  # and when it lies flat on the bin floor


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
    out["multimeter"] = _state((*T.MULTIMETER_XY, FLAT_Z), half=MM_HALF)
    out.update({k: v if isinstance(v, ObjectState) else _state(v) for k, v in moved.items()})
    return out


def _multimeter_at(x, y, z=FLOOR_Z, vel=(0.0, 0.0, 0.0), quat=(0.0, 0.0, 0.0, 1.0)):
    return _state((x, y, z), vel=vel, half=MM_HALF, quat=quat)


ON_END = (0.0, math.sin(math.pi / 4), 0.0, math.cos(math.pi / 4))  # tipped a quarter about y: its long side up


def test_loads():
    assert TASK.names == ("picking_bin", "multimeter", "battery", "midi_fuse", "spark_plug")
    assert TASK.success is not None and TASK.score is not None and TASK.scene == "station"
    assert TASK.docs.startswith("On the station table")


def test_the_start_scores_zero():
    assert T.success(_start()) is False and T.score(_start()) == 0.0


def test_multimeter_still_on_the_bin_floor_succeeds():
    objects = _start(multimeter=_multimeter_at(*T.BIN_XY))
    assert T.success(objects) is True and T.score(objects) == 1.0


def test_multimeter_at_rest_on_end_or_propped_on_a_wall_succeeds():
    """Let go on the bin's floor and still is enough, whichever way up, as in T5 and T6."""
    on_end = _multimeter_at(*T.BIN_XY, z=T.TOP + T.BIN_FLOOR + T.MULTIMETER_SIZE[0] / 2, quat=ON_END)
    assert T.success(_start(multimeter=on_end)) is True and T.score(_start(multimeter=on_end)) == 1.0
    tilt = math.radians(40)  # propped on a wall, its lowest edge on the floor
    rise = (T.MULTIMETER_SIZE[0] * math.sin(tilt) + T.MULTIMETER_SIZE[2] * math.cos(tilt)) / 2
    propped = _multimeter_at(
        *T.BIN_XY, z=T.TOP + T.BIN_FLOOR + rise, quat=(0.0, math.sin(tilt / 2), 0.0, math.cos(tilt / 2))
    )
    assert T.score(_start(multimeter=propped)) == 1.0


def test_multimeter_held_still_in_the_bin_above_its_floor_is_not_let_go():
    """In the fingers below the rim, 3 cm up and motionless, or standing on its end 2 cm up: half, as if carried."""
    held = _multimeter_at(*T.BIN_XY, z=FLOOR_Z + 0.03)
    assert T.success(_start(multimeter=held)) is False and T.score(_start(multimeter=held)) == 0.5
    on_end = _multimeter_at(*T.BIN_XY, z=T.TOP + T.BIN_FLOOR + T.MULTIMETER_SIZE[0] / 2 + 0.02, quat=ON_END)
    assert T.score(_start(multimeter=on_end)) == 0.5


def test_multimeter_moving_inside_the_bin_is_half():
    moving = _multimeter_at(*T.BIN_XY, vel=(0.05, 0.0, 0.0))
    assert T.score(_start(multimeter=moving)) == 0.5 and not T.success(_start(multimeter=moving))
    falling = _multimeter_at(*T.BIN_XY, z=T.TOP + 0.06, vel=(0.0, 0.0, -0.3))
    assert T.score(_start(multimeter=falling)) == 0.5 and not T.success(_start(multimeter=falling))


def test_multimeter_rocking_on_the_bin_floor_is_half():
    rocking = _state((*T.BIN_XY, FLOOR_Z), half=MM_HALF, spin=(0.0, 1.0, 0.0))
    assert T.score(_start(multimeter=rocking)) == 0.5 and not T.success(_start(multimeter=rocking))


def test_multimeter_on_a_wall_or_outside_the_bin_is_not_in():
    on_wall = T.BIN_XY[1] + T.BIN_HALF[1] - 0.003  # centred on the side wall
    beside = T.BIN_XY[1] + T.BIN_HALF[1] + 0.03
    for y in (on_wall, beside):
        assert T.score(_start(multimeter=_multimeter_at(T.BIN_XY[0], y))) == 0.0


def test_a_multimeter_lying_at_an_angle_still_counts():
    """Its box is larger then (here 12 x 12 cm), and the score reads its centre: 5 mm inside the margin by the back
    wall, where its box crosses the wall."""
    x = T.BIN_XY[0] + T.BIN_HALF[0] - T.INSIDE_MARGIN - 0.005
    tilted = _state((x, T.BIN_XY[1], FLOOR_Z), half=(0.06, 0.06, 0.013))
    assert tilted.high[0] > T.BIN_XY[0] + T.BIN_HALF[0]
    assert T.success(_start(multimeter=tilted)) is True


def test_multimeter_carried_above_the_bin_is_not_in():
    assert T.score(_start(multimeter=_multimeter_at(*T.BIN_XY, z=T.TOP + T.BIN_BACK + 0.02))) == 0.0


@pytest.mark.parametrize("name", [d.name for d in T.DISTRACTORS])
def test_a_distractor_in_the_bin_scores_zero(name):
    objects = _start(multimeter=_multimeter_at(*T.BIN_XY), **{name: (T.BIN_XY[0] + 0.07, T.BIN_XY[1], T.TOP + 0.02)})
    assert not T.success(objects) and T.score(objects) == 0.0


def test_an_object_off_the_table_or_not_finite_scores_zero():
    """With the multimeter at rest in the bin, so that each zero is the violation's: a position that is no number is
    neither over the bin nor fallen, and without the check the trial would score 1."""
    done = _multimeter_at(*T.BIN_XY)
    battery = _start()["battery"].pos
    assert T.score(_start(multimeter=done)) == 1.0
    assert T.score(_start(multimeter=done, spark_plug=(0.4, 0.7, 0.3))) == 0.0
    assert T.score(_start(multimeter=done, battery=(np.nan, *battery[1:]))) == 0.0
    assert T.score(_start(multimeter=done, battery=_state(battery, vel=(np.nan, 0.0, 0.0)))) == 0.0
    assert T.score(_start(multimeter=_multimeter_at(np.nan, 0.0))) == 0.0


# -- the layout ------------------------------------------------------------------------------------------------------

LOOSE = [T.MULTIMETER, *T.DISTRACTORS]
CENTRE = {"multimeter": (0.0051, 0.0)}  # each part's centre from its file's origin (the multimeter's box is offset)


def _placed(layout, part):
    return layout.placed(T, part, CENTRE.get(part.name, (0.0, 0.0)))


def test_every_part_turns_any_way_round(layout):
    assert all(layout.spread(T, part) == math.pi for part in LOOSE)


def test_no_two_loose_parts_can_touch_whatever_the_layout(layout):
    for a, b in itertools.combinations(LOOSE, 2):
        gap = layout.gap(_placed(layout, a), _placed(layout, b))
        assert gap > layout.GAP, f"{a.name} and {b.name} can touch: gap {gap:.4f}"


def test_the_open_fingers_around_the_multimeter_stay_clear_of_every_distractor(layout):
    for d in T.DISTRACTORS:
        gap = layout.finger_gap(_placed(layout, T.MULTIMETER), _placed(layout, d), T.TOP)
        assert gap > layout.GAP, f"{d.name} can be under a finger: gap {gap:.4f}"


def test_no_part_can_reach_the_bin_or_come_near_an_arms_base(layout):
    bin_ = layout.fixed_box("bin", T.BIN_XY, T.BIN_HALF)
    for part in LOOSE:
        assert layout.gap(_placed(layout, part), bin_) > layout.GAP, part.name
        assert layout.base_clearance(_placed(layout, part).centre) > layout.BASE_CLEARANCE, part.name


def test_an_arm_picks_the_multimeter_and_lets_it_go_in_the_bin_wherever_and_however_it_lies(layout):
    bin_ = layout.box_located(T.BIN_XY, T.BIN_HALF, T.BIN_BACK, T.TOP)
    for xy, turn in layout.layouts(T.MULTIMETER_XY, layout.spread(T, T.MULTIMETER), CENTRE["multimeter"]):
        move = layout.pick_and_drop(T.MULTIMETER, xy, bin_, T.TOP, turn)
        assert move.arm is not None and move.drop is not None, (xy, turn)


def test_the_demo_grips_the_multimeter_as_the_primitives_do(layout):
    from phd_cap.cap import motion

    demo = load(TASK_DIR / "demo.py").module
    assert {w.yaw for w in demo.demo()["right"]} == {0.0}  # the demo grips with the fingers along y
    assert layout.grip(T.MULTIMETER, 0.0, T.TOP) == 0.0  # and so do the primitives, across its 51 mm width
    multimeter = layout.located(T.MULTIMETER, T.MULTIMETER_XY, T.TOP)
    assert motion.grasp_z(multimeter) == pytest.approx(T.TOP + demo.GRIP_Z, abs=1e-3)


# -- the primitives can do it ----------------------------------------------------------------------------------------


def test_the_primitives_pick_the_multimeter_and_put_it_in_the_bin_on_every_dry_layout(layout):
    for seed in range(5):
        skills = layout.dry_skills(TASK, seed)
        picked = skills.pick("multimeter")
        placed = skills.place("cardboard picking bin")
        assert picked.ok and placed.ok, f"layout {seed}: pick {picked.reason}, place {placed.reason}"
        assert skills.is_inside("multimeter", "cardboard picking bin"), f"layout {seed}"

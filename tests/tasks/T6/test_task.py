"""Offline checks (no GPU, no network): the task file loads, the scorer covers each outcome, the layout leaves room
however a seeded reset shifts and turns the parts and the arms put each target in the bin, and the primitives can do
the task on it."""

from __future__ import annotations

import itertools
import math
import pathlib

import numpy as np
import pytest
from yam_arena.task_file import ObjectState, load

from phd_cap.oracle.perception import kinds_of, names_of

TASK_DIR = pathlib.Path(__file__).resolve().parents[3] / "tasks" / "T6"
TASK = load(TASK_DIR / "task.py")
T = TASK.module

SIZE = {o.name: np.array(o.size) for o in T.OBJECTS}
BIN_HALF = np.array(T.BIN_HALF)
# Where each part's centre is, from its file's origin, as the task file lays it (the relay turned a quarter): the
# boxes of these two are offset
CENTRE = {"multimeter": (0.0051, 0.0), "relay": (0.0, 0.00325)}


def _centre(obj):
    dx, dy = CENTRE.get(obj.name, (0.0, 0.0))
    return np.array([obj.pos[0] + dx, obj.pos[1] + dy])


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


def _lying(name, x, y, floor=0.0, vel=(0.0, 0.0, 0.0), spin=(0.0, 0.0, 0.0)):
    """The part ``name`` lying as the task file lays it, with its base ``floor`` above the table."""
    spec = next(o for o in T.OBJECTS if o.name == name)
    quat = (0.0, 0.0, math.sin(spec.yaw / 2), math.cos(spec.yaw / 2))
    return _state((x, y, T.TOP + floor + SIZE[name][2] / 2), vel=vel, half=SIZE[name] / 2, quat=quat, spin=spin)


def _start(**moved):
    out = {o.name: _lying(o.name, *_centre(o)) for o in T.OBJECTS if o.free}
    out["picking_bin"] = _state((*T.BIN_XY, T.TOP + 0.05))
    out.update(moved)
    return out


IN_BIN = {"multimeter": (0.30, 0.02, T.BIN_FLOOR), "spark_plug": (0.37, 0.07, T.BIN_FLOOR)}
IN_BIN["orange_fuse"] = (0.30, 0.02, T.BIN_FLOOR + SIZE["multimeter"][2])  # resting across the multimeter


def _done(**moved):
    """Every target still in the bin, with ``moved`` parts at new states."""
    return _start(**({n: _lying(n, x, y, floor=f) for n, (x, y, f) in IN_BIN.items()} | moved))


def test_loads():
    assert TASK.names == ("picking_bin", "multimeter", "spark_plug", "orange_fuse", "relay", "battery")
    assert TASK.success is not None and TASK.score is not None and TASK.scene == "station"
    assert TASK.docs.startswith("On the station table")


def test_only_the_spark_plug_and_the_orange_fuse_collide_as_their_boxes():
    """The spark plug's hull squeezes out of the pads, and the round orange fuse's rolls. Their nominal sizes are the
    boxes, so the grasp heights are the boxes'."""
    boxed = [T.SPARK_PLUG, T.ORANGE]
    assert all(o.box for o in boxed) and all(not o.box for o in T.OBJECTS if o not in boxed)
    assert T.SPARK_PLUG.size == (0.0785, 0.0138, 0.0158) and T.ORANGE.size == (0.0394, 0.1029, 0.0394)


def test_the_instructions_names_are_known():
    from phd_cap.oracle.perception import OraclePerception

    perception = OraclePerception(names_of(TASK), lambda: _start(), kinds=kinds_of(TASK))
    for name in ("multimeter", "spark plug", "orange fuse", "bin"):
        perception.locate(name)
    assert perception.objects("fuse") == ["orange fuse"]  # the relay is not called a fuse


def test_the_start_scores_zero():
    assert T.success(_start()) is False and T.score(_start()) == 0.0


def test_every_target_still_in_the_bin_succeeds_with_the_fuse_resting_on_the_multimeter():
    assert T.success(_done()) is True and T.score(_done()) == 1.0


def test_each_target_out_of_the_bin_takes_a_sixth_off():
    """Partial credit: half the share of the three targets in the bin."""
    out = {o.name: _lying(o.name, *_centre(o)) for o in T.TARGETS}
    assert T.score(_done(orange_fuse=out["orange_fuse"])) == pytest.approx(0.5 * 2 / 3)
    assert T.score(_done(orange_fuse=out["orange_fuse"], multimeter=out["multimeter"])) == pytest.approx(0.5 / 3)


def test_a_target_standing_on_its_end_on_the_floor_counts_and_one_held_above_it_does_not():
    """The spark plug standing on its end (tipped a quarter about y, 7.9 cm tall), or held still in the fingers 2 cm
    above the floor, or 2 cm above the multimeter it would rest on."""
    on_end = (0.0, math.sin(math.pi / 4), 0.0, math.cos(math.pi / 4))
    x, y, f = IN_BIN["spark_plug"]
    standing = _state((x, y, T.TOP + f + SIZE["spark_plug"][0] / 2), half=SIZE["spark_plug"] / 2, quat=on_end)
    assert T.success(_done(spark_plug=standing)) is True
    held = _lying("spark_plug", x, y, floor=f + 0.02)
    assert T.success(_done(spark_plug=held)) is False and T.score(_done(spark_plug=held)) == 0.5
    x, y, f = IN_BIN["orange_fuse"]
    above = _lying("orange_fuse", x, y, floor=f + 0.02)
    assert T.score(_done(orange_fuse=above)) == 0.5


def test_all_three_in_with_one_still_moving_is_half():
    x, y, f = IN_BIN["spark_plug"]
    assert T.score(_done(spark_plug=_lying("spark_plug", x, y, floor=f, vel=(0.0, 0.05, 0.0)))) == 0.5


def test_all_three_in_with_one_still_rocking_is_half():
    x, y, f = IN_BIN["orange_fuse"]
    assert T.score(_done(orange_fuse=_lying("orange_fuse", x, y, floor=f, spin=(0.0, 1.0, 0.0)))) == 0.5


def test_a_target_on_a_wall_or_carried_above_the_bin_is_not_in():
    on_wall = _lying("spark_plug", T.BIN_XY[0], T.BIN_XY[1] + T.BIN_HALF[1] - 0.003, floor=T.BIN_FLOOR)
    above = _lying("multimeter", *T.BIN_XY, floor=T.BIN_BACK + 0.02)
    assert T.score(_done(spark_plug=on_wall)) == pytest.approx(0.5 * 2 / 3)
    assert T.score(_done(multimeter=above)) == pytest.approx(0.5 * 2 / 3)


@pytest.mark.parametrize("name", [d.name for d in T.DISTRACTORS])
def test_a_distractor_in_the_bin_scores_zero(name):
    wrong = _lying(name, T.BIN_XY[0] + 0.07, T.BIN_XY[1], floor=T.BIN_FLOOR)
    assert T.score(_start(**{name: wrong})) == 0.0 and T.score(_done(**{name: wrong})) == 0.0


def test_an_object_off_the_table_or_not_finite_scores_zero():
    assert T.score(_done(battery=_state((0.4, 0.7, 0.3)))) == 0.0
    assert T.score(_done(relay=_state((np.nan, 0.0, T.TOP)))) == 0.0
    x, y, f = IN_BIN["spark_plug"]
    racing = _lying("spark_plug", x, y, floor=f, vel=(np.nan, 0.0, 0.0))
    assert T.score(_done(spark_plug=racing)) == 0.0  # a speed that is no number: not a target that still moves


# -- the layout ------------------------------------------------------------------------------------------------------

LOOSE = [*T.TARGETS, *T.DISTRACTORS]


def _placed(layout, part):
    return layout.placed(T, part, CENTRE.get(part.name, (0.0, 0.0)))


def test_every_part_turns_any_way_round(layout):
    assert all(layout.spread(T, part) == math.pi for part in LOOSE)


def test_no_two_parts_can_touch_whatever_the_layout(layout):
    for a, b in itertools.combinations(LOOSE, 2):
        gap = layout.gap(_placed(layout, a), _placed(layout, b))
        assert gap > layout.GAP, f"{a.name} and {b.name} can touch: gap {gap:.4f}"


def test_the_open_fingers_around_each_target_stay_clear_of_the_others(layout):
    for target in T.TARGETS:
        for other in LOOSE:
            if other is not target:
                gap = layout.finger_gap(_placed(layout, target), _placed(layout, other), T.TOP)
                assert gap > layout.GAP, f"{other.name} can be under a finger of {target.name}: gap {gap:.4f}"


def test_no_part_can_reach_the_bin_or_come_near_an_arms_base(layout):
    bin_ = layout.fixed_box("bin", T.BIN_XY, T.BIN_HALF)
    for part in LOOSE:
        assert layout.gap(_placed(layout, part), bin_) > layout.GAP, part.name
        assert layout.base_clearance(_centre(part)) > layout.BASE_CLEARANCE, part.name


def test_the_right_arm_puts_the_multimeter_and_the_orange_fuse_in_and_the_left_arm_the_spark_plug(layout):
    """Wherever and however each lies, each target is picked by its arm and let go in the bin."""
    bin_ = layout.box_located(T.BIN_XY, BIN_HALF, T.BIN_BACK, T.TOP)
    expected = {"multimeter": "right", "orange_fuse": "right", "spark_plug": "left"}
    for target in T.TARGETS:
        for start, turn in layout.layouts(target.pos[:2], layout.spread(T, target), CENTRE.get(target.name, (0, 0))):
            move = layout.pick_and_drop(target, start, bin_, T.TOP, turn)
            assert move.arm == expected[target.name] and move.drop is not None, (target.name, start, turn)


def test_the_demo_grips_each_target_as_the_primitives_do(layout):
    from yam_arena.station import BASES

    from phd_cap.cap import motion

    demo = load(TASK_DIR / "demo.py").module
    arms = {"multimeter": "right", "orange_fuse": "right", "spark_plug": "left"}
    for target in T.TARGETS:
        wrist = motion.wrist_yaw(layout.grip(target, 0.0, T.TOP), BASES[arms[target.name]], _centre(target))
        assert wrist == pytest.approx(demo.YAW[target.name]), target.name
        located = layout.located(target, _centre(target), T.TOP)
        assert pytest.approx(motion.grasp_z(located), abs=1e-3) == T.TOP + demo.GRIP_Z[target.name], target.name


# -- the primitives can do it ----------------------------------------------------------------------------------------


def test_the_primitives_put_the_three_targets_in_the_bin_on_every_dry_layout(layout):
    for seed in range(5):
        skills = layout.dry_skills(TASK, seed)
        for name in ("multimeter", "spark plug", "orange fuse"):
            picked = skills.pick(name)
            placed = skills.place("bin")
            assert picked.ok and placed.ok, f"layout {seed}, {name}: pick {picked.reason}, place {placed.reason}"
            assert skills.is_inside(name, "bin"), f"layout {seed}, {name}"
        assert all(not skills.is_inside(d.name, "bin") for d in T.DISTRACTORS), f"layout {seed}"

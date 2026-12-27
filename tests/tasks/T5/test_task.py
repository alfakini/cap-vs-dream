"""Offline checks (no GPU, no network): the task file loads, the scorer covers each outcome, the layout leaves room
however a seeded reset shifts and turns the parts and the right arm puts each in its box, and the primitives can do the
task on it."""

from __future__ import annotations

import itertools
import math
import pathlib

import numpy as np
import pytest
from yam_arena.task_file import ObjectState, load

from phd_cap.oracle.perception import kinds_of, names_of

TASK_DIR = pathlib.Path(__file__).resolve().parents[3] / "tasks" / "T5"
TASK = load(TASK_DIR / "task.py")
T = TASK.module

FUSES = [f.name for f in T.FUSES]
BATTERIES = [b.name for b in T.BATTERIES]
SIZE = {o.name: np.array(o.size) for o in T.OBJECTS}
BIN_HALF, BOX_HALF = np.array(T.BIN_HALF), np.array(T.BOX_HALF)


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
    """The part ``name`` lying (a battery standing) with its base ``floor`` above the table, as the task file lays it
    (a fuse turned a quarter)."""
    spec = next(o for o in T.OBJECTS if o.name == name)
    quat = (0.0, 0.0, math.sin(spec.yaw / 2), math.cos(spec.yaw / 2))
    return _state((x, y, T.TOP + floor + SIZE[name][2] / 2), vel=vel, half=SIZE[name] / 2, quat=quat, spin=spin)


def _start(**moved):
    """Every object where it starts, with ``moved`` objects at new states."""
    out = {o.name: _lying(o.name, *o.pos[:2]) for o in T.OBJECTS if o.free}
    out["picking_bin"] = _state((*T.BIN_XY, T.TOP + 0.05))
    out["small_box"] = _state((*T.BOX_XY, T.TOP + 0.05))
    out.update(moved)
    return out


IN_BIN = {"orange_fuse": (0.34, 0.04), "white_fuse": (0.34, -0.05)}
IN_BOX = {"battery_1": (0.40, -0.37), "battery_2": (0.40, -0.29)}


def _done(**moved):
    """Every part still in its box, with ``moved`` parts at new states."""
    parts = {n: _lying(n, *xy, floor=T.BIN_FLOOR) for n, xy in IN_BIN.items()}
    parts |= {n: _lying(n, *xy, floor=T.BOX_FLOOR) for n, xy in IN_BOX.items()}
    return _start(**(parts | moved))


def test_loads():
    assert TASK.names == ("picking_bin", "small_box", "orange_fuse", "white_fuse", "battery_1", "battery_2")
    assert TASK.success is not None and TASK.score is not None and TASK.scene == "station"
    assert TASK.docs.startswith("On the station table")


def test_the_instructions_kinds_list_the_two_fuses_and_the_two_batteries():
    from phd_cap.oracle.perception import OraclePerception

    perception = OraclePerception(names_of(TASK), lambda: _start(), kinds=kinds_of(TASK))
    assert perception.objects("fuses") == ["orange fuse", "white fuse"]
    assert perception.objects("batteries") == ["battery 1", "battery 2"]
    assert perception.objects("bin") == ["picking bin"] and perception.objects("box") == ["small box"]
    for name in ("bin", "small box", *perception.objects("fuse"), *perception.objects("battery")):
        perception.locate(name)


def test_the_start_scores_zero():
    assert T.success(_start()) is False and T.score(_start()) == 0.0


def test_every_part_still_in_its_box_succeeds():
    assert T.success(_done()) is True and T.score(_done()) == 1.0


def test_a_battery_resting_on_the_other_counts_as_in():
    """The second can land on the first."""
    on_top = _lying("battery_2", *IN_BOX["battery_1"], floor=T.BOX_FLOOR + SIZE["battery_1"][2])
    assert T.success(_done(battery_2=on_top)) is True


def test_a_fuse_standing_on_its_end_on_the_bins_floor_counts_as_in():
    """The orange fuse on its end: tipped a quarter about y from how it lies (its long side along x), 10.3 cm tall."""
    tip, turn = (0.0, math.sin(math.pi / 4), 0.0, math.cos(math.pi / 4)), math.sqrt(0.5)
    quat = (tip[1] * turn, tip[1] * turn, tip[3] * turn, tip[3] * turn)  # the tip times the spawn's quarter turn
    standing = _state(
        (*IN_BIN["orange_fuse"], T.TOP + T.BIN_FLOOR + 0.1029 / 2), half=SIZE["orange_fuse"] / 2, quat=quat
    )
    assert T.success(_done(orange_fuse=standing)) is True


def test_a_part_held_still_in_its_box_above_the_floor_is_not_let_go():
    """In the fingers below the rim and motionless, 2 cm above the floor or above the other battery: half."""
    held = _lying("battery_2", *IN_BOX["battery_2"], floor=T.BOX_FLOOR + 0.02)
    assert T.success(_done(battery_2=held)) is False and T.score(_done(battery_2=held)) == 0.5
    above_other = _lying("battery_2", *IN_BOX["battery_1"], floor=T.BOX_FLOOR + SIZE["battery_1"][2] + 0.02)
    assert T.score(_done(battery_2=above_other)) == 0.5


def test_a_battery_held_at_the_others_height_beside_it_is_not_let_go():
    """As high as if it stood on the other battery, but 8 cm to its side: nothing is under it."""
    beside = _lying("battery_2", *IN_BOX["battery_2"], floor=T.BOX_FLOOR + SIZE["battery_1"][2])
    assert T.success(_done(battery_2=beside)) is False and T.score(_done(battery_2=beside)) == 0.5


def test_each_part_out_of_its_box_takes_an_eighth_off():
    """Partial credit: half the share of the four parts in their box."""
    for count, missing in enumerate([[], ["white_fuse"], ["white_fuse", "battery_2"]]):
        moved = {o.name: _lying(o.name, *o.pos[:2]) for o in T.OBJECTS if o.name in missing}
        expected = 1.0 if not missing else 0.5 * (4 - count) / 4
        assert T.score(_done(**moved)) == expected, missing


def test_all_four_in_with_one_still_moving_is_half():
    moving = _lying("orange_fuse", *IN_BIN["orange_fuse"], floor=T.BIN_FLOOR, vel=(0.05, 0.0, 0.0))
    assert T.score(_done(orange_fuse=moving)) == 0.5


def test_all_four_in_with_one_still_rocking_is_half():
    rocking = _lying("orange_fuse", *IN_BIN["orange_fuse"], floor=T.BIN_FLOOR, spin=(0.0, 1.0, 0.0))
    assert T.score(_done(orange_fuse=rocking)) == 0.5


def test_a_part_on_a_wall_or_carried_above_its_box_is_not_in():
    on_wall = _lying("white_fuse", T.BIN_XY[0], T.BIN_XY[1] - T.BIN_HALF[1] + 0.003, floor=T.BIN_FLOOR)
    above = _lying("battery_1", *T.BOX_XY, floor=T.BOX_BACK + 0.02)
    assert T.score(_done(white_fuse=on_wall)) == 0.5 * 3 / 4
    assert T.score(_done(battery_1=above)) == 0.5 * 3 / 4


@pytest.mark.parametrize(
    ("name", "xy"),
    [("orange_fuse", T.BOX_XY), ("white_fuse", T.BOX_XY), ("battery_1", T.BIN_XY), ("battery_2", T.BIN_XY)],
    ids=["orange-fuse-in-the-box", "white-fuse-in-the-box", "battery-1-in-the-bin", "battery-2-in-the-bin"],
)
def test_a_part_in_the_wrong_box_scores_zero(name, xy):
    wrong = _lying(name, *xy, floor=0.002)
    assert T.score(_start(**{name: wrong})) == 0.0
    assert T.score(_done(**{name: wrong})) == 0.0


def test_an_object_off_the_table_or_not_finite_scores_zero():
    assert T.score(_done(battery_2=_state((0.4, 0.7, 0.3)))) == 0.0
    assert T.score(_done(white_fuse=_state((np.nan, 0.0, T.TOP)))) == 0.0
    racing = _lying("white_fuse", *IN_BIN["white_fuse"], floor=T.BIN_FLOOR, vel=(np.nan, 0.0, 0.0))
    assert T.score(_done(white_fuse=racing)) == 0.0  # a speed that is no number: not a part that still moves


# -- the layout ------------------------------------------------------------------------------------------------------

LOOSE = [*T.FUSES, *T.BATTERIES]
BOXES = {"bin": (T.BIN_XY, BIN_HALF, T.BIN_BACK), "small box": (T.BOX_XY, BOX_HALF, T.BOX_BACK)}
WHERE = {f.name: "bin" for f in T.FUSES} | {b.name: "small box" for b in T.BATTERIES}


def test_the_batteries_turn_any_way_round_and_the_fuses_less(layout):
    assert all(layout.spread(T, b) == math.pi for b in T.BATTERIES)
    assert all(0 < layout.spread(T, f) < math.pi for f in T.FUSES)


def test_the_two_boxes_stand_apart_on_the_table():
    gap = T.BOX_XY[1] + BOX_HALF[1]  # the small box's left side
    assert T.BIN_XY[1] - BIN_HALF[1] - gap > 0.04


def test_no_two_parts_can_touch_whatever_the_layout(layout):
    for a, b in itertools.combinations(LOOSE, 2):
        gap = layout.gap(layout.placed(T, a), layout.placed(T, b))
        assert gap > layout.GAP, f"{a.name} and {b.name} can touch: gap {gap:.4f}"


def test_the_open_fingers_around_each_part_stay_clear_of_the_others(layout):
    for part, other in itertools.permutations(LOOSE, 2):
        gap = layout.finger_gap(layout.placed(T, part), layout.placed(T, other), T.TOP)
        assert gap > layout.GAP, f"{other.name} can be under a finger of {part.name}: gap {gap:.4f}"


def test_no_part_can_reach_a_box_or_come_near_an_arms_base(layout):
    for part in LOOSE:
        for box, (xy, box_half, _) in BOXES.items():
            assert layout.gap(layout.placed(T, part), layout.fixed_box(box, xy, box_half)) > layout.GAP, (
                part.name,
                box,
            )
        assert layout.base_clearance(part.pos[:2]) > layout.BASE_CLEARANCE, part.name


@pytest.mark.parametrize("name", [p.name for p in LOOSE])
def test_the_right_arm_picks_each_part_and_lets_it_go_in_its_box_wherever_and_however_it_lies(name, layout):
    """The right arm picks every part, so the left one never moves (and only the right arm reaches into the small
    box). On its way in, the carry passes over no other box."""
    part = next(p for p in LOOSE if p.name == name)
    xy, box_half, height = BOXES[WHERE[name]]
    box = layout.box_located(xy, box_half, height, T.TOP)
    other_xy, other_half, _ = next(v for k, v in BOXES.items() if k != WHERE[name])
    for start, turn in layout.layouts(part.pos[:2], layout.spread(T, part)):
        move = layout.pick_and_drop(part, start, box, T.TOP, turn)
        assert move.arm == "right" and move.drop is not None, f"from {start} turned {turn:.2f}: {move}"
        assert not move.crosses(other_xy, other_half), f"from {start} turned {turn:.2f} it crosses the other box"


def test_the_demo_grips_each_part_as_the_primitives_do(layout):
    from yam_arena.station import BASES

    from phd_cap.cap import motion

    demo = load(TASK_DIR / "demo.py").module
    for part in LOOSE:
        grip = layout.grip(part, 0.0, T.TOP)
        assert math.cos(2 * (demo.YAW[part.name] - grip)) == pytest.approx(1.0), (
            part.name
        )  # the same, a half turn aside
        arm = "left" if part.name == "orange_fuse" else "right"
        wrist = motion.wrist_yaw(grip, BASES[arm], part.pos[:2])
        assert abs(math.atan2(math.sin(wrist - demo.YAW[part.name]), math.cos(wrist - demo.YAW[part.name]))) < 1e-9
        located = layout.located(part, part.pos[:2], T.TOP)
        assert pytest.approx(motion.grasp_z(located), abs=1e-3) == T.TOP + demo.GRIP_Z[part.name], part.name


# -- the primitives can do it ----------------------------------------------------------------------------------------


def test_the_primitives_sort_the_four_parts_on_every_dry_layout(layout):
    for seed in range(5):
        skills = layout.dry_skills(TASK, seed)
        for kind, box in (("fuses", "bin"), ("batteries", "small box")):
            for name in skills.objects(kind):
                picked = skills.pick(name)
                placed = skills.place(box)
                assert picked.ok and placed.ok, f"layout {seed}, {name}: pick {picked.reason}, place {placed.reason}"
                assert skills.is_inside(name, box), f"layout {seed}, {name}"
        assert not any(skills.is_inside(f, "small box") for f in skills.objects("fuses")), f"layout {seed}"
        assert not any(skills.is_inside(b, "bin") for b in skills.objects("batteries")), f"layout {seed}"

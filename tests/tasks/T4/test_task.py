"""Offline checks (no GPU, no network): the task file loads, the scorer covers each outcome, the layout leaves room and
keeps the relay the closest part however a seeded reset shifts and turns the parts, and the primitives can do the task
on it."""

from __future__ import annotations

import itertools
import math
import pathlib

import numpy as np
import pytest
from yam_arena.task_file import ObjectState, load

from phd_cap.oracle.perception import kinds_of, names_of

TASK_DIR = pathlib.Path(__file__).resolve().parents[3] / "tasks" / "T4"
TASK = load(TASK_DIR / "task.py")
T = TASK.module

HALF = np.array(T.RELAY_SIZE) / 2  # the relay's bounding box, half edges
FLAT_Z = T.TOP + HALF[2]  # its centre when it lies flat on the table
FLOOR_Z = T.TOP + T.BIN_FLOOR + HALF[2]  # and when it lies flat on the bin floor
# Where each part's centre is, from its file's origin, as the task file lays it (the relay turned a quarter): the
# boxes of these two are offset
CENTRE = {"relay": (0.0, T.RELAY_CENTRE_Y), "multimeter": (0.0051, 0.0)}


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


def _start(**moved):
    """Every object where it starts (centres), with ``moved`` objects at new centres."""
    out = {o.name: _state(o.pos) for o in T.OBJECTS}
    out["picking_bin"] = _state((*T.BIN_XY, T.TOP + 0.05))
    out["relay"] = _state((*_centre(T.RELAY), FLAT_Z), half=HALF)
    out.update({k: v if isinstance(v, ObjectState) else _state(v) for k, v in moved.items()})
    return out


def _relay_at(x, y, z=FLOOR_Z, vel=(0.0, 0.0, 0.0), quat=(0.0, 0.0, 0.0, 1.0)):
    return _state((x, y, z), vel=vel, half=HALF, quat=quat)


def _tipped(axis, angle):
    """The relay's orientation (x, y, z, w) once tipped ``angle`` about the world's horizontal ``axis`` ("x" or "y")
    from how it spawns (turned a quarter about the vertical)."""
    s, c, q = math.sin(angle / 2), math.cos(angle / 2), math.sqrt(0.5)
    # (s, 0, 0, c) or (0, s, 0, c) times the spawn's (0, 0, q, q)
    return (s * q, -s * q, c * q, c * q) if axis == "x" else (s * q, s * q, c * q, c * q)


def test_loads():
    assert TASK.names == ("picking_bin", "relay", "battery", "multimeter", "spark_plug")
    assert TASK.success is not None and TASK.score is not None and TASK.scene == "station"
    assert TASK.docs.startswith("On the station table")


def test_every_part_is_a_part_and_the_bin_is_not():
    """The instruction names a kind, so the program asks objects("part"): the oracle lists the four from KINDS."""
    from phd_cap.oracle.perception import OraclePerception

    perception = OraclePerception(names_of(TASK), lambda: _start(), kinds=kinds_of(TASK))
    assert perception.objects("part") == ["relay", "battery", "multimeter", "spark plug"]
    assert perception.objects("parts") == perception.objects("part")
    assert perception.objects("bin") == ["picking bin"]
    for name in perception.objects("part"):
        perception.locate(name)


def test_the_start_scores_zero():
    assert T.success(_start()) is False and T.score(_start()) == 0.0


def test_relay_still_on_the_bin_floor_succeeds():
    objects = _start(relay=_relay_at(*T.BIN_XY))
    assert T.success(objects) is True and T.score(objects) == 1.0


def test_relay_lying_on_its_side_on_the_bin_floor_succeeds():
    on_side = _relay_at(*T.BIN_XY, z=T.TOP + T.BIN_FLOOR + T.RELAY_SIZE[1] / 2, quat=_tipped("x", math.pi / 2))
    assert T.score(_start(relay=on_side)) == 1.0  # 5.5 cm tall, centre 2.8 cm up


def test_relay_at_rest_propped_on_a_wall_or_standing_on_its_end_succeeds():
    """Let go on the bin's floor and still is enough, whichever way up, as in T5 and T6."""
    tilt = math.radians(30)  # propped on a wall, its lowest edge on the floor
    rise = (T.RELAY_SIZE[0] * math.sin(tilt) + T.RELAY_SIZE[2] * math.cos(tilt)) / 2
    propped = _relay_at(*T.BIN_XY, z=T.TOP + T.BIN_FLOOR + rise, quat=_tipped("y", tilt))
    assert T.success(_start(relay=propped)) is True and T.score(_start(relay=propped)) == 1.0
    on_end = _relay_at(*T.BIN_XY, z=T.TOP + T.BIN_FLOOR + T.RELAY_SIZE[0] / 2, quat=_tipped("y", math.pi / 2))
    assert T.score(_start(relay=on_end)) == 1.0  # 8.1 cm tall, centre 4.2 cm up


def test_relay_held_still_in_the_bin_above_its_floor_is_not_let_go():
    held = _relay_at(*T.BIN_XY, z=FLOOR_Z + 0.025)
    assert T.success(_start(relay=held)) is False and T.score(_start(relay=held)) == 0.5


def test_relay_moving_inside_the_bin_is_half():
    moving = _relay_at(*T.BIN_XY, vel=(0.05, 0.0, 0.0))
    assert T.score(_start(relay=moving)) == 0.5 and not T.success(_start(relay=moving))
    falling = _relay_at(*T.BIN_XY, z=T.TOP + 0.06, vel=(0.0, 0.0, -0.3))
    assert T.score(_start(relay=falling)) == 0.5


def test_relay_rocking_on_the_bin_floor_is_half():
    rocking = _state((*T.BIN_XY, FLOOR_Z), half=HALF, spin=(0.0, 1.0, 0.0))
    assert T.score(_start(relay=rocking)) == 0.5 and not T.success(_start(relay=rocking))


def test_relay_on_a_wall_outside_or_above_the_bin_is_not_in():
    on_wall = T.BIN_XY[1] + T.BIN_HALF[1] - 0.003
    beside = T.BIN_XY[1] + T.BIN_HALF[1] + 0.03
    for y in (on_wall, beside):
        assert T.score(_start(relay=_relay_at(T.BIN_XY[0], y))) == 0.0
    assert T.score(_start(relay=_relay_at(*T.BIN_XY, z=T.TOP + T.BIN_BACK + 0.02))) == 0.0


@pytest.mark.parametrize("name", [d.name for d in T.DISTRACTORS])
def test_another_part_in_the_bin_scores_zero_even_with_the_relay(name):
    wrong = (T.BIN_XY[0] + 0.07, T.BIN_XY[1], T.TOP + 0.02)
    assert T.score(_start(**{name: wrong})) == 0.0
    assert T.score(_start(relay=_relay_at(*T.BIN_XY), **{name: wrong})) == 0.0


def test_an_object_off_the_table_or_not_finite_scores_zero():
    """With the relay at rest in the bin, so that each zero is the violation's: a position that is no number is
    neither over the bin nor fallen, and without the check the trial would score 1."""
    done = _relay_at(*T.BIN_XY)
    plug = _start()["spark_plug"].pos
    assert T.score(_start(relay=done)) == 1.0
    assert T.score(_start(relay=done, battery=(0.4, 0.7, 0.3))) == 0.0
    assert T.score(_start(relay=done, spark_plug=(np.nan, *plug[1:]))) == 0.0
    assert T.score(_start(relay=done, spark_plug=_state(plug, vel=(np.nan, 0.0, 0.0)))) == 0.0
    assert T.score(_start(relay=_relay_at(np.nan, 0.0))) == 0.0


# -- the layout ------------------------------------------------------------------------------------------------------

LOOSE = [T.RELAY, *T.DISTRACTORS]
BIN_HALF = np.array(T.BIN_HALF)


def _placed(layout, part):
    return layout.placed(T, part, CENTRE.get(part.name, (0.0, 0.0)))


def test_every_part_turns_any_way_round(layout):
    assert all(layout.spread(T, part) == math.pi for part in LOOSE)


def test_no_two_parts_can_touch_whatever_the_layout(layout):
    for a, b in itertools.combinations(LOOSE, 2):
        gap = layout.gap(_placed(layout, a), _placed(layout, b))
        assert gap > layout.GAP, f"{a.name} and {b.name} can touch: gap {gap:.4f}"


def test_the_open_fingers_around_the_relay_stay_clear_of_every_other_part(layout):
    for d in T.DISTRACTORS:
        gap = layout.finger_gap(_placed(layout, T.RELAY), _placed(layout, d), T.TOP)
        assert gap > layout.GAP, f"{d.name} can be under a finger: gap {gap:.4f}"


def test_no_part_can_reach_the_bin_or_come_near_an_arms_base(layout):
    bin_ = layout.fixed_box("bin", T.BIN_XY, T.BIN_HALF)
    for part in LOOSE:
        assert layout.gap(_placed(layout, part), bin_) > layout.GAP, part.name
        assert layout.base_clearance(_centre(part)) > layout.BASE_CLEARANCE, part.name


def _distances(part, layout):
    """Each part's distance to the bin at every corner of the jitter square and turn, three ways: between centres in
    the plane and in space, and from its centre to the bin's footprint."""
    bin_centre = np.array([*T.BIN_XY, T.TOP + T.BIN_BACK / 2])
    out = []
    for xy, _ in layout.layouts(part.pos[:2], layout.spread(T, part), CENTRE.get(part.name, (0.0, 0.0))):
        p = np.array([*xy, T.TOP + part.size[2] / 2])
        plane = np.linalg.norm(p[:2] - bin_centre[:2])
        space = np.linalg.norm(p - bin_centre)
        edge = np.linalg.norm(np.maximum(np.abs(p[:2] - bin_centre[:2]) - BIN_HALF, 0.0))
        out.append((plane, space, edge))
    return np.array(out)


@pytest.mark.parametrize("name", [d.name for d in T.DISTRACTORS])
def test_the_relay_is_always_at_least_7_cm_nearer_the_bin_than_any_other_part(name, layout):
    """However the program measures "closest", and wherever the jitter shifts and turns the two."""
    other = next(d for d in T.DISTRACTORS if d.name == name)
    margin = _distances(other, layout).min(axis=0) - _distances(T.RELAY, layout).max(axis=0)
    assert np.all(margin >= 0.07), f"{name}: margins (plane, space, edge) {margin.round(3)}"


def test_an_arm_picks_the_relay_and_lets_it_go_in_the_bin_wherever_and_however_it_lies(layout):
    bin_ = layout.box_located(T.BIN_XY, BIN_HALF, T.BIN_BACK, T.TOP)
    for xy, turn in layout.layouts(T.RELAY_XY, layout.spread(T, T.RELAY), CENTRE["relay"]):
        move = layout.pick_and_drop(T.RELAY, xy, bin_, T.TOP, turn)
        assert move.arm is not None and move.drop is not None, (xy, turn)


def test_the_demo_grips_the_relay_as_the_primitives_do(layout):
    from phd_cap.cap import motion

    demo = load(TASK_DIR / "demo.py").module
    assert {w.yaw for w in demo.demo()["right"]} == {0.0}  # the demo grips with the fingers along y
    assert layout.grip(T.RELAY, 0.0, T.TOP) == 0.0  # and so do the primitives, across its 55 mm side
    relay = layout.located(T.RELAY, _centre(T.RELAY), T.TOP)
    assert pytest.approx(motion.grasp_z(relay), abs=1e-3) == demo.T.TOP + demo.GRIP_Z


# -- the primitives can do it ----------------------------------------------------------------------------------------


def test_the_primitives_put_the_relay_in_the_bin_on_every_dry_layout(layout):
    for seed in range(5):
        skills = layout.dry_skills(TASK, seed)
        picked = skills.pick("relay")
        placed = skills.place("bin")
        assert picked.ok and placed.ok, f"layout {seed}: pick {picked.reason}, place {placed.reason}"
        assert skills.is_inside("relay", "bin"), f"layout {seed}"
        assert all(not skills.is_inside(d.name, "bin") for d in T.DISTRACTORS), f"layout {seed}"

"""On the station table, from the arms outward: five parts lying loose. On the right, the pocket multimeter of T2 in
front of the bin's right half, and an orange fuse farther right, in front of the right arm. On the left, a spark plug,
and a fuse relay beside the bin's left wall. Between the arms, near them, a 9-volt battery. Behind them, the cardboard
picking bin of T1 (27.5 cm wide and 22.7 cm deep, open at the top, its low 6.5 cm front wall toward the robot),
centred between the arms. The multimeter, the spark plug and the orange fuse go in the bin. The parts are loose, and
the bin is fixed in place. Each layout shifts the parts a little and turns them about the vertical.

The parts and the bin are NVIDIA SimReady props (CC-BY 4.0), loaded by ``phd_cap.harness.simready``. The orange fuse
is T3's mega fuse, lying as in T3 (103 mm along y as it is laid). The multimeter lies on the right too, so the right
arm puts both in, and the left arm the spark plug. So the arms take turns at the bin, and ``pick`` sends the arm that
worked before back over its own side first (``cap.motion.stand_clear``). ``place`` lets each part go clear of those
already in, but one can still slide or roll against another: the success counts a part resting on another as in.

Task T6 of tasks/experiments.toml: scripts/run.sh T6 <condition>. Every condition runs this file, except the scripted
demo, which runs demo.py (this task plus a demo()).
"""

from __future__ import annotations

import math

import numpy as np
from yam_arena.constants import GRIPPY_FRICTION
from yam_arena.task_file import TABLE_TOP

import phd_cap.harness.jitter  # noqa: F401 (seeded resets turn the loose parts by YAW_JITTER)
from phd_cap.harness.simready import SimReady

SCENE = "station"
TOP = TABLE_TOP[SCENE]
SUCCESS_HOLD_S = 1.0

# -- the bin: SimReady's open cardboard box A06 (61 x 50.5 x 30.2 cm) scaled to 45 % --------------------------------
BIN_SCALE = 0.45
BIN_XY = (0.34, 0.0)  # its middle within both arms' reach at the carry height: its front wall at x = 0.226
BIN_YAW = -math.pi / 2  # the box's low wall (its -y side) faces the robot (-x)
BIN_HALF = (0.2525 * BIN_SCALE, 0.3055 * BIN_SCALE)  # half depth (x) and half width (y) on the table: 11.4, 13.7 cm
BIN_FLOOR = 0.004 * BIN_SCALE  # floor thickness: 1.8 mm
BIN_BACK = 0.3024 * BIN_SCALE  # back wall: 13.6 cm (the front wall is 6.5 cm)
BIN = SimReady(
    "picking_bin",
    pos=(*BIN_XY, TOP),  # on the table: SimReady's pos is the surface a prop stands on
    size=(2 * BIN_HALF[0], 2 * BIN_HALF[1], BIN_BACK),
    yaw=BIN_YAW,
    package="box_cardboard_open_a06",
    usd="sm_box_cardboard_open_a06_01.usd",
    scale=BIN_SCALE,
)

# -- the targets: the multimeter of T2, a spark plug and the orange fuse of T3 ----------------------------------------
MULTIMETER = SimReady(
    "multimeter",
    pos=(0.10, -0.12, TOP),  # on the right: its centre is 5 mm ahead of this (its box is offset)
    size=(0.1060, 0.0509, 0.0259),
    mass=0.10,  # a pocket multimeter with its batteries
    friction=GRIPPY_FRICTION,  # yam_arena's for its graspable objects, instead of the file's
    package="testingTool_multimeter_c01",
    usd="sm_testingTool_multimeter_c01_01.usd",
    scale=0.6,
    convex=True,  # a box: collide as its hull, so the finger pads grip it cleanly
)
SPARK_PLUG = SimReady(
    "spark_plug",
    pos=(0.11, 0.17, TOP),  # the left arm's side
    size=(0.0785, 0.0138, 0.0158),
    mass=0.05,
    friction=GRIPPY_FRICTION,
    package="engineComponent_spark_plug_b01",
    usd="sm_engineComponent_spark_plug_b01_01.usd",
    convex=True,
    # In Isaac Sim it collides as its bounding box, whose sides are the hex nut's flats. Its hull rolls onto a flat of
    # the hex, the pads close on two corners and it squeezes out of them. T2 and T4 keep the hull: they don't grip it.
    box=True,
)
ORANGE = SimReady(
    "orange_fuse",
    pos=(0.20, -0.34, TOP),  # the right arm's side, in front of it
    size=(0.0394, 0.1029, 0.0394),
    mass=0.02,
    friction=GRIPPY_FRICTION,
    package="consumable_fuse_mega_orange_a01",
    usd="sm_consumable_fuse_mega_orange_a01_01.usd",
    convex=True,
    # Its body is round (a 39 mm cylinder along its length), and its hull rolls along the pads and on the bin's
    # floor, where it rocks for seconds after it is let go (the round-2 probe on Isaac). Its bounding box, whose sides
    # the round body touches, grips on flat faces and lies still.
    box=True,
)

# -- the distractors: the fuse relay of T4 and a 9 V battery ----------------------------------------------------------
RELAY = SimReady(
    "relay",
    pos=(0.30, 0.27, TOP),  # beside the bin's left wall
    size=(0.0809, 0.0553, 0.0300),  # turned a quarter, as in T4: its 80.9 mm side along x
    yaw=math.pi / 2,
    mass=0.03,
    friction=GRIPPY_FRICTION,
    package="consumable_fuse_relay_a01",
    usd="sm_consumable_fuse_relay_a01_01.usd",
    convex=True,
)
BATTERY = SimReady(
    "battery",
    pos=(-0.02, 0.03, TOP),  # in the middle, near the arms
    size=(0.0175, 0.027, 0.0534),
    mass=0.045,  # a real 9 V alkaline battery (the asset's own 0.2 kg is solid steel)
    friction=GRIPPY_FRICTION,
    package="power_battery_9v_a01",
    usd="sm_power_battery_9v_a01_01.usd",
    convex=True,
)
TARGETS = [MULTIMETER, SPARK_PLUG, ORANGE]
DISTRACTORS = [RELAY, BATTERY]

OBJECTS = [BIN, *TARGETS, *DISTRACTORS]

# How far a seeded reset turns each part about the vertical, either way (phd_cap.harness.jitter): any way round.
# Placed so that, wherever a layout shifts (up to object_jitter in x and y) and turns them, no two parts can touch, the
# open fingers around each target stay clear of the others, none reaches the bin, and the right arm picks the
# multimeter and the orange fuse and the left arm the spark plug (tests/tasks/T6).
YAW_JITTER = math.pi

# What a CaP program may call each object, besides its own name (orange_fuse is "orange fuse"). Read by oracle
# perception only, never by the prompt.
NAMES = {
    "multimeter": ("digital multimeter", "pocket multimeter"),
    "orange_fuse": ("mega fuse",),
    "battery": ("9-volt battery", "9 V battery"),
    "picking_bin": ("cardboard picking bin", "cardboard bin", "bin"),
}

# -- scoring ---------------------------------------------------------------------------------------------------------
INSIDE_MARGIN = 0.012  # m: a target's centre is at least this far inside the bin's outer walls
SUPPORT_GAP = 0.01  # m: a part rests on the floor, or on a part under it, when its lowest point is this near it
FALLEN_Z = -0.02  # m above the table: an object whose centre is lower has fallen off the table


def _over_bin(pos, margin: float = 0.0) -> bool:
    """The point is over the bin's footprint, at least ``margin`` inside its outer walls."""
    return bool(abs(pos[0] - BIN_XY[0]) < BIN_HALF[0] - margin and abs(pos[1] - BIN_XY[1]) < BIN_HALF[1] - margin)


def _finite(objects) -> bool:
    return all(np.all(np.isfinite(s.pos)) and np.all(np.isfinite(s.lin_vel)) for s in objects.values())


def _violation(objects) -> bool:
    """Scores 0: a non-finite state, an object off the table, or a distractor over the bin (packed by mistake)."""
    if not _finite(objects):
        return True
    if any(objects[o.name].pos[2] < TOP + FALLEN_Z for o in OBJECTS if o.free):
        return True
    return any(_over_bin(objects[d.name].pos) for d in DISTRACTORS)


def _half_height(spec, state) -> float:
    """Half the height of ``spec``'s box as the part lies in ``state``: its ``size`` (along the world's axes at its
    spawn ``yaw``) turned as the part has turned since (its ``quat_xyzw``)."""
    x, y, z, w = (float(v) for v in state.quat_xyzw)
    row = (2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y))  # the rotation's vertical row
    c, s = math.cos(spec.yaw), math.sin(spec.yaw)
    up = (c * row[0] - s * row[1], s * row[0] + c * row[1], row[2])  # each declared edge's share of the height
    return sum(abs(u) * edge for u, edge in zip(up, spec.size, strict=True)) / 2


def _overlap(a, b) -> bool:
    """Whether two objects' footprints overlap (their world-aligned boxes, seen from above)."""
    return bool(np.all(a.low[:2] < b.high[:2]) and np.all(b.low[:2] < a.high[:2]))


def _supported(parts, objects, floor: float) -> set[str]:
    """The ``parts`` (all inside one box) let go in it: resting on its floor (at height ``floor``), or on another of
    them that is. A part rests on what is under it when the lowest point of its box is within SUPPORT_GAP of the
    floor, or of the top of a part under it whose footprint it overlaps. One held in the fingers above rests on
    nothing."""
    low = {p.name: objects[p.name].pos[2] - _half_height(p, objects[p.name]) for p in parts}
    high = {p.name: objects[p.name].pos[2] + _half_height(p, objects[p.name]) for p in parts}
    supported = {name for name, z in low.items() if z <= floor + SUPPORT_GAP}
    grown = True
    while grown:
        grown = False
        for p in parts:
            if p.name not in supported and any(
                abs(low[p.name] - high[q]) <= SUPPORT_GAP and _overlap(objects[p.name], objects[q]) for q in supported
            ):
                supported.add(p.name)
                grown = True
    return supported


def _inside(objects) -> list[str]:
    """The targets inside the bin: centre over it, clear of its walls, and below their top."""
    return [
        t.name
        for t in TARGETS
        if _over_bin(objects[t.name].pos, INSIDE_MARGIN) and objects[t.name].pos[2] < TOP + BIN_BACK
    ]


def _let_go(objects, inside) -> set[str]:
    """Of the targets ``inside`` the bin, those resting on its floor or on another target in it, not held above."""
    return _supported([t for t in TARGETS if t.name in inside], objects, TOP + BIN_FLOOR)


def success(objects) -> bool:
    """The multimeter, the spark plug and the orange fuse in the bin, all let go there and still, and no distractor
    over the bin or any object off the table."""
    return score(objects) == 1.0


def score(objects) -> float:
    """1.0 for success. Otherwise partial credit, up to 0.5: half the share of the three targets inside the bin (0.5
    when all three are in but one still moves or is held). 0 for any violation."""
    if _violation(objects):
        return 0.0
    inside = _inside(objects)
    if (
        len(inside) == len(TARGETS)
        and all(objects[n].resting() for n in inside)
        and _let_go(objects, inside) == set(inside)
    ):
        return 1.0
    return 0.5 * len(inside) / len(TARGETS)

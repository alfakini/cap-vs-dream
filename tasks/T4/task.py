"""On the station table, from the arms outward: four parts lying loose, all near the arms but one: a 9-volt battery
between the arms' bases, a spark plug in front of the left arm, a pocket multimeter in front of the right arm and to
its right, and a fuse relay alone in front of the middle of the cardboard picking bin of T1 (27.5 cm wide and 22.7 cm
deep, open at the top, its low 6.5 cm front wall toward the robot), centred between the arms. The parts are loose, and
the bin is fixed in place. Each layout shifts the parts a little and turns them about the vertical.

The parts and the bin are NVIDIA SimReady props (CC-BY 4.0), loaded by ``phd_cap.harness.simready``. The target is
the part closest to the bin, the relay (55 x 81 x 30 mm, laid turned a quarter, its 81 mm side along x). Wherever
the layout shifts and turns the parts, it is at least 7 cm nearer the bin than any other, whether the distance is
taken between centres, in the plane or in space, or to the bin's nearest edge.

Task T4 of tasks/experiments.toml: scripts/run.sh T4 <condition>. Every condition runs this file, except the scripted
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

# -- the target: SimReady's fuse relay A01 (55.3 x 80.9 x 30 mm), turned a quarter --------------------------------
RELAY_XY = (0.13, 0.0)  # in front of the bin's middle, reachable by either arm
RELAY_SIZE = (0.0809, 0.0553, 0.0300)  # turned: its 80.9 mm side along x
RELAY_CENTRE_Y = 0.00325  # turned, the file's origin is 3 mm right of the relay's centre (its box is offset)
RELAY = SimReady(
    "relay",
    pos=(*RELAY_XY, TOP),  # loose: SimReady spawns it 1 mm up and it settles onto the table
    size=RELAY_SIZE,
    yaw=math.pi / 2,
    mass=0.03,
    friction=GRIPPY_FRICTION,  # yam_arena's for its graspable objects, instead of the file's
    package="consumable_fuse_relay_a01",
    usd="sm_consumable_fuse_relay_a01_01.usd",
    convex=True,  # a box: collide as its hull, so the finger pads grip it cleanly
)

# -- the distractors: a 9 V battery, the pocket multimeter of T2 and a spark plug, all farther from the bin ----------
BATTERY = SimReady(
    "battery",
    pos=(-0.05, 0.0, TOP),  # behind the relay, between the arms' bases
    size=(0.0175, 0.027, 0.0534),
    mass=0.045,  # a real 9 V alkaline battery (the asset's own 0.2 kg is solid steel)
    friction=GRIPPY_FRICTION,
    package="power_battery_9v_a01",
    usd="sm_power_battery_9v_a01_01.usd",
    convex=True,
)
MULTIMETER = SimReady(
    "multimeter",
    pos=(
        0.12,
        -0.40,
        TOP,
    ),  # in front of the right arm and to its right, its centre 5 mm ahead of this (its box is offset)
    size=(0.1060, 0.0509, 0.0259),
    mass=0.10,
    friction=GRIPPY_FRICTION,
    package="testingTool_multimeter_c01",
    usd="sm_testingTool_multimeter_c01_01.usd",
    scale=0.6,
    convex=True,
)
SPARK_PLUG = SimReady(
    "spark_plug",
    pos=(-0.06, 0.17, TOP),  # in front of the left arm's base
    size=(0.0785, 0.0138, 0.0158),
    mass=0.05,
    friction=GRIPPY_FRICTION,
    package="engineComponent_spark_plug_b01",
    usd="sm_engineComponent_spark_plug_b01_01.usd",
    convex=True,
)
DISTRACTORS = [BATTERY, MULTIMETER, SPARK_PLUG]

OBJECTS = [BIN, RELAY, *DISTRACTORS]

# How far a seeded reset turns each part about the vertical, either way (phd_cap.harness.jitter): any way round.
# Placed so that, wherever a layout shifts (up to object_jitter in x and y) and turns them, no two parts can touch, the
# open fingers around the relay stay clear of the others, none reaches the bin, and the relay stays at least 7 cm
# nearer the bin than any other part (tests/tasks/T4).
YAW_JITTER = math.pi

# What a CaP program may call each object, besides its own name (spark_plug is "spark plug"). Read by oracle
# perception only, never by the prompt.
NAMES = {
    "battery": ("9-volt battery", "9 V battery"),
    "multimeter": ("digital multimeter", "pocket multimeter"),
    "picking_bin": ("cardboard picking bin", "cardboard bin", "bin"),
}
# The kind the instruction names, which every part shares: objects("part") lists the four, and locate("part") is
# unknown. Read by oracle perception only.
KINDS = {part.name: ("part",) for part in [RELAY, *DISTRACTORS]}

# -- scoring ---------------------------------------------------------------------------------------------------------
INSIDE_MARGIN = 0.012  # m: the relay's centre is at least this far inside the bin's outer walls
SUPPORT_GAP = 0.01  # m: a part rests on the floor, or on a part under it, when its lowest point is this near it
FALLEN_Z = -0.02  # m above the table: an object whose centre is lower has fallen off the table


def _over_bin(pos, margin: float = 0.0) -> bool:
    """The point is over the bin's footprint, at least ``margin`` inside its outer walls."""
    return bool(abs(pos[0] - BIN_XY[0]) < BIN_HALF[0] - margin and abs(pos[1] - BIN_XY[1]) < BIN_HALF[1] - margin)


def _finite(objects) -> bool:
    return all(np.all(np.isfinite(s.pos)) and np.all(np.isfinite(s.lin_vel)) for s in objects.values())


def _violation(objects) -> bool:
    """Scores 0: a non-finite state, an object off the table, or another part over the bin (the wrong one picked)."""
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


def _in_bin(objects) -> bool:
    """The relay's centre is over the bin, clear of its walls, and below their top, whichever way up it lies."""
    relay = objects["relay"].pos
    return _over_bin(relay, INSIDE_MARGIN) and bool(relay[2] < TOP + BIN_BACK)


def _let_go(objects) -> bool:
    """The relay rests on the bin's floor, not held above it."""
    return "relay" in _supported([RELAY], objects, TOP + BIN_FLOOR)


def success(objects) -> bool:
    """The relay is in the bin, let go on its floor and at rest, and no other part is over the bin or any object off
    the table."""
    return score(objects) == 1.0


def score(objects) -> float:
    """Partial credit (success scores 1.0): 0.5 when the relay is inside the bin but not at rest or not let go (still
    falling, rocking, carried or held in the fingers), and 0 otherwise or for any violation."""
    if _violation(objects):
        return 0.0
    if _in_bin(objects):
        return 1.0 if objects["relay"].resting() and _let_go(objects) else 0.5
    return 0.0

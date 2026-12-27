"""On the station table, from the arms outward: a 9-volt battery standing upright midway between the arms, and four
4 cm wooden blocks around it, one on each diagonal: the red and the blue nearer the arms, on the left and the right,
the green and the yellow farther out, beside the bin. Behind the battery, a cardboard picking bin (27.5 cm wide and
22.7 cm deep, open at the top, its low 6.5 cm front wall toward the robot and its back wall 13.6 cm tall) centred
between the arms. The battery and the blocks are loose, and the bin is fixed in place. Each layout shifts the loose
objects a little and turns them about the vertical.

The battery and the bin are NVIDIA SimReady props (CC-BY 4.0), loaded by ``phd_cap.harness.simready``.

Task T1 of tasks/experiments.toml: scripts/run.sh T1 <condition>. Every condition runs this file, except the
scripted demo, which runs demo.py (this task plus a demo()).
"""

from __future__ import annotations

import math

import numpy as np
from yam_arena.constants import GRIPPY_FRICTION
from yam_arena.task_file import TABLE_TOP, Box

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

# -- the battery: SimReady's 9 V battery A01, 17.5 x 27 x 53.4 mm with its snaps, standing on its base --------------
BATTERY_SIZE = (0.0175, 0.027, 0.0534)
BATTERY_MASS = 0.045  # a real 9 V alkaline battery (the asset's own 0.2 kg is solid steel)
BATTERY_XY = (0.13, 0.0)  # in front of the bin
BATTERY = SimReady(
    "battery",
    pos=(*BATTERY_XY, TOP),  # loose: SimReady spawns it 1 mm up and it settles onto the table
    size=BATTERY_SIZE,
    mass=BATTERY_MASS,
    friction=GRIPPY_FRICTION,  # yam_arena's for its graspable objects, instead of the file's
    package="power_battery_9v_a01",
    usd="sm_power_battery_9v_a01_01.usd",
    convex=True,  # a box: collide as its hull, so the finger pads grip it cleanly
)

# -- four 4 cm painted wooden blocks (40 g) as distractors ----------------------------------------------------------
BLOCK = 0.04
BLOCK_MASS = 0.04
BLOCK_LAYOUT = {  # name: ((x, y), sRGB colour)
    # around the battery, one per diagonal, 15 cm or more to its side, clear of the open fingers however it is turned
    "red_block": ((0.0, 0.15), (0.85, 0.12, 0.12)),
    "blue_block": ((0.0, -0.15), (0.15, 0.30, 0.85)),
    "green_block": ((0.30, 0.25), (0.12, 0.65, 0.22)),  # beside the bin
    "yellow_block": ((0.30, -0.25), (0.95, 0.80, 0.10)),
}
BLOCKS = [
    Box(name, pos=(x, y, TOP + BLOCK / 2), size=(BLOCK,) * 3, mass=BLOCK_MASS, color=color)
    for name, ((x, y), color) in BLOCK_LAYOUT.items()
]

OBJECTS = [BIN, BATTERY, *BLOCKS]

# How far a seeded reset turns each loose object about the vertical, either way (phd_cap.harness.jitter): the battery
# any way round, and a block up to an eighth of a turn, which for a cube is any way round. Placed so that, wherever a
# layout shifts (up to object_jitter in x and y) and turns them, no two can touch, the open fingers around the battery
# stay clear of the blocks, and none reaches the bin (tests/tasks/T1).
YAW_JITTER = {"battery": math.pi, **{b.name: math.pi / 4 for b in BLOCKS}}

# What a CaP program may call each object, besides its own name (picking_bin is "picking bin"). Read by oracle
# perception only, never by the prompt.
NAMES = {
    "battery": ("9-volt battery", "9 V battery"),
    "picking_bin": ("cardboard picking bin", "cardboard bin", "bin"),
}

# -- scoring ---------------------------------------------------------------------------------------------------------
INSIDE_MARGIN = 0.012  # m: the battery's centre is at least this far inside the bin's outer walls
SUPPORT_GAP = 0.01  # m: a part rests on the floor, or on a part under it, when its lowest point is this near it
FALLEN_Z = -0.02  # m above the table: an object whose centre is lower has fallen off the table


def _over_bin(pos, margin: float = 0.0) -> bool:
    """The point is over the bin's footprint, at least ``margin`` inside its outer walls."""
    return bool(abs(pos[0] - BIN_XY[0]) < BIN_HALF[0] - margin and abs(pos[1] - BIN_XY[1]) < BIN_HALF[1] - margin)


def _finite(objects) -> bool:
    return all(np.all(np.isfinite(s.pos)) and np.all(np.isfinite(s.lin_vel)) for s in objects.values())


def _violation(objects) -> bool:
    """Scores 0: a non-finite state, an object off the table, or a block over the bin (packed by mistake)."""
    if not _finite(objects):
        return True
    if any(objects[o.name].pos[2] < TOP + FALLEN_Z for o in OBJECTS if o.free):
        return True
    return any(_over_bin(objects[b.name].pos) for b in BLOCKS)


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
    """The battery's centre is over the bin, clear of its walls, and below their top, whichever way up it lies."""
    battery = objects["battery"].pos
    return _over_bin(battery, INSIDE_MARGIN) and bool(battery[2] < TOP + BIN_BACK)


def _let_go(objects) -> bool:
    """The battery rests on the bin's floor, not held above it."""
    return "battery" in _supported([BATTERY], objects, TOP + BIN_FLOOR)


def success(objects) -> bool:
    """The battery is in the bin, let go on its floor and at rest, and no block is over the bin or any object off the
    table."""
    return score(objects) == 1.0


def score(objects) -> float:
    """Partial credit (success scores 1.0): 0.5 when the battery is inside the bin but not at rest or not let go
    (still falling, rocking, carried or held in the fingers), and 0 otherwise or for any violation."""
    if _violation(objects):
        return 0.0
    if _in_bin(objects):
        return 1.0 if objects["battery"].resting() and _let_go(objects) else 0.5
    return 0.0

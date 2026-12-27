"""On the station table, from the arms outward: four automotive fuses lying loose, an orange one among a green, a
yellow and a white one, which differ in size as well as colour: the orange in front of the bin's right half, the green
on the left nearer the arms, the yellow beside the bin's left wall and the white beside its right wall. Behind the
orange fuse, the cardboard picking bin of T1 (27.5 cm wide and 22.7 cm deep, open at the top, its low 6.5 cm front wall
toward the robot), centred between the arms. The fuses are loose, and the bin is fixed in place. Each layout shifts
the fuses a little and turns them about the vertical.

The fuses and the bin are NVIDIA SimReady props (CC-BY 4.0), loaded by ``phd_cap.harness.simready``. The target is
the orange one, a mega fuse (39 x 103 x 39 mm): at 103 mm it is too long for the open fingers (94 mm apart), so
it is gripped across its 39 mm side (with the fingers along x as it is laid, whichever way a layout turns it).

Task T3 of tasks/experiments.toml: scripts/run.sh T3 <condition>. Every condition runs this file, except the scripted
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

# -- the target: SimReady's mega fuse, orange (39.4 x 102.9 x 39.4 mm) -----------------------------------------------
ORANGE_XY = (0.10, -0.11)  # in front of the bin, on the right arm's side
ORANGE_SIZE = (0.0394, 0.1029, 0.0394)
ORANGE = SimReady(
    "orange_fuse",
    pos=(*ORANGE_XY, TOP),  # loose: SimReady spawns it 1 mm up and it settles onto the table
    size=ORANGE_SIZE,
    mass=0.02,
    friction=GRIPPY_FRICTION,  # yam_arena's for its graspable objects, instead of the file's
    package="consumable_fuse_mega_orange_a01",
    usd="sm_consumable_fuse_mega_orange_a01_01.usd",
    convex=True,
    # Its body is round (a 39 mm cylinder along its length), and its hull rolls along the pads and on the bin's
    # floor, where it rocks for seconds after it is let go (the round-2 probe on Isaac). Its bounding box, whose sides
    # the round body touches, grips on flat faces and lies still.
    box=True,
)

# -- the distractors: a micro green (13 x 53 x 13 mm), a mini yellow (13 x 75 x 14) and a midi white (29 x 67 x 29) ---
GREEN = SimReady(
    "green_fuse",
    pos=(0.08, 0.10, TOP),
    size=(0.0132, 0.0530, 0.0132),
    mass=0.004,
    friction=GRIPPY_FRICTION,
    package="consumable_fuse_micro_green_a01",
    usd="sm_consumable_fuse_micro_green_a01_01.usd",
    convex=True,
)
YELLOW = SimReady(
    "yellow_fuse",
    pos=(0.30, 0.26, TOP),  # beside the bin's left wall
    size=(0.0132, 0.0745, 0.0139),
    mass=0.004,
    friction=GRIPPY_FRICTION,
    package="consumable_fuse_mini_yellow_a01",
    usd="sm_consumable_fuse_mini_yellow_a01_01.usd",
    convex=True,
)
WHITE = SimReady(
    "white_fuse",
    pos=(0.25, -0.32, TOP),  # beside the bin's right wall
    size=(0.0290, 0.0666, 0.0290),
    mass=0.012,
    friction=GRIPPY_FRICTION,
    package="consumable_fuse_midi_white_a01",
    usd="sm_consumable_fuse_midi_white_a01_01.usd",
    convex=True,
)
DISTRACTORS = [GREEN, YELLOW, WHITE]

OBJECTS = [BIN, ORANGE, *DISTRACTORS]

# How far a seeded reset turns each fuse about the vertical, either way (phd_cap.harness.jitter): any way round.
# Placed so that, wherever a layout shifts (up to object_jitter in x and y) and turns them, no two fuses can touch,
# the open fingers around the orange fuse stay clear of the others, and none reaches the bin (tests/tasks/T3).
YAW_JITTER = math.pi

# What a CaP program may call each object, besides its own name (orange_fuse is "orange fuse"). Read by oracle
# perception only, never by the prompt.
NAMES = {
    "orange_fuse": ("mega fuse",),
    "green_fuse": ("micro fuse",),
    "yellow_fuse": ("mini fuse",),
    "white_fuse": ("midi fuse",),
    "picking_bin": ("cardboard picking bin", "cardboard bin", "bin"),
}

# -- scoring ---------------------------------------------------------------------------------------------------------
INSIDE_MARGIN = 0.012  # m: the orange fuse's centre is at least this far inside the bin's outer walls
SUPPORT_GAP = 0.01  # m: a part rests on the floor, or on a part under it, when its lowest point is this near it
FALLEN_Z = -0.02  # m above the table: an object whose centre is lower has fallen off the table


def _over_bin(pos, margin: float = 0.0) -> bool:
    """The point is over the bin's footprint, at least ``margin`` inside its outer walls."""
    return bool(abs(pos[0] - BIN_XY[0]) < BIN_HALF[0] - margin and abs(pos[1] - BIN_XY[1]) < BIN_HALF[1] - margin)


def _finite(objects) -> bool:
    return all(np.all(np.isfinite(s.pos)) and np.all(np.isfinite(s.lin_vel)) for s in objects.values())


def _violation(objects) -> bool:
    """Scores 0: a non-finite state, an object off the table, or another fuse over the bin (the wrong one picked)."""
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
    """The orange fuse's centre is over the bin, clear of its walls, and below their top, whichever way up it lies."""
    fuse = objects["orange_fuse"].pos
    return _over_bin(fuse, INSIDE_MARGIN) and bool(fuse[2] < TOP + BIN_BACK)


def _let_go(objects) -> bool:
    """The orange fuse rests on the bin's floor, not held above it."""
    return "orange_fuse" in _supported([ORANGE], objects, TOP + BIN_FLOOR)


def success(objects) -> bool:
    """The orange fuse is in the bin, let go on its floor and at rest, and no other fuse is over the bin or any object
    off the table."""
    return score(objects) == 1.0


def score(objects) -> float:
    """Partial credit (success scores 1.0): 0.5 when the orange fuse is inside the bin but not at rest or not let go
    (still falling, rocking, carried or held in the fingers), and 0 otherwise or for any violation."""
    if _violation(objects):
        return 0.0
    if _in_bin(objects):
        return 1.0 if objects["orange_fuse"].resting() and _let_go(objects) else 0.5
    return 0.0

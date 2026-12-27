"""On the station table, from the arms outward: two automotive fuses and two 9-volt batteries lying loose and mixed,
all on the right half. An orange fuse lies in front of the bin, right of its middle, a white fuse farther right, in
front of the gap between the boxes, and the batteries at the far right, one in front of the right arm and the other in
front of the small box. Behind them stand two open cardboard boxes, each with its low front wall toward the robot: the
picking bin of T1 (27.5 cm wide and 22.7 cm deep, its front wall 6.5 cm), centred between the arms, and on its right,
set farther back, a smaller box (21.7 cm wide and 17.7 cm deep, its front wall 5.1 cm). The fuses go in the bin and the
batteries in the small box. The parts are loose, and the boxes are fixed in place. Each layout shifts the parts a
little and turns them about the vertical, the batteries any way round and the fuses less.

The parts and the boxes are NVIDIA SimReady props (CC-BY 4.0), loaded by ``phd_cap.harness.simready``. The fuses are
the mega (orange) and midi (white) fuses of T3, turned a quarter so their long side lies along x and the fingers grip
them across their narrow side. The batteries are the same asset twice. Only the right arm reaches into the small box.
Every part lies on the right half, where the right arm is the nearer, so the right arm puts all four in and the left
one never moves: the task tests one arm sorting into two boxes.

Task T5 of tasks/experiments.toml: scripts/run.sh T5 <condition>. Every condition runs this file, except the scripted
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

# -- the small box: SimReady's open cardboard box A03 (62.1 x 50.5 x 30.2 cm) scaled to 35 % ------------------------
# The same shape as the bin, smaller. Its walls are higher than a carried part's base (8.7 cm for a battery) except
# the front one, so a part goes in over the front wall.
BOX_SCALE = 0.35
BOX_XY = (0.40, -0.33)  # right of the bin, 8 cm apart, its front wall at x = 0.31, 9 cm behind the bin's
BOX_HALF = (0.2526 * BOX_SCALE, 0.3103 * BOX_SCALE)  # half depth (x) and half width (y) on the table: 8.8, 10.9 cm
BOX_FLOOR = 0.0039 * BOX_SCALE  # floor thickness: 1.4 mm
BOX_BACK = 0.3024 * BOX_SCALE  # back and side walls: 10.6 cm (the front wall is 5.1 cm)
BOX = SimReady(
    "small_box",
    pos=(*BOX_XY, TOP),
    size=(2 * BOX_HALF[0], 2 * BOX_HALF[1], BOX_BACK),
    yaw=-math.pi / 2,  # its low wall faces the robot, as the bin's does
    package="box_cardboard_open_a03",
    usd="sm_box_cardboard_open_a03_01.usd",
    scale=BOX_SCALE,
)

# -- the fuses, for the bin: mega orange (39.4 x 102.9 x 39.4 mm) and midi white (29 x 66.6 x 29), turned a quarter --
ORANGE = SimReady(
    "orange_fuse",
    pos=(0.08, -0.05, TOP),  # in front of the bin, right of its middle
    size=(0.1029, 0.0394, 0.0394),  # turned: its long side along x
    yaw=math.pi / 2,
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
WHITE = SimReady(
    "white_fuse",
    pos=(0.16, -0.235, TOP),  # in front of the gap between the boxes, yet it goes to the bin
    size=(0.0666, 0.0290, 0.0290),
    yaw=math.pi / 2,
    mass=0.012,
    friction=GRIPPY_FRICTION,
    package="consumable_fuse_midi_white_a01",
    usd="sm_consumable_fuse_midi_white_a01_01.usd",
    convex=True,
    # Round like the orange fuse (29 mm): its hull chatters between the pads and can squeeze out in the carry. Its
    # bounding box grips on flat faces and lies still.
    box=True,
)

# -- the batteries, for the small box: SimReady's 9 V battery A01 twice (17.5 x 27 x 53.4 mm, standing) ------------


def _battery(name: str, x: float, y: float) -> SimReady:
    return SimReady(
        name,
        pos=(x, y, TOP),
        size=(0.0175, 0.027, 0.0534),
        mass=0.045,  # a real 9 V alkaline battery (the asset's own 0.2 kg is solid steel)
        friction=GRIPPY_FRICTION,
        package="power_battery_9v_a01",
        usd="sm_power_battery_9v_a01_01.usd",
        convex=True,
    )


BATTERY_1 = _battery("battery_1", 0.08, -0.43)  # at the far right, in front of the right arm
BATTERY_2 = _battery("battery_2", 0.24, -0.43)  # in front of the small box
FUSES = [ORANGE, WHITE]
BATTERIES = [BATTERY_1, BATTERY_2]
PARTS = [*FUSES, *BATTERIES]

OBJECTS = [BIN, BOX, *FUSES, *BATTERIES]

# How far a seeded reset turns each part about the vertical, either way (phd_cap.harness.jitter): the batteries any way
# round, the orange fuse a twelfth of a turn and the white one an eighth. Four parts share the right half, and turned
# farther a fuse could come under the open fingers around a neighbour. Placed so that, wherever a layout shifts (up to
# object_jitter in x and y) and turns them, no two parts can touch, the open fingers around each stay clear of the
# others, none reaches a box or comes near an arm's base, the right arm picks each, and none is carried over the other
# box (tests/tasks/T5).
YAW_JITTER = {"orange_fuse": math.pi / 6, "white_fuse": math.pi / 4, "battery_1": math.pi, "battery_2": math.pi}

# What a CaP program may call each object, besides its own name (small_box is "small box", battery_1 is "battery 1").
# objects("fuses") lists the two fuses, objects("batteries") the two batteries. Read by oracle perception only.
NAMES = {
    "orange_fuse": ("mega fuse",),
    "white_fuse": ("midi fuse",),
    "picking_bin": ("cardboard picking bin", "cardboard bin", "bin"),
    "small_box": ("small cardboard box",),
}

# -- scoring ---------------------------------------------------------------------------------------------------------
INSIDE_MARGIN = 0.012  # m: a part's centre is at least this far inside its box's outer walls
SUPPORT_GAP = 0.01  # m: a part rests on the floor, or on a part under it, when its lowest point is this near it
FALLEN_Z = -0.02  # m above the table: an object whose centre is lower has fallen off the table


def _over(pos, xy, half, margin: float = 0.0) -> bool:
    """The point is over a box's footprint (centre ``xy``, half extents ``half``), at least ``margin`` inside it."""
    return bool(abs(pos[0] - xy[0]) < half[0] - margin and abs(pos[1] - xy[1]) < half[1] - margin)


def _over_bin(pos, margin: float = 0.0) -> bool:
    return _over(pos, BIN_XY, BIN_HALF, margin)


def _over_box(pos, margin: float = 0.0) -> bool:
    return _over(pos, BOX_XY, BOX_HALF, margin)


def _finite(objects) -> bool:
    return all(np.all(np.isfinite(s.pos)) and np.all(np.isfinite(s.lin_vel)) for s in objects.values())


def _violation(objects) -> bool:
    """Scores 0: a non-finite state, an object off the table, a fuse over the small box or a battery over the bin."""
    if not _finite(objects):
        return True
    if any(objects[o.name].pos[2] < TOP + FALLEN_Z for o in OBJECTS if o.free):
        return True
    return any(_over_box(objects[f.name].pos) for f in FUSES) or any(_over_bin(objects[b.name].pos) for b in BATTERIES)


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
    """The parts inside their own box: centre over it, clear of its walls, and below their top."""
    boxes = [(FUSES, BIN_XY, BIN_HALF, BIN_BACK), (BATTERIES, BOX_XY, BOX_HALF, BOX_BACK)]
    return [
        p.name
        for parts, xy, half, back in boxes
        for p in parts
        if _over(objects[p.name].pos, xy, half, INSIDE_MARGIN) and objects[p.name].pos[2] < TOP + back
    ]


def _let_go(objects, inside) -> set[str]:
    """Of the parts ``inside`` their own box, those resting on its floor or on another part in it, not held above."""
    boxes = [(FUSES, TOP + BIN_FLOOR), (BATTERIES, TOP + BOX_FLOOR)]
    return set().union(*(_supported([p for p in parts if p.name in inside], objects, f) for parts, f in boxes))


def success(objects) -> bool:
    """Both fuses in the bin and both batteries in the small box, all let go there and still, and nothing off the
    table."""
    return score(objects) == 1.0


def score(objects) -> float:
    """1.0 for success. Otherwise partial credit, up to 0.5: half the share of the four parts inside their own box (0.5
    when all four are in but one still moves or is held). 0 for any violation."""
    if _violation(objects):
        return 0.0
    inside = _inside(objects)
    if (
        len(inside) == len(PARTS)
        and all(objects[n].resting() for n in inside)
        and _let_go(objects, inside) == set(inside)
    ):
        return 1.0
    return 0.5 * len(inside) / len(PARTS)

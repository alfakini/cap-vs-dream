"""T5's scripted demo: this task (task.py) plus a ``demo()`` that ``yam_scripted`` plays, on the fixed layout.

``yam_arena`` reads ``demo()`` only from the task file it is given, so this file is a task file of its own: it loads
task.py and forwards to it everything the embodiment reads.

scripts/run.sh T5 demo.
"""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

from yam_arena.constants import FINGER_CLOSED, FINGER_OPEN
from yam_arena.demo import Waypoint, pick_place_waypoints
from yam_arena.task_file import load

_task = load(Path(__file__).with_name("task.py"))
T = _task.module
__doc__ = _task.docs


def __getattr__(name):
    """Everything else the embodiment reads from a task file (SCENE, OBJECTS, success, score, ...) is task.py's."""
    return getattr(T, name)


TRAVEL_Z = T.TOP + 0.12  # a carried part's base clears the bin's 6.5 cm and the box's 5.1 cm front walls
# TCP heights above a part's base: the pad tips 1.3 cm below the TCP, at a third of its height (at most 2 cm up)
GRIP_Z = {"orange_fuse": 0.0261, "white_fuse": 0.0227, "battery_1": 0.0308, "battery_2": 0.0308}
RELEASE_GAP = 0.012  # a part is let go with its base this far above its box's floor
BIN_FLOOR_Z = T.TOP + T.BIN_FLOOR
BOX_FLOOR_Z = T.TOP + T.BOX_FLOOR
# Inside the bin, in its middle and 4 or 5 cm either side of it: the open fingers (along y, 9.4 cm apart) stay clear of
# the side walls. In the small box, two points 8 cm apart, 9 cm behind its front wall, so the second battery does not
# land on the first and the open fingers (along x) clear the front wall. The demo may use both arms (CaP's program uses
# the right one only): the left one takes the orange fuse, in front of the bin, and leaves before the right one comes
# to the bin.
PLACE = {
    "orange_fuse": (0.34, 0.04, BIN_FLOOR_Z),
    "white_fuse": (0.34, -0.05, BIN_FLOOR_Z),
    "battery_1": (0.40, -0.37, BOX_FLOOR_Z),
    "battery_2": (0.40, -0.29, BOX_FLOOR_Z),
}
# The fuses lie along x and are gripped across their narrow side with the fingers along y. The batteries stand with
# their 17.5 mm side along x and are gripped across it, as cap.motion grips them, with the fingers along x: the right
# arm turns its wrist the quarter it reaches at the far right (-pi/2).
YAW = {"orange_fuse": 0.0, "white_fuse": 0.0, "battery_1": -math.pi / 2, "battery_2": -math.pi / 2}
# The white fuse lies right of the bin, beyond its right wall: it is carried first to in front of the bin's front wall,
# where it goes in, then straight in over it (as cap.motion carries a part into a container).
VIA = {"white_fuse": (0.16, -0.05)}
# The right arm has three parts to move and the demo 30 s (600 steps): every motion of the arm is a quarter faster.
# The fingers keep their pace: the run's guardrails move a gripper at most 5 % of its range a step (1 s to close), so
# a faster close would lift with the fingers still half open.
SPEED = 1.25
FINGERS_S = {"close": 0.8, "release": 0.6}
CLEAR = (0.20, 0.25, TRAVEL_Z)  # the left arm waits here once its fuse is in, out of the right arm's way


def _move(name: str) -> list[Waypoint]:
    obj = next(o for o in T.OBJECTS if o.name == name)
    x, y = obj.pos[:2]
    px, py, floor = PLACE[name]
    pick, place = (x, y, T.TOP + GRIP_Z[name]), (px, py, floor + GRIP_Z[name] + RELEASE_GAP)
    out = []
    for w in pick_place_waypoints(pick, place, travel_z=TRAVEL_Z, yaw=YAW[name], speed=SPEED):
        if w.label == "carry" and name in VIA:
            out.append(Waypoint(1.0, (*VIA[name], TRAVEL_Z), FINGER_CLOSED, "carry", YAW[name]))
        out.append(replace(w, duration=FINGERS_S[w.label]) if w.label in FINGERS_S else w)
    return out


def demo():
    """Left arm: the orange fuse into the bin, then out of the way. Right arm: both batteries into the small box, then
    the white fuse into the bin (by then the left arm is long clear of it)."""
    back_out = (
        CLEAR[0],
        PLACE["orange_fuse"][1],
        TRAVEL_Z,
    )  # straight toward the robot: the fingers leave over the front wall
    left = [
        *_move("orange_fuse"),
        Waypoint(1.0, back_out, FINGER_OPEN, "back out"),
        Waypoint(1.0, CLEAR, FINGER_OPEN, "clear"),
    ]
    right = [*_move("battery_1"), *_move("battery_2"), *_move("white_fuse")]
    return {"left": left, "right": right}

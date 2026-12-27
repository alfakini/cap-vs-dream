"""T6's scripted demo: this task (task.py) plus a ``demo()`` that ``yam_scripted`` plays, on the fixed layout.

``yam_arena`` reads ``demo()`` only from the task file it is given, so this file is a task file of its own: it loads
task.py and forwards to it everything the embodiment reads.

scripts/run.sh T6 demo.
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


TRAVEL_Z = T.TOP + 0.12  # a carried part's base clears the bin's 6.5 cm front wall
FLOOR_Z = T.TOP + T.BIN_FLOOR
RELEASE_GAP = 0.012  # a part is let go with its base this far above what it lands on
MULTIMETER_CENTRE_X = 0.0051  # the multimeter file's origin is 5 mm behind its centre along x (its box is offset)
# TCP heights above a part's base: the pad tips at a third of its height, at most 2 cm up (1.3 cm below the TCP)
GRIP_Z = {"multimeter": 0.0216, "spark_plug": 0.0183, "orange_fuse": 0.0261}
# Inside the bin, each clear of the others: the spark plug at the back on the left, the multimeter in front of the
# middle, and the orange fuse at the back on the right, its long side along x.
PLACE = {
    "multimeter": (0.30, 0.02, FLOOR_Z),
    "orange_fuse": (0.38, -0.07, FLOOR_Z),
    "spark_plug": (0.37, 0.07, FLOOR_Z),
}
# Each gripped across its narrow side, as cap.motion grips it. The right arm reaches the fuse (10.3 cm long along y)
# with the fingers along x by turning its wrist the quarter toward the left (-pi/2), and over the bin it cannot: it
# turns the wrist back to 0 as it carries the fuse, which then lies along x.
YAW = {"multimeter": 0.0, "spark_plug": 0.0, "orange_fuse": -math.pi / 2}
PLACE_YAW = {"orange_fuse": 0.0}
# On the way in, the carry goes first to in front of the bin's front wall (back toward the robot for the fuse, which
# lies beside it), then straight in over it, as cap.motion carries a part into a container.
VIA = {"spark_plug": [(0.157, 0.07)], "orange_fuse": [(0.145, -0.34), (0.145, -0.07)]}
# The demo has 30 s (600 steps), and the right arm waits for the left one to leave the bin: every motion of the arm
# is a quarter faster. The fingers keep their pace: the run's guardrails move a gripper at most 5 % of its range a step
# (1 s to close), so a faster close would lift with the fingers still half open.
SPEED = 1.25
FINGERS_S = {"close": 0.8, "release": 0.6}
# At that pace they reach the 1.4 cm spark plug only at the end of the close, so on it they hold closed before the
# lift, as cap.motion.grab does, or they would still be closing on it as it lifts. The wider parts need no hold.
SETTLE_S = {"spark_plug": 0.3}
CLEAR = (0.20, 0.25, TRAVEL_Z)  # the left arm waits here once the spark plug is in, out of the right arm's way


def _move(name: str) -> list[Waypoint]:
    obj = next(o for o in T.OBJECTS if o.name == name)
    x, y = obj.pos[:2]
    if name == "multimeter":
        x += MULTIMETER_CENTRE_X
    px, py, under = PLACE[name]
    pick, place = (x, y, T.TOP + GRIP_Z[name]), (px, py, under + GRIP_Z[name] + RELEASE_GAP)
    out = []
    end_yaw = PLACE_YAW.get(name, YAW[name])
    for w in pick_place_waypoints(pick, place, travel_z=TRAVEL_Z, yaw=YAW[name], place_yaw=end_yaw, speed=SPEED):
        if w.label == "carry":
            out += [Waypoint(1.0, (*v, TRAVEL_Z), FINGER_CLOSED, "carry", end_yaw) for v in VIA.get(name, [])]
        out.append(replace(w, duration=FINGERS_S[w.label]) if w.label in FINGERS_S else w)
        if w.label == "close" and name in SETTLE_S:
            out.append(replace(w, duration=SETTLE_S[name], label="settle"))
    return out


def demo():
    """Left arm: the spark plug into the bin, then out of the way. Right arm: pick the multimeter and wait above it
    until the left arm is clear, then the multimeter into the bin, and the orange fuse beside it."""
    back_out = (
        CLEAR[0],
        PLACE["spark_plug"][1],
        TRAVEL_Z,
    )  # straight toward the robot: the fingers leave over the front wall
    left = [
        *_move("spark_plug"),
        Waypoint(1.0, back_out, FINGER_OPEN, "back out"),
        Waypoint(1.0, CLEAR, FINGER_OPEN, "clear"),
    ]
    first = _move("multimeter")
    lifted = next(i for i, w in enumerate(first) if w.label == "lift") + 1
    held = sum(w.duration for w in first[:lifted])
    wait = replace(first[lifted - 1], duration=max(0.0, sum(w.duration for w in left) - held), label="wait")
    return {"left": left, "right": [*first[:lifted], wait, *first[lifted:], *_move("orange_fuse")]}

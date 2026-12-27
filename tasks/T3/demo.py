"""T3's scripted demo: this task (task.py) plus a ``demo()`` that ``yam_scripted`` plays, on the fixed layout.

``yam_arena`` reads ``demo()`` only from the task file it is given, so this file is a task file of its own: it loads
task.py and forwards to it everything the embodiment reads.

scripts/run.sh T3 demo.
"""

from __future__ import annotations

import math
from pathlib import Path

from yam_arena.demo import pick_place_waypoints
from yam_arena.task_file import load

_task = load(Path(__file__).with_name("task.py"))
T = _task.module
__doc__ = _task.docs


def __getattr__(name):
    """Everything else the embodiment reads from a task file (SCENE, OBJECTS, success, score, ...) is task.py's."""
    return getattr(T, name)


GRIP_Z = 0.0261  # TCP height above the orange fuse's base: the pad tips 1.3 cm up, at a third of its 3.9 cm height
TRAVEL_Z = T.TOP + 0.12  # the carried fuse's base clears the bin's 6.5 cm front wall by 2.2 cm
YAW = math.pi / 2  # the fuse is 10.3 cm long along y: grip it across its 3.9 cm side, with the fingers along x
# Inside the bin, in its middle and 3 cm right of it: the fuse is 10.3 cm long along y and stays 5 cm clear of the side
# wall. The straight carry from the fuse crosses the low front wall 7 cm right of the bin's middle, 2 cm inside the
# side wall.
PLACE_XY = (0.34, -0.03)
PLACE_Z = T.TOP + T.BIN_FLOOR + GRIP_Z + 0.012  # let go with the fuse's base 1.2 cm above the bin floor


def demo():
    """Right arm: grip the orange fuse across its 39 mm side, carry it over the bin's low front wall, lower it into
    the bin and let go."""
    x, y = T.ORANGE_XY
    return {"right": pick_place_waypoints((x, y, T.TOP + GRIP_Z), (*PLACE_XY, PLACE_Z), travel_z=TRAVEL_Z, yaw=YAW)}

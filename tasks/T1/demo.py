"""T1's scripted demo: this task (task.py) plus a ``demo()`` that ``yam_scripted`` plays, on the fixed layout.

``yam_arena`` reads ``demo()`` only from the task file it is given, so this file is a task file of its own: it loads
task.py and forwards to it everything the embodiment reads.

scripts/run.sh T1 demo.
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


GRIP_Z = 0.0308  # TCP height above the battery's base: the pad tips 1.8 cm up, at a third of its 5.3 cm height
TRAVEL_Z = T.TOP + 0.12  # the carried battery's base clears the bin's 6.5 cm front wall by 2.4 cm
YAW = math.pi / 2  # the fingers along x, across the battery's 17.5 mm side, its narrow one, as cap.motion grips it
# Inside the bin, in its middle and 3 cm right of it: the open fingers (along x, 9.4 cm apart) stay 6 cm clear of the
# front and back walls. The straight carry from the battery crosses the low front wall near the bin's middle.
PLACE_XY = (0.34, -0.03)
PLACE_Z = T.TOP + T.BIN_FLOOR + GRIP_Z + 0.012  # let go with the battery's base 1.2 cm above the bin floor


def demo():
    """Right arm: grip the battery across its 17.5 mm sides, carry it over the bin's low front wall, lower it into the
    bin and let go."""
    pick = (*T.BATTERY_XY, T.TOP + GRIP_Z)  # the battery has settled onto the table
    place = (*PLACE_XY, PLACE_Z)
    return {"right": pick_place_waypoints(pick, place, travel_z=TRAVEL_Z, yaw=YAW)}

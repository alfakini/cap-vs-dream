"""T4's scripted demo: this task (task.py) plus a ``demo()`` that ``yam_scripted`` plays, on the fixed layout.

``yam_arena`` reads ``demo()`` only from the task file it is given, so this file is a task file of its own: it loads
task.py and forwards to it everything the embodiment reads.

scripts/run.sh T4 demo.
"""

from __future__ import annotations

from pathlib import Path

from yam_arena.demo import pick_place_waypoints
from yam_arena.task_file import load

_task = load(Path(__file__).with_name("task.py"))
T = _task.module
__doc__ = _task.docs


def __getattr__(name):
    """Everything else the embodiment reads from a task file (SCENE, OBJECTS, success, score, ...) is task.py's."""
    return getattr(T, name)


GRIP_Z = 0.023  # TCP height above the relay's base: the pad tips 1 cm up, at a third of its 3 cm height
TRAVEL_Z = T.TOP + 0.12  # the carried relay's base clears the bin's 6.5 cm front wall by 2.7 cm
# Inside the bin, in its middle and 3 cm right of it: the 8.1 cm relay clears the front and back walls by 7 cm, and the
# open fingers (along y, 9.4 cm apart) stay clear of the side walls.
PLACE_XY = (0.34, -0.03)
PLACE_Z = T.TOP + T.BIN_FLOOR + GRIP_Z + 0.012  # let go with the relay's base 1.2 cm above the bin floor


def demo():
    """Right arm: grip the relay across its 55 mm side, carry it over the bin's low front wall, lower it into the bin
    and let go."""
    x, y = T.RELAY_XY
    pick = (x, y + T.RELAY_CENTRE_Y, T.TOP + GRIP_Z)
    return {"right": pick_place_waypoints(pick, (*PLACE_XY, PLACE_Z), travel_z=TRAVEL_Z)}

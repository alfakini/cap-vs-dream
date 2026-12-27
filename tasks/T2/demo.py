"""T2's scripted demo: this task (task.py) plus a ``demo()`` that ``yam_scripted`` plays, on the fixed layout.

``yam_arena`` reads ``demo()`` only from the task file it is given, so this file is a task file of its own: it loads
task.py and forwards to it everything the embodiment reads.

scripts/run.sh T2 demo.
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


GRIP_Z = 0.0216  # TCP height above the multimeter's base: the pad tips 9 mm up, at a third of its 2.6 cm height
TRAVEL_Z = T.TOP + 0.12  # the carried multimeter's base clears the bin's 6.5 cm front wall by 2.9 cm
CENTRE_X = 0.0051  # the file's origin is 5 mm behind the multimeter's centre along x (its bounding box is offset)
# Inside the bin, in its middle and 3 cm right of it: the 10.6 cm multimeter clears the front and back walls by 6 cm,
# and the open fingers (along y, 9.4 cm apart) stay clear of the side walls. The straight carry from the multimeter
# crosses the low front wall near the bin's middle.
PLACE_XY = (0.34, -0.03)
PLACE_Z = T.TOP + T.BIN_FLOOR + GRIP_Z + 0.012  # let go with the multimeter's base 1.2 cm above the bin floor


def demo():
    """Right arm: grip the multimeter across its 51 mm width, carry it over the bin's low front wall, lower it into
    the bin and let go."""
    x, y = T.MULTIMETER_XY
    pick = (x + CENTRE_X, y, T.TOP + GRIP_Z)
    place = (*PLACE_XY, PLACE_Z)
    return {"right": pick_place_waypoints(pick, place, travel_z=TRAVEL_Z)}

"""Motion for the primitives: where a grasp or a release goes, and whether an arm can reach it. NumPy only.

A primitive never takes a pose, so the geometry a language model would get wrong is decided here:

- the grip: fingers open across the object's narrow side, pad tips at a third of the object's height (at most 2 cm),
  the gripper straight down (:data:`yam_arena.demo.DOWN_GRIP`). So the pads hold the middle of its sides, from below
  its centre to its top: with the tips at half its height they held only the upper half, and the squeeze could roll
  a flat-sided part over its bottom edge and out of the pads (the round-2 probe on Isaac). With the object's
  footprint (a perception that knows how it is turned) the fingers close across its narrow side at its yaw. Without,
  they close across y when its world-aligned box fits that way, else across x.
- the wrist: a half turn closes the fingers the same way, so of the two the arm takes the one within a quarter turn of
  its heading to the object, where its wrist roll (+-120 deg) has room. Once it has lifted the object clear of the
  table, it turns its wrist to the nearer of its two quarter turns (0, or a quarter toward its own side), so the object
  is carried and let go square to the table's axes, as the containers stand. The waypoints are interpolated the short
  way round, so a turn of more than :data:`MAX_TURN` is played in steps (:func:`unwind`), which keep the wrist roll
  the way it can go.
- the arm: the one nearest the object (in y) that reaches every pose of the motion, by IK on the URDF.
- the carry: at a fixed height above the table. Straight-down poses above about 12 cm cannot be reached over most
  of the table, so a taller carry would leave the arms nothing to reach. An object taller than the carry clears is
  not cleared.
- a release over a container: of the reachable points the open fingers fit around, the one farthest from the objects
  already inside it (nearest its middle when it is empty, or between equals), with the object let go just above the
  container's floor. A target is a container when it is at least twice the held object's footprint and as tall as it
  (a bin, not a plate or a block). Its low front wall faces the robot, and its other walls are higher than a carried
  object's base, so the carry goes in over the front wall: first in front of it (straight back toward the robot, if
  the object was beside the container), then across to in front of the release point, then straight in.
- standing clear: an arm stays where it let go, over the container, until it moves again. Before the other arm moves,
  it backs straight out toward the robot at the carry height, so the open fingers leave over the container's low front
  wall and not through a side wall, then goes over its own side of the table, in front of the containers
  (:func:`stand_clear`), so the two never reach into one container together. Before it moves on itself, it backs out
  the same way (:func:`back_out`).

- a look (a perception that sees with the wrist cameras): the gripper straight down at :data:`LOOK_HEIGHT` above the
  table, shifted so the wrist camera's view centres on the point looked at. The camera sits 7 cm in front of the TCP
  and 6 cm above it and looks about 25 degrees back toward the robot, so its view centres :data:`CAMERA_AIM` from the
  TCP (measured on Isaac), turned with the grip.

Everything is in the world frame, in metres. The waypoints are :class:`yam_arena.demo.Waypoint`, which
``yam_arena.demo.ArmPlan`` turns into joint targets.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import replace
from functools import lru_cache

import numpy as np
from yam_arena import ik
from yam_arena.constants import FINGER_CLOSED, FINGER_OPEN, PAD_TIP_PAST_TCP, READY
from yam_arena.demo import Waypoint, grip_rotation

from phd_cap.cap.perception import Footprint, Located

Point = tuple[float, float, float]
Point2 = tuple[float, float]

TRAVEL_HEIGHT = 0.12  # the TCP's carry height above the table, m
OPEN_GAP = 2 * abs(FINGER_OPEN)  # the open pads' distance, 94 mm
FIT_MARGIN = 0.01  # an object must be this much narrower than the open fingers
PAD_REACH = 0.02  # pad tips at a third of the object's height, but no higher than this above its base
RELEASE_GAP = 0.012  # an object is let go this far above a container's floor
ON_TOP_GAP = 0.005  # and this far above a surface it goes on
CLEARANCE = 0.02  # a carried object's base passes this far above a flat target's top
FINGER_CLEARANCE = 0.015  # the open fingers stay this far from a container's walls
EMPTY_GRIP = 0.1  # normalised opening under which the fingers hold nothing (9 mm: nothing graspable is thinner)
REACH_MM = 3.0  # IK is reached within this position error
REACH_DEG = 3.0  # and this orientation error
GRID = 0.02  # spacing of the release points tried over a container
ENTRY_CLEARANCE = 0.03  # a carried object (and the fingers on it) passes this far in front of a container's front wall
CLEAR_XY = (0.20, 0.25)  # where an arm stands clear: this far forward, and this far out to its own side (m)
MAX_TURN = math.radians(135)  # a waypoint turns the wrist at most this far from the one before
TURN_RATE = math.pi / 4  # rad/s: how fast the wrist turns a held object
# The TCP's height above the table in a look: as high as the arms reach straight down over their half of the table.
LOOK_HEIGHT = 0.15
# An arm folded straight up over its base, out of the top camera's view of the table (rendered in the MuJoCo twin):
# where a perception that sees with the cameras has the arms while the top camera measures.
FOLDED = (0.0, 1.5, 3.0, 0.0, 0.0, 0.0)
FOLD_S = 1.5  # s for an arm to fold or unfold
CAMERA_AIM = (-0.03, 0.0)  # where a look's wrist camera view centres from the TCP at grip yaw 0 (m, world x and y)


def grip_yaw(obj: Located, footprint: Footprint | None = None) -> float | None:
    """The grip's turn about the vertical (0 closes the fingers along y), or None if the object does not fit. With the
    object's ``footprint`` the fingers close across its narrow side, wherever it is turned (a turn in [-pi/2, pi/2)).
    Without, they close along y if its world-aligned box fits that way, else along x."""
    room = OPEN_GAP - FIT_MARGIN
    if footprint is not None:
        narrow = 0 if footprint.size[0] <= footprint.size[1] else 1  # the object's own axis the fingers close along
        if footprint.size[narrow] > room:
            return None
        return _half_turn(footprint.yaw + (narrow - 1) * math.pi / 2)  # yaw 0 closes along the world's y
    if obj.size[1] <= room:
        return 0.0
    if obj.size[0] <= room:
        return math.pi / 2
    return None


def _half_turn(angle: float) -> float:
    """``angle`` in [-pi/2, pi/2): the same grip, as a half turn closes the fingers the same way."""
    return (angle + math.pi / 2) % math.pi - math.pi / 2


def wrist_yaw(yaw: float, base: Sequence[float], xy: Sequence[float]) -> float:
    """The grip ``yaw`` as the arm on ``base`` turns its wrist for it at ``xy``: of the grip and the grip turned a half
    turn (the same for the fingers), the one within a quarter turn of the arm's heading to ``xy``. The wrist roll's
    +-120 deg is centred near that heading, so the other one is often out of reach."""
    heading = math.atan2(float(xy[1]) - float(base[1]), float(xy[0]) - float(base[0]))
    return yaw + math.pi * round((heading - yaw) / math.pi)


def carry_yaw(wrist: float, base: Sequence[float]) -> float:
    """The wrist's turn while the arm on ``base`` carries what it holds: of its two quarter turns, 0 and a quarter
    toward its own side (+pi/2 for the right arm, -pi/2 for the left), the nearer to ``wrist``. Both are within its
    wrist roll's reach wherever it works, and they carry the object square to the table's axes."""
    quarter = math.copysign(math.pi / 2, -float(base[1]))
    return 0.0 if abs(wrist) <= abs(wrist - quarter) else quarter


def carried_size(obj: Located, footprint: Footprint | None, turn: float) -> np.ndarray:
    """The world-aligned box of ``obj`` once the wrist that holds it has turned ``turn`` about the vertical: its
    footprint turned with it, as tall as it was. Without a footprint, its box as it was (the grip never turns)."""
    if footprint is None:
        return np.array(obj.size, dtype=float)
    c, s = abs(math.cos(footprint.yaw + turn)), abs(math.sin(footprint.yaw + turn))
    length, width = (float(v) for v in footprint.size)
    return np.array([c * length + s * width, s * length + c * width, float(obj.size[2])])


def grasp_z(obj: Located) -> float:
    """TCP height of a grasp: the pad tips at a third of the object's height, at most :data:`PAD_REACH`."""
    return obj.bottom + min(obj.size[2] / 3, PAD_REACH) + PAD_TIP_PAST_TCP


@lru_cache(maxsize=4096)
def _reaches(base: Point, x: float, y: float, z: float, yaw: float) -> bool:
    quat = ik.matrix_to_quat_xyzw(grip_rotation(yaw))
    _, position_error, rotation_error = ik.solve((x, y, z), quat, READY, base_pos=base, iters=60)
    return position_error * 1000 <= REACH_MM and math.degrees(rotation_error) <= REACH_DEG


def reaches(base: Sequence[float], pos: Sequence[float], yaw: float = 0.0) -> bool:
    """Whether the arm on ``base`` puts its TCP at ``pos`` with the gripper straight down and turned ``yaw``."""
    x, y, z = (round(float(v), 3) for v in pos)
    return _reaches(tuple(float(v) for v in base), x, y, z, round(yaw, 3))  # type: ignore[arg-type]


def choose_arm(bases: Mapping[str, Sequence[float]], poses: Sequence[Sequence[float]], yaw: float) -> str | None:
    """The arm nearest the first pose (in y) that reaches every pose with the grip ``yaw`` (as its wrist turns for it
    at the first pose) and with the quarter turn it carries at, or None."""
    for arm in sorted(bases, key=lambda a: (abs(poses[0][1] - bases[a][1]), a)):
        wrist = wrist_yaw(yaw, bases[arm], poses[0])
        turns = {wrist, carry_yaw(wrist, bases[arm])}
        if all(reaches(bases[arm], pose, w) for pose in poses for w in turns):
            return arm
    return None


def grab(obj: Located, yaw: float, travel_z: float) -> list[Waypoint]:
    """Over the object, down, close on it, and settle, so the fingers' opening is readable."""
    x, y, _ = (float(v) for v in obj.pos)
    z = grasp_z(obj)
    return [
        Waypoint(1.5, (x, y, travel_z), FINGER_OPEN, "to the object", yaw),
        Waypoint(1.5, (x, y, z), FINGER_OPEN, "descend", yaw),
        Waypoint(0.8, (x, y, z), FINGER_CLOSED, "close", yaw),
        Waypoint(0.3, (x, y, z), FINGER_CLOSED, "settle", yaw),
    ]


def lift(obj: Located, yaw: float, travel_z: float, turn_to: float | None = None) -> list[Waypoint]:
    """Straight up to the carry height, then, if ``turn_to`` (:func:`carry_yaw`) is another turn than the grip's
    ``yaw``, the wrist turns to it there, clear of the table, at :data:`TURN_RATE`."""
    x, y, _ = (float(v) for v in obj.pos)
    out = [Waypoint(1.2, (x, y, travel_z), FINGER_CLOSED, "lift", yaw)]
    if turn_to is not None and turn_to != yaw:
        out.append(Waypoint(max(0.6, abs(turn_to - yaw) / TURN_RATE), (x, y, travel_z), FINGER_CLOSED, "lift", turn_to))
    return out


def back_off(obj: Located, yaw: float, travel_z: float) -> list[Waypoint]:
    """After a grasp that held nothing: open and go back up."""
    x, y, _ = (float(v) for v in obj.pos)
    z = grasp_z(obj)
    return [
        Waypoint(0.8, (x, y, z), FINGER_OPEN, "open", yaw),
        Waypoint(1.0, (x, y, travel_z), FINGER_OPEN, "back up", yaw),
    ]


def is_container(target: Located, held_size: np.ndarray) -> bool:
    """A bin, not a plate or a block: at least twice the held object's footprint, and as tall as it."""
    return bool(
        target.size[0] >= 2 * held_size[0] and target.size[1] >= 2 * held_size[1] and target.size[2] >= held_size[2]
    )


def _middle_first(target: Located, held_size: np.ndarray, yaw: float) -> list[tuple[float, float]]:
    """Release points over a container's floor, nearest its middle first, with room for the open fingers."""
    # How far the held object and the open fingers reach from the release point, in x and y: the fingers spread
    # along y for a grip with yaw 0, and along x for one turned a quarter.
    along_y = abs(math.cos(yaw)) >= abs(math.sin(yaw))
    reach = (held_size[0] / 2, OPEN_GAP / 2) if along_y else (OPEN_GAP / 2, held_size[1] / 2)
    half = [target.size[i] / 2 - reach[i] - FINGER_CLEARANCE for i in (0, 1)]
    if half[0] < 0 or half[1] < 0:
        return []
    steps = [_offsets(h) for h in half]
    points = [(float(target.pos[0] + dx), float(target.pos[1] + dy)) for dx in steps[0] for dy in steps[1]]
    return sorted(points, key=lambda p: math.hypot(p[0] - target.pos[0], p[1] - target.pos[1]))


def _offsets(h: float) -> list[float]:
    """Offsets from a container's middle out to ``h`` either way: every :data:`GRID` from the middle, and ``h``."""
    n = int(h // GRID + 1e-9)
    return sorted({*(k * GRID for k in range(-n, n + 1)), -h, h})


def clearance(point: Sequence[float], held_size: np.ndarray, others: Sequence[Located]) -> float:
    """How far the held object let go at ``point`` stays from the nearest of ``others``: the larger of the x and y
    gaps between their world-aligned boxes (negative when they overlap). Infinite with no others."""
    gaps = [
        float(np.max(np.abs(np.asarray(point[:2]) - o.pos[:2]) - np.asarray(held_size[:2]) / 2 - o.size[:2] / 2))
        for o in others
    ]
    return min(gaps, default=math.inf)


def entry(target: Located, held_size: np.ndarray, point: Sequence[float], start: Sequence[float]) -> list[Point2]:
    """Where a carry from ``start`` goes on its way into a container, at the carry height, before it goes straight in
    to the release ``point``: straight back toward the robot until the held object is clear of the container's front
    wall (if it is not already), then across to in front of ``point``."""
    clear = float(target.pos[0] - target.size[0] / 2 - held_size[0] / 2 - ENTRY_CLEARANCE)
    out = [] if start[0] <= clear else [(clear, float(start[1]))]
    return [*out, (clear, float(point[1]))]


def drop_point(
    target: Located | tuple[float, float],
    held_size: np.ndarray,
    yaw: float,
    hang: float,
    base: Sequence[float],
    table_top: float,
    travel_z: float,
    inside: Sequence[Located] = (),
    start: Sequence[float] | None = None,
) -> tuple[Point, float] | None:
    """Where the held object is let go: ((x, y, TCP height at release), TCP height to carry at), or None if the
    arm on ``base`` cannot get there. ``hang`` is the TCP's height above the held object's base. Over a container,
    the reachable point farthest from the objects ``inside`` it (:func:`clearance`), the middle first between
    equals, whose way in from ``start`` (where the carry starts, :func:`entry`) the arm reaches too."""
    container = isinstance(target, Located) and is_container(target, held_size)
    if not isinstance(target, Located):
        candidates, floor = [(float(target[0]), float(target[1]))], table_top + ON_TOP_GAP
    elif container:
        candidates, floor = _middle_first(target, held_size, yaw), target.bottom + RELEASE_GAP
        candidates.sort(key=lambda p: -clearance(p, held_size, inside))  # stable: the middle first between equals
    else:
        candidates, floor = [(float(target.pos[0]), float(target.pos[1]))], target.top + ON_TOP_GAP
        travel_z = max(travel_z, target.top + CLEARANCE + hang)
    for x, y in candidates:
        way = entry(target, held_size, (x, y), (x, y) if start is None else start) if container else []
        if all(reaches(base, (vx, vy, travel_z), yaw) for vx, vy in way) and (
            reaches(base, (x, y, floor + hang), yaw) and reaches(base, (x, y, travel_z), yaw)
        ):
            return (x, y, floor + hang), travel_z
    return None


def unwind(start: Sequence[float] | None, start_yaw: float, waypoints: Sequence[Waypoint]) -> list[Waypoint]:
    """``waypoints`` with every turn of the wrist of more than :data:`MAX_TURN` from the waypoint before (from
    ``start``, where the arm is, turned ``start_yaw``) split into equal steps along the way. The plan turns the
    gripper the short way round between two waypoints, and between grips more than a half turn apart that is the
    way the wrist roll cannot go (+-120 deg)."""
    out: list[Waypoint] = []
    pos, yaw = (None if start is None else np.asarray(start, dtype=float)), float(start_yaw)
    for w in waypoints:
        target = np.asarray(w.pos, dtype=float)
        steps = max(1, math.ceil(abs(w.yaw - yaw) / MAX_TURN))
        for k in range(1, steps):
            at = target if pos is None else pos + k / steps * (target - pos)
            out.append(
                replace(
                    w, duration=w.duration / steps, pos=tuple(float(v) for v in at), yaw=yaw + k / steps * (w.yaw - yaw)
                )
            )
        out.append(w if steps == 1 else replace(w, duration=w.duration / steps))
        pos, yaw = target, float(w.yaw)
    return out


def look(x: float, y: float, table_top: float, yaw: float = 0.0, height: float = LOOK_HEIGHT) -> list[Waypoint]:
    """Over (x, y) with the wrist camera's view centred on it, the TCP ``height`` above the table, gripper open and
    straight down, then still for a moment so the camera sees a settled scene."""
    c, s = math.cos(yaw), math.sin(yaw)
    ax, ay = CAMERA_AIM
    at = (x - (c * ax - s * ay), y - (s * ax + c * ay), table_top + height)
    return [Waypoint(1.5, at, FINGER_OPEN, "look", yaw), Waypoint(0.5, at, FINGER_OPEN, "hold still", yaw)]


def back_out(at: Sequence[float], travel_z: float) -> Waypoint:
    """From ``at`` (where the arm let go, over a container), straight back toward the robot to :data:`CLEAR_XY`'s x, at
    the carry height, fingers open and along y, so they leave over the container's low front wall."""
    return Waypoint(1.0, (min(float(at[0]), CLEAR_XY[0]), float(at[1]), travel_z), FINGER_OPEN, "back out", 0.0)


def stand_clear(base: Sequence[float], at: Sequence[float], travel_z: float) -> list[Waypoint]:
    """From ``at`` (where the arm last went), straight back toward the robot (:func:`back_out`), then over the arm's
    own side of the table (its base's side of y = 0), at the carry height, fingers open."""
    x, y = CLEAR_XY
    return [
        back_out(at, travel_z),
        Waypoint(1.5, (x, math.copysign(y, base[1]), travel_z), FINGER_OPEN, "stand clear", 0.0),
    ]


def carry(point: Point, travel_z: float, yaw: float, way: Sequence[Point2] = ()) -> list[Waypoint]:
    """At the carry height through the points ``way`` (:func:`entry`), then over ``point``."""
    x, y, _ = point
    legs = [Waypoint(1.2, (vx, vy, travel_z), FINGER_CLOSED, "carry", yaw) for vx, vy in way]
    return [*legs, Waypoint(1.2 if legs else 1.8, (x, y, travel_z), FINGER_CLOSED, "carry", yaw)]


def release(point: Point, travel_z: float, yaw: float) -> list[Waypoint]:
    """Lower, let go, go back up, and wait for the object to settle."""
    x, y, z = point
    return [
        Waypoint(1.2, (x, y, z), FINGER_CLOSED, "lower", yaw),
        Waypoint(0.6, (x, y, z), FINGER_OPEN, "release", yaw),
        Waypoint(1.0, (x, y, travel_z), FINGER_OPEN, "retreat", yaw),
        Waypoint(0.5, (x, y, travel_z), FINGER_OPEN, "settle", yaw),
    ]

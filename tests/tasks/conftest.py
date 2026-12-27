"""Layout checks the task tests share, as the ``layout`` fixture: whether parts can touch, whether the open fingers
around a part stay clear of the others, which arm picks a part and where it lets it go, and whether that carry enters
a box clear of the other boxes. Every check holds wherever a seeded reset puts the parts: each loose part shifts up to
``object_jitter`` in x and y (so two shift apart by up to twice that), and turns about the vertical through its file's
origin by up to its task file's ``YAW_JITTER`` either way (``phd_cap.harness.jitter``).

Whether two things touch (:func:`gap`, :func:`finger_gap`) is checked for every shift and every turn: the parts'
outlines are tried every :data:`STEP` of their turns, with what they sweep between two tries added, and a separating
axis gives the gap for the worst shift of each pair of outlines. The motions (:func:`pick_and_drop`) are tried at every
corner of the jitter square and :data:`TURNS` turns over a part's range (:func:`layouts`)."""

from __future__ import annotations

import itertools
import math
import sys
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import numpy as np
import pytest
from yam_arena.station import BASES

from phd_cap.cap import dryrun, motion
from phd_cap.cap.perception import Footprint, Located
from phd_cap.cap.primitives import Skills
from phd_cap.harness import experiments, jitter
from phd_cap.plugins import oracle_perception

JITTER = experiments.load().defaults.embodiment_args["object_jitter"]
GAP = 0.005  # m: what every check leaves between two things that must not touch
FINGER_HALF = (0.008, 0.015)  # a finger's half extent across its closing direction (thin) and along it (wide)
FINGER_REACH = motion.OPEN_GAP / 2 + 0.004  # the open fingers' centres from the grip's, with half a finger's thickness
BASE_CLEARANCE = 0.10  # m: a part's centre stays this far from an arm's base, clear of its plate and lower links
TURNS = 8  # turns the motions are tried at over a part's range of turns
STEP = math.radians(5)  # turns whether two things touch is tried at, at most this far apart


@dataclass(frozen=True)
class Placed:
    """A thing on the table as the checks see it: its outline ``size`` (x, y) as its task file lays it, with its file's
    origin at ``xy``, its centre ``offset`` from that origin, and how far its resets turn it either way. A ``loose``
    part shifts with the jitter, a fixed box does not."""

    name: str
    size: tuple[float, float]
    xy: tuple[float, float]
    spread: float = 0.0
    offset: tuple[float, float] = (0.0, 0.0)
    loose: bool = True

    @property
    def centre(self) -> np.ndarray:
        """Its centre as its task file lays it."""
        return np.asarray(self.xy) + np.asarray(self.offset)


def placed(task, obj, offset: Sequence[float] = (0.0, 0.0)) -> Placed:
    """``obj`` of ``task`` (a task file's module) as the checks see it."""
    return Placed(obj.name, tuple(obj.size[:2]), tuple(obj.pos[:2]), spread(task, obj), tuple(offset), obj.free)


def fixed_box(name: str, xy: Sequence[float], box_half: Sequence[float]) -> Placed:
    """A fixed box (the bin) by its centre and half extents."""
    return Placed(name, (2 * box_half[0], 2 * box_half[1]), tuple(xy), loose=False)


def spread(task, obj) -> float:
    """How far the task's resets turn ``obj`` either way (rad): its ``YAW_JITTER``."""
    return jitter.ranges(task).get(obj.name, 0.0)


def turns(spread: float) -> list[float]:
    """:data:`TURNS` turns over ``[-spread, spread]`` (a whole turn's ends are one turn, so it gets them once), or
    none but 0 for a part that never turns."""
    if spread <= 0:
        return [0.0]
    return [float(t) for t in np.linspace(-spread, spread, TURNS, endpoint=spread < math.pi)]


def _fine(spread: float) -> tuple[np.ndarray, float]:
    """Turns over ``[-spread, spread]`` at most :data:`STEP` apart, and half the step between them."""
    if spread <= 0:
        return np.zeros(1), 0.0
    n = math.ceil(2 * spread / STEP) + 1
    return np.linspace(-spread, spread, n), spread / (n - 1)


def turned(obj, turn: float) -> np.ndarray:
    """The world-aligned footprint (x, y) of ``obj`` turned ``turn`` from how its task file lays it."""
    c, s = abs(math.cos(turn)), abs(math.sin(turn))
    length, width = obj.size[:2]
    return np.array([c * length + s * width, s * length + c * width])


def centre(xy: Sequence[float], turn: float, offset: Sequence[float] = (0.0, 0.0)) -> np.ndarray:
    """Where the centre of a part whose file's origin stands at ``xy`` lies once turned ``turn``: ``offset`` is its
    centre from that origin as its task file lays it."""
    c, s = math.cos(turn), math.sin(turn)
    return np.array([xy[0] + c * offset[0] - s * offset[1], xy[1] + s * offset[0] + c * offset[1]])


def _outlines(p: Placed, angles: np.ndarray):
    """``p``'s outline at each turn: centres (n, 2), its own axes as rows (n, 2, 2), half extents (2,)."""
    c, s = np.cos(angles), np.sin(angles)
    axes = np.stack([np.stack([c, s], -1), np.stack([-s, c], -1)], axis=1)
    ox, oy = p.offset
    centres = np.asarray(p.xy, dtype=float) + np.stack([c * ox - s * oy, s * ox + c * oy], -1)
    return centres, axes, np.asarray(p.size, dtype=float) / 2


def _separation(a, b, shift: float) -> np.ndarray:
    """For every pair of outlines of ``a`` and ``b`` (from :func:`_outlines`), how far apart they stay when either moves
    up to ``shift`` in x and in y toward the other (negative: they can overlap). The separating axes of one outline
    grown by the square of shifts and the other: the outlines' own axes, and x and y (the square's)."""
    (ca, xa, ha), (cb, xb, hb) = a, b
    n_a, n_b = len(ca), len(cb)
    d = cb[None, :, :] - ca[:, None, :]
    world = np.broadcast_to(np.eye(2), (n_a, n_b, 2, 2))
    normals = np.concatenate(
        [np.broadcast_to(xa[:, None], (n_a, n_b, 2, 2)), np.broadcast_to(xb[None, :], (n_a, n_b, 2, 2)), world], axis=2
    )
    along = np.abs(np.einsum("abkj,abj->abk", normals, d))
    ra = sum(ha[i] * np.abs(np.einsum("abkj,aj->abk", normals, xa[:, i])) for i in (0, 1))
    rb = sum(hb[i] * np.abs(np.einsum("abkj,bj->abk", normals, xb[:, i])) for i in (0, 1))
    moved = shift * np.abs(normals).sum(axis=-1)
    return (along - ra - rb - moved).max(axis=-1)


def _sweep(p: Placed) -> float:
    """How far a point of ``p`` can be from the point it turns about (its file's origin)."""
    return math.hypot(*p.size) / 2 + math.hypot(*p.offset)


def gap(a: Placed, b: Placed) -> float:
    """The least gap between ``a`` and ``b`` wherever the jitter shifts and turns them (negative: they can touch)."""
    (ta, da), (tb, db) = _fine(a.spread), _fine(b.spread)
    shift = JITTER * (a.loose + b.loose)
    sep = _separation(_outlines(a, ta), _outlines(b, tb), shift)
    return float(sep.min()) - (da * _sweep(a) + db * _sweep(b))


def finger_gap(target: Placed, other: Placed, top: float = 0.0) -> float:
    """The least gap between ``other`` and the open fingers lowered around ``target`` as the primitives grip it,
    wherever the jitter shifts and turns the two (negative: a finger can come down on it)."""
    (tt, dt), (to, do) = _fine(target.spread), _fine(other.spread)
    shift = JITTER * (target.loose + other.loose)
    part = type("Part", (), {"size": (*target.size, 0.02)})
    closing = np.array([grip(part, float(t), top) for t in tt]) + math.pi / 2  # yaw 0 closes the fingers along y
    middles = _outlines(target, tt)[0]
    direction = np.stack([np.cos(closing), np.sin(closing)], -1)
    finger = Placed("finger", (2 * FINGER_HALF[0], 2 * FINGER_HALF[1]), (0.0, 0.0))
    _, axes, halves = _outlines(finger, closing)
    others = _outlines(other, to)
    worst = min(
        float(_separation((middles + k * FINGER_REACH * direction, axes, halves), others, shift).min()) for k in (-1, 1)
    )
    reach = FINGER_REACH + math.hypot(*FINGER_HALF)  # the farthest point of a finger from the grip's centre
    return worst - (dt * (reach + math.hypot(*target.offset)) + do * _sweep(other))


def corners(xy: Sequence[float]) -> Iterator[tuple[float, float]]:
    """``xy`` and the eight points the jitter can shift it to at most."""
    for dx, dy in itertools.product((-JITTER, 0.0, JITTER), repeat=2):
        yield float(xy[0] + dx), float(xy[1] + dy)


def layouts(xy: Sequence[float], spread: float, offset: Sequence[float] = (0.0, 0.0)):
    """``(centre, turn)`` of a part at every corner of its jitter square and every turn of its range."""
    for corner in corners(xy):
        for turn in turns(spread):
            yield centre(corner, turn, offset), turn


def located(obj, xy: Sequence[float], top: float, turn: float = 0.0) -> Located:
    """``obj`` lying on the table at ``xy``, turned ``turn``, as perception has it: its world-aligned box."""
    return Located(pos=np.array([*xy[:2], top + obj.size[2] / 2]), size=np.array([*turned(obj, turn), obj.size[2]]))


def footprint(obj, turn: float = 0.0) -> Footprint:
    """``obj``'s outline turned ``turn``, as the oracle reads it: its task file's box, that turn from its axes."""
    return Footprint(yaw=turn, size=np.array(obj.size[:2]))


def grip(obj, turn: float = 0.0, top: float = 0.0) -> float | None:
    """The grip the primitives choose for ``obj`` turned ``turn``."""
    return motion.grip_yaw(located(obj, (0.0, 0.0), top, turn), footprint(obj, turn))


@dataclass(frozen=True)
class Move:
    """A part picked and placed as ``Skills`` does it: the ``arm``, the wrist's turn while it carries and the part's
    box then (``yaw``, ``size``), and the carry at the carry height from the pick (``path[0]``), on its way in
    (:func:`cap.motion.entry`), to the release point (``path[-1]``, None when the arm cannot reach into the target)."""

    arm: str | None
    yaw: float = 0.0
    size: np.ndarray | None = None
    path: tuple[tuple[float, float] | None, ...] = ()

    @property
    def drop(self) -> tuple[float, float] | None:
        return self.path[-1] if self.path else None

    @property
    def half_y(self) -> float:
        """How far the part and the fingers closed on it reach either side of the TCP along y while it is carried:
        fingers closed along y add a finger's thickness on each side, fingers closed along x are as wide as the part
        or a finger."""
        if abs(math.cos(self.yaw)) >= abs(math.sin(self.yaw)):  # yaw 0: the fingers close along y
            return float(self.size[1]) / 2 + 2 * FINGER_HALF[0]
        return max(float(self.size[1]) / 2, FINGER_HALF[1])

    def crosses(self, box_xy, box_half) -> bool:
        """Whether the carried part passes over the box (centre ``box_xy``, half extents ``box_half``) on its way."""
        reach = np.asarray(box_half) + self.half_y
        for a, b in itertools.pairwise(self.path):
            for s in np.linspace(0.0, 1.0, 51):
                at = np.asarray(a) + s * (np.asarray(b) - np.asarray(a))
                if np.all(np.abs(at - np.asarray(box_xy)) < reach):
                    return True
        return False


def pick_and_drop(obj, xy: Sequence[float], target: Located, top: float, turn: float = 0.0, inside=()) -> Move:
    """``obj`` turned ``turn`` picked at ``xy`` and placed on ``target`` (with the objects ``inside`` it), as
    ``Skills`` does it. Its ``arm`` is None when no arm reaches the pick, and its ``drop`` when that arm cannot reach
    into the target."""
    part, outline = located(obj, xy, top, turn), footprint(obj, turn)
    yaw = motion.grip_yaw(part, outline)
    travel = top + motion.TRAVEL_HEIGHT
    arm = motion.choose_arm(BASES, [(xy[0], xy[1], travel), (xy[0], xy[1], motion.grasp_z(part))], yaw)
    if arm is None:
        return Move(None)
    wrist = motion.wrist_yaw(yaw, BASES[arm], xy)
    carry = motion.carry_yaw(wrist, BASES[arm])
    size = motion.carried_size(part, outline, carry - wrist)
    hang = motion.grasp_z(part) - part.bottom
    start = (float(xy[0]), float(xy[1]))
    drop = motion.drop_point(target, size, carry, hang, BASES[arm], top, travel, inside, start)
    if drop is None:
        return Move(arm, carry, size, (start, None))
    point = drop[0][:2]
    way = motion.entry(target, size, point, start) if motion.is_container(target, size) else []
    return Move(arm, carry, size, (start, *way, point))


def base_clearance(xy: Sequence[float]) -> float:
    """How near the part's centre comes to an arm's base (its centre), wherever the jitter shifts it."""
    return min(
        float(np.hypot(max(abs(xy[0] - b[0]) - JITTER, 0.0), max(abs(xy[1] - b[1]) - JITTER, 0.0)))
        for b in BASES.values()
    )


def box_located(xy, box_half, height: float, top: float) -> Located:
    """A box as perception has it: its footprint and its height."""
    return Located(pos=np.array([*xy, top + height / 2]), size=np.array([2 * box_half[0], 2 * box_half[1], height]))


def dry_skills(task, seed: int) -> Skills:
    """The primitives on a dry layout of ``task`` (a loaded task file): its objects shifted and turned as the reset of
    ``seed`` would (``cap.dryrun``), the oracle's perception of them as the ``cap`` policy wires it, and a robot that
    goes where it is told and holds what it closes on."""
    objects = {o.name: (o.pos[:2], o.size, o.yaw) for o in task.objects}
    world = dryrun.DryWorld(objects, task.table_top, seed, jitter.ranges(task))
    return Skills(oracle_perception(task, world.states), world, task.table_top)


@pytest.fixture
def layout():
    """This module: the layout checks, and the primitives on a dry layout."""
    return sys.modules[__name__]

"""The predefined functions a generated program may call. Their docstrings are the API section of the prompt.

``locate(name)``, ``objects(kind)``, ``pick(name)``, ``place(target)``, ``move(name, dx, dy)`` and
``is_inside(name, container)``, bound to one trial's perception and robot by :class:`Skills`. A program names
objects. The grip, the arm, the heights and the release point are decided in :mod:`phd_cap.cap.motion`.

World frame: x forward (away from the robot), y left, z up, metres. "To the right" is -y and "farther" is +x.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import wraps
from typing import Any, Protocol

import numpy as np
from yam_arena.constants import READY
from yam_arena.demo import Waypoint

from phd_cap.cap import motion
from phd_cap.cap.perception import Audited, Located, Looking, Oriented, Perception, Tracking, UnknownObject

TRACE_LIMIT = 1000
# is_inside wants an object's centre this far inside the container's walls (m), as the task files score a part in its
# box (their INSIDE_MARGIN). The prompt's docstring says less, and stays as the programs were generated from it.
INSIDE_MARGIN = 0.012
NEAR_CONTAINER = 0.05  # m: is_inside looks with a wrist camera at an object this near a container's footprint, or in it
SEARCH_LOOKS = 6  # a name the cameras do not find is looked for at most at this many unnamed objects
ON_BASE = 0.06  # m: an unnamed object this near an arm's base is the robot (its base plate), never a part
# m: a look that measures the object farther than this from where the arm looked saw another one (a pilot's look at a
# spark plug measured the orange fuse, 50 cm away, and sent the arm out of its reach): the grip keeps the measure
# from before the look
LOOK_SHIFT = 0.05


@dataclass(frozen=True)
class Result:
    """What a motion did: ``ok`` (true when it worked, and so is the result in an ``if``) and ``reason`` (why not;
    ``pick`` and ``place`` list theirs)."""

    ok: bool
    reason: str

    def __bool__(self) -> bool:
        return self.ok


class Body(Protocol):
    """The robot as the primitives see it."""

    bases: Mapping[str, Sequence[float]]  # each arm's base, world frame

    def play(self, arm: str, waypoints: Sequence[Waypoint]) -> None:
        """Move the arm through the waypoints, from where it is, and return when they are done."""
        ...

    def grip(self, arm: str) -> float:
        """The arm's fingers' opening, measured: 0 closed, 1 open."""
        ...

    def pose(self, arm: str, joints: Sequence[float], duration: float) -> None:
        """Move the arm to these joint angles (rad) in joint space, and return when it is there. Only a perception
        that sees with the cameras has CaP call it (to fold the arms out of the top camera's view)."""
        ...


@dataclass(frozen=True)
class Held:
    name: str  # as the program called it
    arm: str
    yaw: float  # the wrist's turn while it carries (motion.carry_yaw)
    hang: float  # the TCP's height above the held object's base
    size: np.ndarray  # its world-aligned box as it is carried
    at: tuple[float, float]  # where it was picked up (x, y)


class Skills:
    """One trial's primitives. ``table_top`` is the table's height (m). Every call is recorded in ``trace``."""

    # What a program may call, and the prompt shows.
    PRIMITIVES = ("locate", "objects", "pick", "place", "move", "is_inside")

    def __init__(self, perception: Perception, body: Body, table_top: float) -> None:
        self.perception = perception
        self.body = body
        self.table_top = table_top
        self.travel_z = table_top + motion.TRAVEL_HEIGHT
        self.held: Held | None = None
        # The arms that have moved since they last stood clear, each with where it last went (both start at rest).
        self.away: dict[str, Sequence[float]] = {}
        self.yaw: dict[str, float] = {}  # each arm's last turn of the wrist (0 at rest)
        self.over: set[str] = set()  # the arms that let go over a container and have not left it since
        self.trace: list[dict[str, Any]] = []  # the calls, up to TRACE_LIMIT: a program that polls never moves
        self.dropped = 0  # calls past the limit
        self.placed: list[str] = []  # the objects let go at a target, as the program called them, so the next place
        # into a container lets go clear of those inside it
        self.folded: set[str] = set()  # the arms folded out of the top camera's view (a perception that looks only)
        self.searched: dict[str, list[np.ndarray]] = {}  # each name looked for close by, and where
        self.lost: set[str] = set()  # the names looked for at every candidate and not found

    # -- what a program calls --------------------------------------------------------------------------------

    def locate(self, name: str) -> Located:
        """Where the object called ``name`` is, measured now: ``.pos`` is its centre (x, y, z) and ``.size`` its
        bounding box (dx, dy, dz), both in metres, as arrays. Raises an error if there is no such object."""
        return self._find(name)

    def objects(self, kind: str) -> list[str]:
        """The names of the objects in the scene that are a ``kind`` (``objects("marker")`` lists every marker), each
        one a name that ``locate``, ``pick``, ``place`` and ``is_inside`` accept. An empty list if there is none."""
        self._clear_view()
        return self.perception.objects(kind)

    def pick(self, name: str) -> Result:
        """Pick up the object called ``name`` and lift it. The robot chooses the arm and the grip.

        Returns ``Result(ok, reason)``. ``reason`` is "done" (it is held), "holding" (the hand is already full),
        "too_wide" (it does not fit between the open fingers), "unreachable" (no arm reaches it, nothing moved) or
        "empty_grasp" (the fingers closed on nothing, or it slipped out in the lift)."""
        if self.held is not None:
            return Result(False, "holding")
        self._clear_view()
        obj = self._find(name)
        footprint = self.perception.footprint(name) if isinstance(self.perception, Oriented) else None
        yaw = motion.grip_yaw(obj, footprint)
        if yaw is None:
            return Result(False, "too_wide")
        x, y, _ = (float(v) for v in obj.pos)
        arm = motion.choose_arm(self.body.bases, [(x, y, self.travel_z), (x, y, motion.grasp_z(obj))], yaw)
        if arm is None:
            return Result(False, "unreachable")
        wrist = motion.wrist_yaw(yaw, self.body.bases[arm], (x, y))
        self._stand_clear(but=arm)
        if arm in self.over:  # out over the container's front wall first, not through a side wall
            self._play(arm, [motion.back_out(self.away[arm], self.travel_z)])
        self.over.discard(arm)
        seen = self.perception.locate(name) if self._look(arm, name, (x, y), wrist) else None
        if seen is not None and np.linalg.norm(seen.pos[:2] - (x, y)) <= LOOK_SHIFT:
            obj = seen  # measured again from close by: the grip follows what it saw (farther, it saw another object)
            footprint = self.perception.footprint(name) if isinstance(self.perception, Oriented) else None
            yaw = motion.grip_yaw(obj, footprint)
            x, y, _ = (float(v) for v in obj.pos)
            if yaw is None:
                return Result(False, "too_wide")
            if motion.choose_arm({arm: self.body.bases[arm]}, [(x, y, motion.grasp_z(obj))], yaw) is None:
                return Result(False, "unreachable")
            wrist = motion.wrist_yaw(yaw, self.body.bases[arm], (x, y))
        carry = motion.carry_yaw(wrist, self.body.bases[arm])
        self._play(arm, motion.grab(obj, wrist, self.travel_z))
        if self.body.grip(arm) < motion.EMPTY_GRIP:
            self._play(arm, motion.back_off(obj, wrist, self.travel_z))
            return Result(False, "empty_grasp")
        self._play(arm, motion.lift(obj, wrist, self.travel_z, carry))
        if self.body.grip(arm) < motion.EMPTY_GRIP:
            return Result(False, "empty_grasp")
        size = motion.carried_size(obj, footprint, carry - wrist)
        self.held = Held(name, arm, carry, motion.grasp_z(obj) - obj.bottom, size, (x, y))
        return Result(True, "done")

    def place(self, target: str | Sequence[float]) -> Result:
        """Carry what is held to ``target`` and let it go. ``target`` is an object's name (a container takes it
        inside, anything else takes it on top) or a position ``(x, y)`` on the table.

        Returns ``Result(ok, reason)``. ``reason`` is "done" (let go at the target, which says nothing about
        whether the task is done), "not_holding" (nothing is held), "unreachable" (the arm that picked cannot
        reach it, nothing moved) or "dropped" (it was lost on the way)."""
        held = self.held
        if held is None:
            return Result(False, "not_holding")
        self._clear_view()
        where = self.perception.locate(target) if isinstance(target, str) else (float(target[0]), float(target[1]))
        inside = self._inside(where, but=held.name) if isinstance(where, Located) else []
        start = self.away.get(held.arm, self.body.bases[held.arm])  # where the hand is: over the object it lifted
        base = self.body.bases[held.arm]
        drop = motion.drop_point(
            where, held.size, held.yaw, held.hang, base, self.table_top, self.travel_z, inside, start
        )
        if drop is None:
            if isinstance(self.perception, Looking):
                self._put_back(held)
            return Result(False, "unreachable")
        point, travel_z = drop
        container = isinstance(where, Located) and motion.is_container(where, held.size)
        way = motion.entry(where, held.size, point, start) if container else []
        if not self._let_go(held, point, travel_z, way):
            return Result(False, "dropped")
        if container:
            self.over.add(held.arm)
        self.placed.append(held.name)
        return Result(True, "done")

    def move(self, name: str, dx: float, dy: float) -> Result:
        """Move the object called ``name`` by ``dx`` (forward) and ``dy`` (left) metres on the table: a pick, then
        a place at the shifted position. Returns the first ``Result`` that is not ok, else the place's."""
        start = self._find(name)
        picked = self.pick(name)
        if not picked.ok:
            return picked
        return self.place((float(start.pos[0]) + dx, float(start.pos[1]) + dy))

    def is_inside(self, name: str, container: str) -> bool:
        """Whether the object called ``name`` is inside the one called ``container``: its centre is over the
        container's footprint and below its top."""
        over = sorted(self.over)
        if isinstance(self.perception, Looking) and over:  # the arm that let go there sees into it from where it is
            self.perception.look(name, over[0])
            return self._inside_now(name, container)
        self._clear_view()
        obj, box = self._find(name), self.perception.locate(container)
        if isinstance(self.perception, Looking) and np.all(
            np.abs(obj.pos[:2] - box.pos[:2]) < box.size[:2] / 2 + NEAR_CONTAINER
        ):  # in it, or near: a wrist camera looks before the answer
            arm = min(self.body.bases, key=lambda a: abs(self.body.bases[a][1] - float(obj.pos[1])))
            self._look(arm, name, (float(obj.pos[0]), float(obj.pos[1])), 0.0)
        return self._inside_now(name, container)

    def _inside_now(self, name: str, container: str) -> bool:
        """``is_inside`` from perception as it has the two now."""
        obj, box = self._find(name), self.perception.locate(container)
        room = box.size[:2] / 2 - INSIDE_MARGIN
        return bool(np.all(np.abs(obj.pos[:2] - box.pos[:2]) < room) and obj.pos[2] < box.top)

    # -- inside the primitives -------------------------------------------------------------------------------

    def _let_go(self, held: Held, point: Sequence[float], travel_z: float, way: Sequence[Sequence[float]]) -> bool:
        """Carry what ``held`` is (by ``way``) over ``point`` and let it go there. False if it was lost on the way.
        Either way the hand holds nothing after."""
        self._play(held.arm, motion.carry(point, travel_z, held.yaw, way))
        self.held = None
        if self.body.grip(held.arm) < motion.EMPTY_GRIP:
            return False
        self._play(held.arm, motion.release(point, travel_z, held.yaw))
        if isinstance(self.perception, Tracking):  # where it went: the TCP's release point, less the hang
            bottom = float(point[2]) - held.hang
            centre = np.array([float(point[0]), float(point[1]), bottom + float(held.size[2]) / 2])
            self.perception.moved(held.name, Located(centre, np.asarray(held.size, dtype=float)))
        return True

    def _put_back(self, held: Held) -> None:
        """Set what ``held`` is down where it was picked up, so the hand is free for the next pick. With the cameras, a
        place out of the holding arm's reach comes from an object taken for another (the orange fuse called a battery,
        picked by the arm that cannot reach the batteries' box), and a hand kept full refused every pick after it in a
        pilot. The vision prompt says so. The oracle's place keeps holding, as the docstring its programs were generated
        from says. The arm reached the spot to pick there, so it reaches it to put back: if not, it keeps holding."""
        base = self.body.bases[held.arm]
        start = self.away.get(held.arm, base)
        drop = motion.drop_point(
            held.at, held.size, held.yaw, held.hang, base, self.table_top, self.travel_z, (), start
        )
        if drop is not None:
            self._let_go(held, drop[0], drop[1], [])

    def _inside(self, box: Located, but: str) -> list[Located]:
        """The objects let go so far (but ``but``) that are over ``box``'s footprint and below its top now, as
        perception measures them."""
        out = []
        for name in dict.fromkeys(self.placed):
            if name == but:
                continue
            try:
                obj = self.perception.locate(name)
            except UnknownObject:
                continue
            if np.all(np.abs(obj.pos[:2] - box.pos[:2]) < box.size[:2] / 2) and obj.pos[2] < box.top:
                out.append(obj)
        return out

    def _find(self, name: str) -> Located:
        """The object called ``name`` as perception has it. With a perception that looks, one it does not find is
        looked for with a wrist camera at each object with no name yet, nearest the robot first, until it is found."""
        try:
            return self.perception.locate(name)
        except UnknownObject:
            if not isinstance(self.perception, Looking) or name in self.lost:
                raise
        looked = self.searched.setdefault(name, [])
        bases = [np.asarray(base[:2], dtype=float) for base in self.body.bases.values()]
        fresh = [
            xy
            for xy in self.perception.candidates()
            if all(np.linalg.norm(xy - at) > 0.03 for at in looked)
            and all(np.linalg.norm(xy - base) > ON_BASE for base in bases)
        ]
        for xy in fresh[: max(0, SEARCH_LOOKS - len(looked))]:
            looked.append(np.asarray(xy, dtype=float))
            arm = min(self.body.bases, key=lambda a: abs(self.body.bases[a][1] - float(xy[1])))
            self._stand_clear(but=arm)
            if arm in self.over:
                self._play(arm, [motion.back_out(self.away[arm], self.travel_z)])
            self.over.discard(arm)
            if self._look(arm, name, xy, 0.0):
                try:
                    return self.perception.locate(name)
                except UnknownObject:
                    continue
        self.lost.add(name)  # every candidate looked at: asking again would only look again
        raise UnknownObject(f"no object called {name!r} in the cameras, also from close by")

    def _look(self, arm: str, phrase: str, xy: Sequence[float], yaw: float) -> bool:
        """With a perception that looks, move ``arm``'s wrist camera over ``xy`` and have it look at ``phrase``.
        False (and nothing moved) when the perception does not look or the arm cannot reach the look."""
        if not isinstance(self.perception, Looking):
            return False
        for height in (motion.LOOK_HEIGHT, motion.TRAVEL_HEIGHT):  # lower reaches farther, and sees less
            waypoints = motion.look(float(xy[0]), float(xy[1]), self.table_top, yaw, height)
            if motion.reaches(self.body.bases[arm], waypoints[0].pos, yaw):
                self.perception.keep_view()  # before the arm moves over the object and hides it from the top camera
                self._unfold(arm)  # not _play: the view kept stands until the arm moves on from the look
                self.away[arm] = self._turn_and_play(arm, self.away.get(arm), waypoints)
                self.perception.look(phrase, arm)
                return True
        return False

    def _clear_view(self) -> None:
        """With a perception that looks, fold every arm that holds nothing out of the top camera's view, so it
        measures the table with no arm over it: by the ready pose (in joint space), straight up over its base."""
        if not isinstance(self.perception, Looking):
            return
        holding = self.held.arm if self.held is not None else None
        for arm in sorted(set(self.body.bases) - self.folded - {holding}):
            if arm in self.over:  # out over the container's front wall first, as before any move
                self._play(arm, [motion.back_out(self.away[arm], self.travel_z)])
            self._moves()
            self.body.pose(arm, READY, motion.FOLD_S)
            self.body.pose(arm, motion.FOLDED, motion.FOLD_S)
            self.folded.add(arm)
            self.away.pop(arm, None)
            self.over.discard(arm)
            self.yaw[arm] = 0.0

    def _unfold(self, arm: str) -> None:
        """An arm folded out of the way back to the ready pose, where its motions start."""
        if arm in self.folded:
            self.body.pose(arm, READY, motion.FOLD_S)
            self.folded.discard(arm)

    def _stand_clear(self, but: str) -> None:
        """Send every arm but ``but`` that has moved back over its own side, out of the way: an arm stays where it
        let go, over the container, and the other arm reaching into that container would hit it. An arm that alone
        does all the work never stands clear."""
        for arm in sorted(set(self.away) - {but}):
            at = self.away.pop(arm)
            self._moves()
            self._turn_and_play(arm, at, motion.stand_clear(self.body.bases[arm], at, self.travel_z))
            self.over.discard(arm)

    def _play(self, arm: str, waypoints: Sequence[Waypoint]) -> None:
        self._moves()
        self._unfold(arm)
        self.away[arm] = self._turn_and_play(arm, self.away.get(arm), waypoints)

    def _moves(self) -> None:
        """An arm is about to move: with a perception that looks, the view kept for the last look stands in for the
        top camera's no longer. Every motion but a look's own says so (``_look`` plays its own)."""
        if isinstance(self.perception, Looking):
            self.perception.drop_view()

    def _turn_and_play(self, arm: str, at: Sequence[float] | None, waypoints: Sequence[Waypoint]) -> Sequence[float]:
        """Play ``waypoints`` from ``at`` (where the arm is, None at rest), long turns of the wrist in steps. Returns
        where the arm ends."""
        steps = motion.unwind(at, self.yaw.get(arm, 0.0), waypoints)
        self.body.play(arm, steps)
        self.yaw[arm] = steps[-1].yaw
        return steps[-1].pos

    # -- what the sandbox gets -------------------------------------------------------------------------------

    def api(self) -> dict[str, Callable[..., Any]]:
        """The functions a program may call, each recording its call and what it returned. With an
        :class:`~phd_cap.cap.perception.Audited` perception, a call's record also keeps, under ``seen``, the answers
        perception gave while it ran, each checked against the exact state, for the trial's log."""
        return {name: self._traced(getattr(self, name)) for name in self.PRIMITIVES}

    def _traced(self, fn: Callable[..., Any]) -> Callable[..., Any]:
        @wraps(fn)
        def call(*args: Any, **kwargs: Any) -> Any:
            entry: dict[str, Any] = {"call": fn.__name__, "args": [_plain(a) for a in args]}
            if kwargs:
                entry["kwargs"] = {k: _plain(v) for k, v in kwargs.items()}
            if len(self.trace) < TRACE_LIMIT:
                self.trace.append(entry)
            else:
                self.dropped += 1
            try:
                out = fn(*args, **kwargs)
            except Exception as error:
                entry["error"] = f"{type(error).__name__}: {error}"
                raise
            finally:  # also when it raised: the answer that raised is the one the log needs
                if isinstance(self.perception, Audited) and (seen := self.perception.audit()):
                    entry["seen"] = seen
            entry["result"] = _plain(out)
            return out

        return call


def _plain(value: Any) -> Any:
    """A JSON-friendly copy of an argument or a result, for the trace."""
    if isinstance(value, Result):
        return {"ok": value.ok, "reason": value.reason}
    if isinstance(value, Located):
        return {"pos": [round(float(v), 4) for v in value.pos], "size": [round(float(v), 4) for v in value.size]}
    if isinstance(value, np.ndarray | list | tuple):
        return [_plain(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value if isinstance(value, bool | int | float | str | None) else repr(value)

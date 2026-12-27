"""A dry run of a generated program on simulated layouts, before any batch spends instance time on it.

The program runs against the real primitives (so their docstrings, results and reach checks are the ones a trial
sees) on a stand-in world with no physics: an object the fingers close on is carried (turning with the wrist), and let
go where the arm lets go. Every layout moves every object a few centimetres, the fixed ones too, so a program that
writes coordinates instead of reading them places somewhere else in each layout, and is told so. It is refused for:

- crashing (an unknown object name included), or never moving anything,
- calling more than :data:`MAX_CALLS` primitives (a loop that never ends), or running longer than
  :data:`TIME_LIMIT` seconds (a loop that calls nothing),
- placing at the same ``(x, y)`` in every layout.

It does not judge whether the task is done: that is for the batch to measure.
"""

from __future__ import annotations

import signal
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from yam_arena import station
from yam_arena.demo import Waypoint
from yam_arena.task_file import ObjectState

from phd_cap.cap import sandbox
from phd_cap.cap.perception import Perception
from phd_cap.cap.primitives import Skills

MAX_CALLS = 200
TIME_LIMIT = 10  # s: one layout, a program that calls no primitive in a loop included
SPREAD = 0.04  # m: each object moves up to this far in x and y in every layout but the first
GRASP_RADIUS = 0.03  # m: the fingers close on an object whose centre is this near the grasp point
LAYOUTS = 3

# name -> ((x, y), (dx, dy, dz)) or ((x, y), (dx, dy, dz), yaw): the box along the world's axes at that spawn yaw
Objects = Mapping[str, tuple[Sequence[float], Sequence[float]] | tuple[Sequence[float], Sequence[float], float]]
PerceptionFactory = Callable[[Callable[[], Mapping[str, ObjectState]]], Perception]


class TooManyCalls(BaseException):
    """Not an ``Exception``: the program's own ``except`` must not swallow it."""


class TooSlow(BaseException):
    """The time limit: also not an ``Exception``."""


def _quat_z(yaw: float) -> np.ndarray:
    return np.array([0.0, 0.0, np.sin(yaw / 2), np.cos(yaw / 2)])


class DryWorld:
    """Objects on a table that the arms move by waypoints: the robot and the world of one layout. ``turns`` gives
    some objects a turn about the vertical of up to that many radians either way in every layout but the first."""

    bases = station.BASES

    def __init__(self, objects: Objects, table_top: float, seed: int, turns: Mapping[str, float] | None = None) -> None:
        rng = np.random.default_rng(seed)
        turn_rng = np.random.default_rng([seed, 1])  # its own stream: the shifts stay as they were without turns
        self.table_top = table_top
        self.size = {name: np.array(spec[1], dtype=float) for name, spec in objects.items()}
        self.spawn_yaw = {name: float(spec[2]) if len(spec) > 2 else 0.0 for name, spec in objects.items()}
        self.turn = dict.fromkeys(objects, 0.0)  # each object's turn since it spawned
        self.pos = {}
        for name, spec in objects.items():
            x, y = np.array(spec[0], dtype=float) + (rng.uniform(-SPREAD, SPREAD, 2) if seed else 0.0)
            self.pos[name] = np.array([x, y, table_top + self.size[name][2] / 2])
            u = turn_rng.uniform(-1.0, 1.0)
            if seed and turns:
                self.turn[name] = u * float(turns.get(name, 0.0))
        self.held: dict[str, str | None] = dict.fromkeys(self.bases)
        self.hang = dict.fromkeys(self.bases, 0.0)  # how far above the held object's base the hand holds it
        self.grip_turn = dict.fromkeys(self.bases, 0.0)  # the held object's turn less the wrist's, while held

    def extent(self, name: str) -> np.ndarray:
        """The object's world-aligned box as it is turned now."""
        c, s = abs(np.cos(self.turn[name])), abs(np.sin(self.turn[name]))
        dx, dy, dz = self.size[name]
        return np.array([c * dx + s * dy, s * dx + c * dy, dz])

    def states(self) -> dict[str, ObjectState]:
        zero = np.zeros(3)
        out = {}
        for name, pos in self.pos.items():
            half = self.extent(name) / 2
            quat = _quat_z(self.spawn_yaw[name] + self.turn[name])
            out[name] = ObjectState(pos.copy(), quat, zero, zero, pos - half, pos + half)
        return out

    def play(self, arm: str, waypoints: Sequence[Waypoint]) -> None:
        for waypoint in waypoints:
            x, y, z = waypoint.pos
            held = self.held[arm]
            if waypoint.label == "close" and held is None:
                near = [
                    (distance, name)
                    for name, p in self.pos.items()
                    if name not in self.held.values()
                    and (distance := float(np.hypot(*(p[:2] - (x, y))))) <= GRASP_RADIUS
                ]
                self.held[arm] = min(near)[1] if near else None
                if near:
                    name = self.held[arm]
                    self.hang[arm] = z - (self.pos[name][2] - self.size[name][2] / 2)
                    self.grip_turn[arm] = self.turn[name] - waypoint.yaw
            elif waypoint.label in ("lift", "carry") and held is not None:
                self.pos[held][:2] = (x, y)
                self.turn[held] = self.grip_turn[arm] + waypoint.yaw
            elif waypoint.label == "release" and held is not None:
                self.pos[held] = np.array([x, y, z - self.hang[arm] + self.size[held][2] / 2])
                self.turn[held] = self.grip_turn[arm] + waypoint.yaw
                self.held[arm] = None

    def grip(self, arm: str) -> float:
        return 0.3 if self.held[arm] is not None else 0.0  # closed on nothing, as the real fingers do


@dataclass
class Report:
    problems: list[str] = field(default_factory=list)
    layouts: int = 0

    @property
    def ok(self) -> bool:
        return not self.problems

    def __str__(self) -> str:
        return "\n".join(self.problems) if self.problems else f"ran on {self.layouts} layouts without a problem"


def _run(source: str, objects: Objects, table_top: float, seed: int, factory: PerceptionFactory):
    world = DryWorld(objects, table_top, seed)
    skills = Skills(factory(world.states), world, table_top)

    def capped(fn: Callable[..., Any]) -> Callable[..., Any]:
        def call(*args: Any, **kwargs: Any) -> Any:
            if len(skills.trace) >= MAX_CALLS:
                raise TooManyCalls
            return fn(*args, **kwargs)

        call.__name__ = fn.__name__
        return call

    api = {name: capped(fn) for name, fn in skills.api().items()}

    def out_of_time(*_: Any) -> None:
        raise TooSlow

    # SIGALRM stops a loop that calls no primitive, which the call count cannot see. Main thread only.
    timed = hasattr(signal, "setitimer") and threading.current_thread() is threading.main_thread()
    if timed:
        previous = signal.signal(signal.SIGALRM, out_of_time) or signal.SIG_DFL
        signal.setitimer(signal.ITIMER_REAL, TIME_LIMIT)
    try:
        outcome = sandbox.run(source, api)
    except TooManyCalls:
        outcome = sandbox.Outcome("error", f"more than {MAX_CALLS} primitive calls: a loop that never ends?")
    except TooSlow:
        outcome = sandbox.Outcome("error", f"more than {TIME_LIMIT} s without finishing: a loop that never ends?")
    finally:
        if timed:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, previous)
    return outcome, skills.trace


def dry_run(
    source: str, objects: Objects, table_top: float, factory: PerceptionFactory, layouts: int = LAYOUTS
) -> Report:
    """Run ``source`` on ``layouts`` layouts of ``objects`` (the first as given, the others moved), each seen through
    the perception ``factory`` builds from a function returning the world's object states."""
    report = Report(layouts=layouts)
    places: list[list[list[float]]] = []
    for seed in range(layouts):
        outcome, trace = _run(source, objects, table_top, seed, factory)
        if outcome.status != "finished":
            report.problems.append(f"layout {seed}: {outcome.status}: {outcome.error}")
            if str(outcome.error).startswith("more than"):  # a loop that never ends: the other layouts would wait too
                break
            continue
        if not any(call["call"] in ("pick", "move") and (call.get("result") or {}).get("ok") for call in trace):
            report.problems.append(f"layout {seed}: the program never picked anything up (no pick or move worked)")
        places.append([call["args"][0] for call in trace if call["call"] == "place" and _is_xy(call["args"])])
    if len(places) > 1 and places[0] and all(p == places[0] for p in places):
        report.problems.append(
            f"place() got the same position {places[0][0]} in every layout, although the objects moved: "
            "a position must come from locate(), not from numbers written in the program"
        )
    return report


def _is_xy(args: list[Any]) -> bool:
    return bool(args) and isinstance(args[0], list) and len(args[0]) >= 2

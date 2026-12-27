"""A perception's answers checked against the exact state the oracle reads, for the trial's log: :class:`Audit`.

CaP with the cameras (``vision``) runs with its perception wrapped in an ``Audit`` (``phd_cap.plugins``). Every answer
is passed on as it was given, and recorded with what the object really was: the object nearest the answer in x and y
(among the parts for a part, among the boxes for a box), how far that is, the objects the name can mean, and how far
the answer is from the nearest of those. The program and the primitives never read it: CaP adds it to the call of the
trace that asked (``cap.perception.Audited``), and ``analysis.failures`` reads it to tell a failure perception caused
from one it did not.

What a name can mean, in the task's own words (:class:`~phd_cap.oracle.perception.OraclePerception`): every object of
its kind for a name ``objects(kind)`` gave ("battery 2" can be either battery, even in T5, whose batteries are called
``battery_1`` and ``battery_2``), else the object a phrase names ("orange fuse", "bin"), else every object of a kind
("fuse"). A name the task's words do not resolve ("part 1" in a task with no such kind) can mean nothing in
particular: the analysis then only checks that some part is near the answer.

The records, lengths in metres, rounded to a tenth of a millimetre:

- ``{"locate": name, "pos": [x, y, z], "is": nearest, "away": m, "meant": [...], "off": m or None}``, with
  ``"container": true`` for a box, and ``"put": true`` when the answer is where CaP let the object go (``moved``), so
  remembered, not measured.
- ``{"locate": name, "found": false, "meant": [...]}`` when the answer was ``UnknownObject``.
- ``{"objects": kind, "names": [...], "meant": [...]}``.
- ``{"unchecked": name, "error": ...}`` when the check itself failed: the answer still went to the program as given.

Objects are named by their own names, with spaces ("picking bin"). The wrapper has every optional protocol of
``cap.perception`` and forwards each, so it only wraps a perception that has them all (vision's).

Imports ``cap.perception`` and the oracle's perception, never the simulator: the states come from the oracle.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

import numpy as np

from phd_cap.cap.perception import (
    Footprint,
    Located,
    Looking,
    Oriented,
    Perception,
    PerTrial,
    Tracking,
    UnknownObject,
    normalize,
)
from phd_cap.oracle.perception import OraclePerception

INSTANCE = re.compile(r"^(?P<kind>.+) (?P<n>\d+)$")  # "battery 2": what objects(kind) names an instance
PUT = 0.001  # m: an answer this near where CaP let the object go is that place, not a measure


def _mm(value: float) -> float:
    return round(float(value), 4)


class Audit:
    """``perception``, its answers recorded with the truth ``truth`` reads (an oracle without noise)."""

    def __init__(self, perception: Perception, truth: OraclePerception) -> None:
        missing = [p.__name__ for p in (Oriented, Looking, Tracking, PerTrial) if not isinstance(perception, p)]
        if missing:
            raise TypeError(f"an Audit forwards every protocol, and {type(perception).__name__} lacks {missing}")
        if truth.noise:
            raise ValueError("the truth is the exact state: an oracle without noise")
        self.perception, self.truth = perception, truth
        self._records: list[dict[str, Any]] = []
        self._put: dict[str, np.ndarray] = {}  # by normalized name: where CaP let each object go (x, y)
        self._kinds: dict[str, str] = {}  # by normalized name: the kind of each name objects(kind) gave

    # -- cap.perception.Audited ------------------------------------------------------------------------------------

    def audit(self) -> list[dict[str, Any]]:
        out, self._records = self._records, []
        return out

    # -- cap.perception.Perception ---------------------------------------------------------------------------------

    def locate(self, name: str) -> Located:
        try:
            found = self.perception.locate(name)
        except UnknownObject:
            self._record(name, lambda: {"locate": name, "found": False, "meant": self._readable(self._meant(name))})
            raise
        self._record(name, lambda: self._check(name, found))
        return found

    def objects(self, kind: str) -> list[str]:
        names = self.perception.objects(kind)
        self._kinds.update((normalize(name), kind) for name in names)
        self._record(kind, lambda: {"objects": kind, "names": list(names), "meant": list(self.truth.objects(kind))})
        return names

    # -- the protocols it forwards ---------------------------------------------------------------------------------

    def footprint(self, name: str) -> Footprint | None:
        return self.perception.footprint(name)

    def keep_view(self) -> None:
        self.perception.keep_view()

    def drop_view(self) -> None:
        self.perception.drop_view()

    def look(self, phrase: str, arm: str) -> None:
        self.perception.look(phrase, arm)

    def candidates(self) -> list[np.ndarray]:
        return self.perception.candidates()

    def moved(self, name: str, at: Located) -> None:
        self._put[normalize(name)] = np.asarray(at.pos[:2], dtype=float).copy()
        self.perception.moved(name, at)

    def start_trial(self, trial: int) -> None:
        self._records, self._put, self._kinds = [], {}, {}
        self.perception.start_trial(trial)

    # -- inside ----------------------------------------------------------------------------------------------------

    def _record(self, asked: str, record: Callable[[], dict[str, Any]]) -> None:
        """Keep ``record()``, or, if the check itself fails, that it did: the check must never change a trial."""
        try:
            self._records.append(record())
        except Exception as error:  # any failure of the check, never the perception's: it raised before
            self._records.append({"unchecked": asked, "error": f"{type(error).__name__}: {error}"})

    def _meant(self, name: str) -> list[str]:
        """The own names of the objects ``name`` can mean: every one of its kind for a name ``objects`` gave, else the
        one a phrase names, else every one of its kind."""
        kind = self._kinds.get(normalize(name))
        if kind is None:
            key = self.truth.name_of(name)
            if key is not None:
                return [key]
            instance = INSTANCE.match(normalize(name))
            kind = instance["kind"] if instance else name
        return [k for k in map(self.truth.name_of, self.truth.objects(kind)) if k is not None]

    @staticmethod
    def _readable(keys: list[str]) -> list[str]:
        return [normalize(key) for key in keys]

    def _check(self, name: str, found: Located) -> dict[str, Any]:
        """The record of an answer: which object is nearest it, and how far it is from what the name means."""
        meant = self._meant(name)
        container = bool(meant) and all(key in self.truth.fixed for key in meant)
        xy = np.asarray(found.pos[:2], dtype=float)
        away = {key: float(np.linalg.norm(self.truth.locate(key).pos[:2] - xy)) for key in self.truth.names}
        pool = [key for key in self.truth.names if (key in self.truth.fixed) == container] or list(self.truth.names)
        nearest = min(pool, key=away.__getitem__)
        record: dict[str, Any] = {
            "locate": name,
            "pos": [_mm(v) for v in found.pos],
            "is": normalize(nearest),
            "away": _mm(away[nearest]),
            "meant": self._readable(meant),
            "off": _mm(min(away[key] for key in meant)) if meant else None,
        }
        if container:
            record["container"] = True
        put = self._put.get(normalize(name))
        if put is not None and np.linalg.norm(put - xy) < PUT:
            record["put"] = True
        return record

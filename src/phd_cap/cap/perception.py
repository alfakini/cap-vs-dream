"""CaP's only view of the world: where an object is and how big, by the name a program uses for it, and, for a
perception that knows it, how it is turned (:class:`Oriented`, which only ``pick`` reads).

``oracle`` (exact simulator state) and ``vision`` (camera images) implement :class:`Perception`. Standard library and
NumPy only, so importing it loads nothing else of CaP.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np


def normalize(phrase: str) -> str:
    """ "The 9-Volt  battery" -> "9 volt battery": lower case, hyphens and underscores as spaces, no leading article."""
    words = re.sub(r"[\s_-]+", " ", phrase.lower()).strip()
    return re.sub(r"^(the|a|an) ", "", words)


def same_word(word: str, known: str) -> bool:
    """``word`` is ``known`` or its plural ("fuses", "batteries"). Compared from the known side, because a plural
    cannot be undone blindly: "fuses" is "fuse", and "buses" is "bus"."""
    return word in (known, f"{known}s", f"{known}es") or (word.endswith("ies") and word[:-3] + "y" == known)


def is_kind(kind: str, phrase: str) -> bool:
    """Every word of ``kind`` is a word of ``phrase``, or its plural, and ``kind`` has at least one word. A perception
    that answers ``objects(kind)`` from a list of phrases matches with this, so "the fuses" reads the same in each."""
    words, known = normalize(kind).split(), normalize(phrase).split()
    return bool(words) and all(any(same_word(w, k) for k in known) for w in words)


class UnknownObject(LookupError):
    """The program named something perception does not know."""


@dataclass(frozen=True, eq=False)
class Located:
    """An object as perception has it now, in the world frame (x forward, y left, z up, metres)."""

    pos: np.ndarray  # centre of its bounding box
    size: np.ndarray  # edge lengths (x, y, z) of its world-aligned bounding box

    @property
    def top(self) -> float:
        """Height of its highest point."""
        return float(self.pos[2] + self.size[2] / 2)

    @property
    def bottom(self) -> float:
        """Height of its lowest point."""
        return float(self.pos[2] - self.size[2] / 2)


@dataclass(frozen=True, eq=False)
class Footprint:
    """An object's outline seen from above, as it lies now: a rectangle with edges ``size`` (along its own x, then
    its own y, metres), its own x turned ``yaw`` about the vertical from the world's x (rad). Inside CaP only: the
    prompt never shows it."""

    yaw: float
    size: np.ndarray  # (2,)


class Perception(Protocol):
    def locate(self, name: str) -> Located:
        """The object a program calls ``name`` ("9-volt battery"), measured now. Raises :class:`UnknownObject`."""
        ...

    def objects(self, kind: str) -> list[str]:
        """The names of the objects that are a ``kind`` ("marker": every marker), each one a name ``locate`` accepts.
        Empty when there is none. The program learns which objects exist only by asking."""
        ...


@runtime_checkable
class Oriented(Protocol):
    """A perception that also knows how an object is turned (the oracle, from the simulator's orientation). ``pick``
    then grips across the object's narrow side at its yaw. A perception without this method is gripped by its
    world-aligned box (``cap.motion.grip_yaw``)."""

    def footprint(self, name: str) -> Footprint | None:
        """The outline of the object called ``name`` as it lies now, or None when it is not known (the object lies
        tilted, or its shape is not a box)."""
        ...


@runtime_checkable
class Looking(Protocol):
    """A perception that can measure again from a wrist camera (vision). CaP turns an arm's wrist camera to the scene
    (above an object before it grasps it, over a container, over its half of the table) and then calls ``look``. A
    perception without this method is never looked with: the oracle needs no second view."""

    def keep_view(self) -> None:
        """An arm is about to move out over the table to look: keep the cameras' view as it is now, for the next
        ``look`` to measure with, as the arm over the object will hide it from the top camera. Nothing moves the
        objects between the two, and the view kept stands in for the top camera's until :meth:`drop_view`."""
        ...

    def drop_view(self) -> None:
        """An arm is about to move again: the view kept for a look stands in no longer."""
        ...

    def look(self, phrase: str, arm: str) -> None:
        """Measure again the object ``phrase`` names with ``arm``'s wrist camera as it points now (or find it there,
        if it was not found before)."""
        ...

    def candidates(self) -> list[np.ndarray]:
        """Where there are objects with no name yet (x, y each): where to look for an object not found by name."""
        ...


@runtime_checkable
class Tracking(Protocol):
    """A perception that remembers where it last saw each object (vision). After ``place`` lets an object go, CaP
    tells it where, so an object the cameras do not find again (down in a container, say) is where the robot put it,
    not where it was picked from."""

    def moved(self, name: str, at: Located) -> None:
        """The robot let the object called ``name`` go at ``at``."""
        ...


@runtime_checkable
class Audited(Protocol):
    """A perception whose answers are checked against the simulator's exact state as it gives them (vision, through
    ``oracle.audit``). The check is for the trial's log only: CaP adds what ``audit`` returns to the call of the trace
    that asked, and neither the program nor the primitives ever read it."""

    def audit(self) -> list[dict]:
        """The answers given since the last ``audit``, each with what the object really was, and forget them."""
        ...


@runtime_checkable
class PerTrial(Protocol):
    """A perception that keeps something for the length of one trial (the oracle's noise). The ``cap`` policy tells it
    when a trial starts. A perception without this method is left alone."""

    def start_trial(self, trial: int) -> None:
        """A new trial starts: forget the last one's. ``trial`` counts the policy's trials from 0."""
        ...

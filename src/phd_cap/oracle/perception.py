"""Oracle perception: exact object poses from the simulator. Privileged, so CaP with it is an upper bound.

A task file lists the phrases a program may use for each of its objects in ``NAMES`` (``{"battery": ("9-volt
battery", "battery")}``), and an object is always known by its own name with the underscores read as spaces
(``picking_bin`` is "picking bin"). Phrases match ignoring case, hyphens, spacing and a leading "the". A task may
also list kinds in ``KINDS`` (``{"relay": ("part",)}``): words ``objects(kind)`` matches, as it matches the phrases,
but ``locate`` does not, so several objects can share one ("the part closest to the bin").

``locate_noise`` (a standard deviation in metres) puts each loose object off by a fixed error in x and y for a
whole trial, as a perception that misjudges where a part is, not one that jitters: the offset is drawn from a
Gaussian at the object's first ``locate`` in the trial and reused after. It is seeded by the noise seed, the trial
and the object, so a trial's errors depend neither on the trials before it nor on the order the program asks in.
Heights, sizes and the fixed objects (the boxes) are exact.

``footprint`` (the protocol ``cap.perception.Oriented``) tells CaP's ``pick`` how a part is turned: its outline from
above, from the simulator's orientation (``quat_xyzw``) and the box the task file declares for it (its ``size`` along
the world's axes at its spawn ``yaw``). It is exact, noise or not. A part lying tilted (on no face of its box) has
none, and ``pick`` grips it by its world-aligned box.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Collection, Mapping, Sequence

import numpy as np
from yam_arena.task_file import Box, ObjectState, TaskFile

from phd_cap.cap.perception import Footprint, Located, UnknownObject, is_kind, normalize

TILT = math.radians(20)  # a part whose box has no edge within this of the vertical lies on no face: no footprint
Shape = tuple[Sequence[float], float]  # a box's edges (x, y, z) along the world's axes at its spawn yaw, and that yaw


def _words_of(task: TaskFile, attribute: str) -> Mapping[str, Sequence[str]]:
    """The task's ``attribute`` (``NAMES`` or ``KINDS``): words for some of its objects, empty when it has none."""
    words: Mapping[str, Sequence[str]] = getattr(task.module, attribute, {})
    unknown = sorted(set(words) - set(task.names))
    if unknown:
        raise ValueError(f"{task.path.name}: {attribute} lists {unknown}, which are not in OBJECTS")
    strings = sorted(name for name, given in words.items() if isinstance(given, str))
    if strings:  # a bare string would be read letter by letter
        raise ValueError(f"{task.path.name}: {attribute} gives {strings} a string, not a tuple")
    return words


def names_of(task: TaskFile) -> dict[str, tuple[str, ...]]:
    """The task's objects and the phrases for each: its ``NAMES``, and the object's own name."""
    extra = _words_of(task, "NAMES")
    return {name: (name, *extra.get(name, ())) for name in task.names}


def kinds_of(task: TaskFile) -> dict[str, tuple[str, ...]]:
    """The kinds the task's ``KINDS`` gives its objects, for ``objects(kind)`` only. Empty when it has none."""
    return {name: tuple(words) for name, words in _words_of(task, "KINDS").items()}


def shapes_of(task: TaskFile) -> dict[str, Shape]:
    """The box each of the task's boxes (SimReady props too) declares: its ``size`` and its spawn ``yaw``."""
    return {o.name: (tuple(o.size), float(o.yaw)) for o in task.objects if isinstance(o, Box)}


def _matrix(quat_xyzw: Sequence[float]) -> np.ndarray:
    """The rotation matrix of a unit quaternion (x, y, z, w)."""
    x, y, z, w = (float(v) for v in quat_xyzw)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def footprint_of(state: ObjectState, shape: Shape) -> Footprint | None:
    """The outline from above of an object whose declared box is ``shape``, as it lies in ``state``: the two edges
    of its box that lie flat, and the turn of the first of them. None when no edge stands within :data:`TILT` of the
    vertical."""
    size, spawn_yaw = shape
    c, s = math.cos(spawn_yaw), math.sin(spawn_yaw)
    # The declared box's edges as they lie now (columns): the object's rotation since it spawned, on that box.
    edges = _matrix(state.quat_xyzw) @ np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])
    up = int(np.argmax(np.abs(edges[2])))
    if abs(edges[2, up]) < math.cos(TILT):
        return None
    first, second = (i for i in range(3) if i != up)
    return Footprint(yaw=math.atan2(edges[1, first], edges[0, first]), size=np.array([size[first], size[second]]))


class OraclePerception:
    """``locate`` from the simulator's live object states, which ``states()`` returns. ``noise`` and ``seed`` set the
    noise, which never touches the objects in ``fixed``. It is :class:`~phd_cap.cap.perception.PerTrial`: the policy
    calls ``start_trial`` at each reset, and until then it is trial 0. It is
    :class:`~phd_cap.cap.perception.Oriented` for the objects in ``shapes`` (:func:`shapes_of`)."""

    def __init__(
        self,
        names: Mapping[str, Sequence[str]],
        states: Callable[[], Mapping[str, ObjectState]],
        noise: float = 0.0,
        seed: int = 0,
        kinds: Mapping[str, Sequence[str]] | None = None,
        fixed: Collection[str] = (),
        shapes: Mapping[str, Shape] | None = None,
    ) -> None:
        noise, seed = float(noise), int(seed)  # -P flags can arrive as text
        if not noise >= 0:
            raise ValueError(f"locate_noise must be >= 0 metres, got {noise!r}")
        if seed < 0:
            raise ValueError(f"noise_seed must be >= 0, got {seed}")
        self._phrases = {name: tuple(phrases) for name, phrases in names.items()}
        # What objects(kind) matches: the phrases, and the kinds, which locate does not know.
        self._words = {name: (*phrases, *(kinds or {}).get(name, ())) for name, phrases in self._phrases.items()}
        self._object: dict[str, str] = {}
        for name, phrases in names.items():
            for phrase in phrases:
                key = normalize(phrase)
                if self._object.setdefault(key, name) != name:
                    raise ValueError(f"{phrase!r} names both {self._object[key]} and {name}")
        unknown = sorted(set(fixed) - set(names))
        if unknown:
            raise ValueError(f"fixed objects {unknown} are not objects")
        unknown = sorted(set(shapes or {}) - set(names))
        if unknown:
            raise ValueError(f"shapes of {unknown}, which are not objects")
        self._shapes = dict(shapes or {})
        self._states = states
        self.noise, self.seed = noise, seed
        self._fixed = frozenset(fixed)
        self._index = {name: i for i, name in enumerate(names)}  # an object's place in the task: its noise stream
        self.trial = 0
        # The error in x and y of each object located so far, by (trial, object): the last trial's program may still
        # be ending on its own thread when the next one starts, and what it draws then stays under its own trial.
        self._offsets: dict[tuple[int, str], np.ndarray] = {}

    @property
    def names(self) -> tuple[str, ...]:
        """Every object's own name, in the task's order."""
        return tuple(self._phrases)

    @property
    def fixed(self) -> frozenset[str]:
        """The objects that are never off (the boxes)."""
        return self._fixed

    def name_of(self, phrase: str) -> str | None:
        """The own name of the object ``phrase`` names, or None when it names none."""
        return self._object.get(normalize(phrase))

    def start_trial(self, trial: int) -> None:
        """A new trial: every object gets a new error at its first ``locate``."""
        self.trial = int(trial)
        self._offsets.clear()

    def _offset(self, name: str) -> np.ndarray:
        """The object's error in x and y for this trial, drawn the first time it is asked for."""
        key = (self.trial, name)
        if key not in self._offsets:
            rng = np.random.default_rng([self.seed, key[0], self._index[name]])
            self._offsets[key] = rng.normal(0.0, self.noise, size=2)
        return self._offsets[key]

    def objects(self, kind: str) -> list[str]:
        """The objects with every word of ``kind`` (plural or not) in one of their phrases or kinds, each as its own
        name read with spaces ("midi_fuse" is "midi fuse"), in the task's order."""
        return [normalize(name) for name, words in self._words.items() if any(is_kind(kind, w) for w in words)]

    def _key(self, name: str) -> str:
        key = self._object.get(normalize(name))
        if key is None:
            raise UnknownObject(f"no object called {name!r}")
        return key

    def footprint(self, name: str) -> Footprint | None:
        """How the object called ``name`` lies now, seen from above (:func:`footprint_of`), or None for an object
        whose box the task does not declare."""
        key = self._key(name)
        shape = self._shapes.get(key)
        return None if shape is None else footprint_of(self._states()[key], shape)

    def locate(self, name: str) -> Located:
        key = self._key(name)
        state = self._states()[key]
        pos = np.array(state.pos, dtype=float)
        if self.noise and key not in self._fixed:
            pos[:2] += self._offset(key)
        return Located(pos=pos, size=np.array(state.high, dtype=float) - np.array(state.low, dtype=float))

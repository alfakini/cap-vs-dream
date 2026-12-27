"""CaP's perception from camera images: ``VisionPerception``, the counterpart of the oracle that sees only the cameras.

It answers what ``cap.perception`` asks (``locate``, ``objects``, ``footprint``, ``start_trial``) and ``look``, which
CaP calls once it has turned a wrist camera to the scene (``cap.perception.Looking``). For a phrase it asks the
segmenter (SAM 3.1, ``segment``) for masks in the top camera's image, fits each mask's box on the table (``fit``), and
answers from the box. ``look`` adds the wrist camera's view to the fit, which pins the box's outline and height.

Names: a program names objects by phrases ("orange fuse", "small box") or by the names ``objects(kind)`` gave
("fuse 1"). A phrase is SAM's prompt, but a container's: SAM finds "bin" poorly and "cardboard box" well, so a phrase
with a container word is looked for as a cardboard box, the smallest for "small", else the largest. ``objects(kind)``
names its instances "<kind> <n>" and, in later calls, gives each one found the name of the one it was nearest before.

A kind SAM finds nothing for ("part") is looked for as a "small object", which finds the tasks' parts at 0.8 to 0.95
where their own names often find nothing (the relay never, the spark plug seldom from the top camera): every small
object on the table that is not a container is then an instance. :meth:`candidates` lists the small objects not yet
named, where CaP looks with a wrist camera for a name the top camera does not find (``Skills._find``).

Containers do not move: each is measured once, the first time it is asked for (CaP folds the arms out of the top
camera's view before it measures), and kept for the trial. An arm over a container later would spoil its outline.

Memory: each object's last fitted box is kept for the trial, so an object hidden for a moment (an arm over it) is
still where it was last seen, and one never seen raises ``UnknownObject``. A box a look measured is kept over the top
camera's alone until the object moves (the top camera then finds it more than ``MOVED`` away).

A look's own arm: over the object, it hides it from the top camera, wholly (a pilot's look at a spark plug then took
the orange fuse, 50 cm away, for it) or in part (a multimeter measured as the piece the arm left in view). CaP calls
:meth:`keep_view` before the arm moves out, and the look measures with that top camera image and the wrist camera's.
Until CaP calls :meth:`drop_view`, before any arm moves again, it stands in for the covered one, and the object looked
at is where the look measured it. The simulator steps once more after a motion ends, with the program already awake,
so the top camera's image changes under a still arm: a pilot that waited for an unchanged image measured the multimeter
again from the covered one, as the piece left in view.

Imports ``cap.perception``, and the rest of ``vision``. Never the simulator: its views come from the ``frames`` it is
given (``phd_cap.plugins`` builds them from ``yam_arena_rec``'s published frames).
"""

from __future__ import annotations

import hashlib
import logging
import re
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from phd_cap.cap.perception import Footprint, Located, UnknownObject, normalize
from phd_cap.vision.camera import View
from phd_cap.vision.fit import Box, fit_box
from phd_cap.vision.segment import Segmenter

TOP = "top_cam"
CONTAINER_WORDS = frozenset({"bin", "box", "container", "tray", "basket", "crate"})
CONTAINER_PROMPT = "cardboard box"
GENERIC_PROMPT = "small object"  # what a part SAM cannot name is looked for as
MAX_PART_HEIGHT = 0.1  # m: a generic detection taller than this is not a part (an arm, a wall)
CONTAINER_SIDE = 0.18  # m: a fitted box with a side this long is a container, not a part (the multimeter can fit
#                        past 15 cm, the small box is 22 cm long)
MIN_PART_LENGTH = 0.02  # m: a part's longest side is at least this, so a speck is no part. The smallest part is 48 mm
# long (the 9 V battery), but the top camera alone fits a part that small shorter and taller than it is (27 x 11 x
# 28 mm, or 23 x 16 x 55 mm, for T1's battery), so all three sides count, with room to spare
MIN_PART_HEIGHT = 0.008  # m: and it is at least this tall
NAMED_SCORE = 0.3  # a part found by its name scores at least this, else it is looked for close by (a 0.21 "spark plug"
#                    in the top camera's image was another part, and close by it scores 0.7 to 0.8)
CONTAINER_MARGIN = 0.15  # containers are chosen among those scoring within this of the best one
CONTAINER_SCORE = 0.5  # a container detection scoring less is a stretch of table or wall, not a box (0.22 to 0.3 seen)
MAX_CONTAINER_SIDE = 0.45  # m: nor is one longer than this
REFINED_SHIFT = 0.02  # m: a wrist camera's refinement moving the box farther than this matched another object
REFINED_RATIO = 1.5  # nor one changing its length or width by more than this factor
SAME_PLACE = 0.05  # m: a detection this near an object's last sighting is that object
MOVED = 0.015  # m: farther than this from where a look measured it, the object has moved (the top camera is ~5 mm)
INSTANCE = re.compile(r"^(?P<kind>.+) (?P<n>\d+)$")

# What the perception measured, one line each, to the run's log (stderr): its answers are not in the trial's log.
log = logging.getLogger("phd_cap.vision")
if not log.handlers:
    _handler = logging.StreamHandler(sys.stderr)
    _handler.setFormatter(logging.Formatter("vision: %(message)s"))
    log.addHandler(_handler)
    log.setLevel(logging.INFO)
    log.propagate = False


def described(box: Box) -> str:
    x, y = box.xy
    length, width, height = box.sides
    sides = f"{length * 1000:.0f} x {width * 1000:.0f} x {height * 1000:.0f} mm"
    return f"at ({x:.3f}, {y:.3f}) sides {sides}, turn {np.degrees(box.yaw):.0f}"


@dataclass(frozen=True, eq=False)
class Sighting:
    box: Box
    score: float
    looked: bool = False  # measured with a wrist camera too
    placed: bool = False  # not measured: where the robot let it go (moved)


@dataclass(frozen=True, eq=False)
class Covered:
    """A look whose arm hides the object from the top camera."""

    kept: View  # the top camera's view from before the arm moved out (keep_view)
    key: str  # the object looked at


def kept(before: Sighting | None, now: Sighting) -> Sighting:
    """``now``, unless ``before`` was looked at and ``now`` is the top camera's alone near the same place."""
    near = before is not None and np.linalg.norm(now.box.xy - before.box.xy) < MOVED
    return before if near and before.looked and not now.looked else now


def is_container_phrase(phrase: str) -> bool:
    return bool(CONTAINER_WORDS & set(normalize(phrase).split()))


class VisionPerception:
    """Objects from the camera images ``frames()`` returns (camera name to :class:`~phd_cap.vision.camera.View`), with
    ``segmenter`` for the masks. ``table_top`` is the height parts rest at (m)."""

    def __init__(self, frames: Callable[[], Mapping[str, View]], segmenter: Segmenter, table_top: float) -> None:
        self.frames, self.segmenter, self.table_top = frames, segmenter, table_top
        self.start_trial(0)

    # -- cap.perception --------------------------------------------------------------------------------------------

    def start_trial(self, trial: int) -> None:
        self.seen: dict[str, Sighting] = {}  # by normalized name: the last fitted box of each object
        self.containers: dict[str, Sighting] = {}  # by normalized name: each container as first measured
        self.kinds: dict[str, list[str]] = {}  # kind -> the names objects(kind) gave, in order
        self.prompts: dict[str, str] = {}  # kind -> what SAM is asked for it, when not the kind itself
        self._fitted: dict[tuple, list[Sighting]] = {}  # this frame's fits, by prompt: nothing moves while it thinks
        self._kept: View | None = None  # the top camera's view before an arm moved out to look (keep_view)
        self._covered: Covered | None = None  # the last look's view kept, until drop_view

    def locate(self, name: str) -> Located:
        box = self._box(name)
        return Located(box.centre, box.world_size)

    def footprint(self, name: str) -> Footprint | None:
        box = self._box(name)
        return Footprint(box.yaw, box.sides[:2].copy())

    def objects(self, kind: str) -> list[str]:
        kind = normalize(kind)
        containers = is_container_phrase(kind)
        views = self._views()
        found = self._sightings(self.prompts.get(kind, kind), views, containers=containers)
        if not found and not containers and kind not in self.prompts:  # a kind SAM does not know: small objects
            found = self._sightings(GENERIC_PROMPT, views, containers=False)
            if found:
                self.prompts[kind] = GENERIC_PROMPT
        names = self._name_instances(kind, found)
        log.info(f"objects({kind!r}): {names}")
        return names

    def moved(self, name: str, at: Located) -> None:
        """The robot let ``name`` go at ``at``: where it is until a camera sees it again."""
        key = normalize(name)
        before = self.seen.get(key)
        sides = before.box.sides if before else np.asarray(at.size, dtype=float)
        yaw = before.box.yaw if before else 0.0
        self.seen[key] = Sighting(Box(np.asarray(at.pos[:2], float), sides, yaw, at.bottom), 0.0, placed=True)
        log.info(f"moved {key!r}: let go {described(self.seen[key].box)}")

    def candidates(self) -> list[np.ndarray]:
        """Where the top camera sees a small object no name has been given to yet (x, y), nearest the robot first:
        where to look for an object the top camera does not find by its name."""
        named = [s.box.xy for s in self.seen.values()]
        out = [
            s.box.xy
            for s in self._sightings(GENERIC_PROMPT, self._views(), containers=False)
            if all(np.linalg.norm(s.box.xy - xy) >= SAME_PLACE for xy in named)
        ]
        return sorted(out, key=lambda xy: float(xy[0]))

    # -- cap.perception.Looking ------------------------------------------------------------------------------------

    def keep_view(self) -> None:
        """Keep the top camera's view as it is now, before an arm moves out over the table to look, for the look to
        measure with. Asked while a look's arm still covers the top camera's image (the next look of a search), the
        view kept before that look."""
        views = self._views()
        self._kept = views[0] if views else None

    def drop_view(self) -> None:
        """An arm is about to move again: the cameras' views stand for themselves from now."""
        self._kept = self._covered = None

    def look(self, phrase: str, arm: str) -> None:
        """Measure again the object ``phrase`` names with the wrist camera of ``arm`` as it points now, together with
        the top camera: where it was last seen, or, for one not seen yet, wherever the wrist camera finds it. The top
        camera's view is the one :meth:`keep_view` kept, if it was asked (the arm now hides the object), else now."""
        key = normalize(phrase)
        kept, self._kept = self._kept, None
        self._covered = Covered(kept, key) if kept is not None else None
        views = self._views(f"{arm}_cam")
        try:
            self._measure(key, views)
        except UnknownObject:
            if INSTANCE.match(key) or len(views) < 2:
                return
            self._found_close(key, views[0], views[1])

    def _found_close(self, key: str, top: View, wrist: View) -> None:
        """An object the top camera does not find by name, found by it in a wrist camera's image: fitted there, and
        with the top camera's small object at the same place when there is one."""
        masks = [m for m in self.segmenter.find(wrist.rgb, key) if m.score >= NAMED_SCORE]
        if not masks:
            log.info(f"{key!r}: not found close by either")
            return
        close = fit_box([(wrist, masks[0].mask)], self.table_top)
        if close is None or not plausible_part(close):
            log.info(f"{key!r}: what was found close by is no part")
            return
        generic = self.segmenter.find(top.rgb, GENERIC_PROMPT)
        same = _matching(top, generic, close)
        top_box = fit_box([(top, same.mask)], self.table_top) if same is not None else None
        if top_box is None:
            box = close
        elif agrees(top_box, close):  # the same object, in full in both views: fitted in both
            box = fit_box([(top, same.mask), (wrist, masks[0].mask)], self.table_top, start=top_box) or top_box
        else:  # the close view named it but outlined a piece of it (the orange band of a fuse): the top camera's box
            box = top_box
        self.seen[key] = Sighting(box, masks[0].score, looked=True)
        log.info(f"{key!r} found close by: {described(box)}, score {masks[0].score:.2f}")

    # -- inside ----------------------------------------------------------------------------------------------------

    def _views(self, *extra: str) -> list[View]:
        frames = dict(self.frames())
        if self._covered is not None and TOP in frames:  # the arm that looked is still over the object
            frames[TOP] = self._covered.kept
        return [frames[name] for name in (TOP, *extra) if name in frames]

    def _box(self, name: str) -> Box:
        key = normalize(name)
        if self._covered is not None and self._covered.key == key and key in self.seen:
            return self.seen[key].box  # where the look measured it: no arm has moved since
        try:
            return self._measure(key, self._views())
        except UnknownObject:
            if key in self.seen:  # hidden now, seen before: where it was last seen, or put
                log.info(f"{key!r} not seen now: {'where it was put' if self.seen[key].placed else 'last seen'}")
                return self.seen[key].box
            raise

    def _measure(self, key: str, views: list[View]) -> Box:
        """The object called ``key``, measured in ``views`` (top camera first), remembered, or UnknownObject."""
        instance = INSTANCE.match(key)
        prompt = self.prompts.get(instance["kind"], instance["kind"]) if instance else key
        containers = is_container_phrase(prompt)
        if containers and key in self.containers:  # measured once, while nothing covered it
            return self.containers[key].box
        found = self._sightings(prompt, views, containers=containers)
        if not containers and not instance:
            found = [s for s in found if s.score >= NAMED_SCORE]
        if instance:
            if key not in self.seen:
                raise UnknownObject(f"no object called {key!r} (objects() gives such names)")
            now = self._name_instances(instance["kind"], found)
            if key not in self.seen:
                raise UnknownObject(f"{key!r} is no longer seen")
            if key in now:  # logged as a named object is, so a pilot's log says where each "battery 2" was
                self._log_measure(key, views, found)
            else:
                log.info(f"{key!r} not seen now: {'where it was put' if self.seen[key].placed else 'last seen'}")
            return self.seen[key].box
        if not found:
            log.info(f"{key!r}: nothing found")
            raise UnknownObject(f"nothing in the cameras looks like {key!r}")
        if containers:  # among the best scoring: a stretch of table at 0.52 is no bin beside one at 0.94
            best = max(s.score for s in found)
            found = [s for s in found if s.score >= best - CONTAINER_MARGIN]
            sizes = [float(np.prod(s.box.sides[:2])) for s in found]
            pick = found[int(np.argmin(sizes) if "small" in key.split() else np.argmax(sizes))]
            self.containers[key] = pick
        elif key in self.seen:  # several: the best score near its last sighting, else the best score
            last = self.seen[key].box.xy
            near = [s for s in found if np.linalg.norm(s.box.xy - last) < SAME_PLACE]
            pick = max(near, key=lambda s: s.score) if near else found[0]
        else:
            pick = found[0]
        self.seen[key] = kept(self.seen.get(key), pick)
        self._log_measure(key, views, found)
        return self.seen[key].box

    def _log_measure(self, key: str, views: list[View], found: list[Sighting]) -> None:
        chosen = self.seen[key]
        log.info(
            f"{key!r}: {described(chosen.box)}, score {chosen.score:.2f}, views {len(views)}"
            f"{', looked' if chosen.looked else ''}, of {len(found)} found"
        )

    def _sightings(self, prompt: str, views: list[View], containers: bool) -> list[Sighting]:
        """The objects ``prompt`` finds in the top camera's image, each fitted with the other views where it shows,
        best score first: containers only when ``containers``, parts only otherwise."""
        if not views:
            return []
        top, others = views[0], views[1:]
        query = CONTAINER_PROMPT if containers else prompt
        frame = tuple(hashlib.sha1(view.rgb.tobytes()).hexdigest() for view in views)
        if (query, containers, frame) in self._fitted:
            return self._fitted[(query, containers, frame)]
        if any(key[2] != frame for key in self._fitted):  # a new frame: the last one's fits are stale
            self._fitted = {}
        masks = self.segmenter.find(top.rgb, query)
        other_masks = [(view, self.segmenter.find(view.rgb, query)) for view in others]
        out = []
        for mask in masks:
            if containers and mask.score < CONTAINER_SCORE:
                continue
            box = fit_box([(top, mask.mask)], self.table_top)
            if box is None or (max(box.sides[:2]) >= CONTAINER_SIDE) != containers:
                continue
            if containers and max(box.sides[:2]) > MAX_CONTAINER_SIDE:
                continue
            if query == GENERIC_PROMPT and box.sides[2] > MAX_PART_HEIGHT:
                continue  # a generic detection that is no part: an arm, a wall
            if not containers and not plausible_part(box):
                continue  # a speck: a mark, a shadow, a corner of something
            if any(np.linalg.norm(box.xy - s.box.xy) < MOVED for s in out):
                continue  # the same object again (its body and its whole, say): the better score was kept
            extra = [(view, m.mask) for view, ms in other_masks if (m := _matching(view, ms, box)) is not None]
            refined = fit_box([(top, mask.mask), *extra], self.table_top, start=box) if extra else None
            if refined is not None and agrees(box, refined):
                out.append(Sighting(refined, mask.score, looked=True))
            else:
                out.append(Sighting(box, mask.score))
        self._fitted[(query, containers, frame)] = out
        return out

    def _name_instances(self, kind: str, found: list[Sighting]) -> list[str]:
        """Give each instance found a name: the name of the instance it is nearest (all matched at once when as many
        are found as are known), else a new one. Returns the names of those found, in order."""
        names = self.kinds.setdefault(kind, [])
        known = [n for n in names if n in self.seen]
        taken: dict[int, str] = {}
        if known and found:
            cost = np.array([[np.linalg.norm(s.box.xy - self.seen[n].box.xy) for s in found] for n in known])
            rows, cols = linear_sum_assignment(cost)
            for r, c in zip(rows, cols, strict=True):
                if len(found) == len(known) or cost[r, c] < SAME_PLACE:
                    self.seen[known[r]] = kept(self.seen[known[r]], found[c])
                    taken[int(c)] = known[r]
        out = []
        for i, sighting in enumerate(found):
            if i not in taken:
                taken[i] = f"{kind} {len(names) + 1}"
                names.append(taken[i])
                self.seen[taken[i]] = sighting
            out.append(taken[i])
        return sorted(out, key=lambda name: int(name.rsplit(" ", 1)[1]))  # by number, whatever SAM's order


def plausible_part(box: Box) -> bool:
    """Whether a box could be a part: long enough and tall enough, and no container."""
    return bool(
        max(box.sides) >= MIN_PART_LENGTH and max(box.sides[:2]) < CONTAINER_SIDE and box.sides[2] >= MIN_PART_HEIGHT
    )


def agrees(top: Box, refined: Box) -> bool:
    """Whether a wrist camera's refinement is of the same object as the top camera's box: near it, and of about its
    length and width (the height may change: pinning it is what the look is for)."""
    near = np.linalg.norm(refined.xy - top.xy) < REFINED_SHIFT
    ratios = refined.sides[:2] / np.maximum(top.sides[:2], 1e-6)
    return bool(near and np.all(ratios < REFINED_RATIO) and np.all(ratios > 1 / REFINED_RATIO))


def _matching(view: View, masks: list, box: Box):
    """Of the masks in a view, the one whose centre is nearest where the box projects, if it is near (a tenth of the
    image's width), else None."""
    if not masks:
        return None
    uv, depth = view.project([box.centre])
    if depth[0] <= 0:
        return None
    centres = [np.argwhere(m.mask).mean(axis=0)[::-1] for m in masks]  # (u, v)
    distances = [float(np.linalg.norm(c - uv[0])) for c in centres]
    i = int(np.argmin(distances))
    return masks[i] if distances[i] < view.size[0] / 10 else None

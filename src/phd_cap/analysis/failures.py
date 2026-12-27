"""How far a CaP trial got and why it failed, read from the primitives' calls in the trial's policy transcript.

The stage is the furthest rung it reached: ``approach`` (a pick was tried and nothing was held), ``grasp`` (the
fingers closed on nothing), ``lift`` (the object was held), ``carry`` (it was lost on the way) and ``place`` (it was
let go at the target). ``none`` means the program made no motion. The cause of a failed trial is one of ``program``
(it crashed, was refused, or ended without trying), ``perception`` (it named an object perception does not know),
``holding`` (a pick found the hand full: a place before it failed and left the object held, and every pick after it
was refused), ``grasp`` (the last failed call was a pick), ``place`` (the last failed call was a place, or everything
reported success and the task was still not done), ``settle`` and ``timeout`` (the trial ran out of steps with the
program still going). A trial that succeeded reached ``place`` and has no cause.

``settle`` is a program that finished and whose last ``is_inside`` check of each object it checked found it inside,
even after a failed call it recovered from: the parts were in their boxes by the program's own last look, measured as
the task scores them (``is_inside`` keeps the task files' margin from the walls), and the trial still failed. That is
a part that never came to rest (rocking, rolling, standing on its end and toppling), or one that rests on neither the
box's floor nor another part (caught on a wall), not a part let go in the wrong place. A program that never checked,
or whose calls past the trace's limit were not recorded, stays ``place``.

Whether the cameras caused it (:func:`judge`): a CaP trial with the cameras keeps, with each call, the answers its
perception gave and what the objects really were (``oracle.audit``). A failed one is put down to perception when, by
the call the failure is read from (the last failed call for ``grasp``, ``holding``, ``place`` and ``perception``, the
whole trace otherwise), the latest answer about an object the program asked for was wrong:

- ``missed``: SAM found nothing for an object that is there (``UnknownObject``), or ``objects(kind)`` never listed as
  many as the scene holds.
- ``wrong_object``: the box it gave for a name was another object (the nearest object of the same sort, part or box,
  is not one the name can mean), or no object at all (none within :data:`NOTHING_THERE`).
- ``off``: the right object, measured more than :data:`OFF` from where it is (SAM's mask, or our fit of it).
- ``unseen``: the object was where CaP let it go, by perception's memory, and it had moved more than :data:`OFF`
  since: it bounced or slid, and the cameras did not find it again.

The first of these, in that order, is the verdict, and the detail names each. ``none``: every latest answer was right,
so another issue failed the trial, the one its cause names. ``unrecorded``: a trial of ``cap_vision.py`` from before
the check. Exact perception (the oracle) and Dream-1 get no verdict. Only the latest answer about each object counts,
so a wrong first look that a later one corrected is not blamed.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

STAGES = ("none", "approach", "grasp", "lift", "carry", "place")
CAUSES = ("program", "perception", "holding", "grasp", "place", "settle", "timeout")
PERCEPTION_ERRORS = ("missed", "wrong_object", "off", "unseen", "none", "unrecorded")
OFF = 0.02  # m: an answer farther than this from the object misses it (a fifth of the open fingers)
NOTHING_THERE = 0.05  # m: an answer farther than this from every object of its sort found none of them
VISION_PROGRAM = "cap_vision"  # the programs written for the cameras: tasks/<task>/cap_vision.py


def classify(transcript: Mapping[str, Any] | None, termination: str | None) -> tuple[str, str]:
    """``(stage, cause)`` of one trial: ``("", "")`` when the policy kept no transcript (Dream-1)."""
    if not transcript or "program" not in transcript:  # none, or another policy's (Dream-1's requests)
        return "", ""
    if termination == "success":  # the trial ends the moment the task is done, so the last call may have no result
        return "place", ""
    calls = [c for c in transcript.get("calls") or [] if c.get("call") in ("pick", "place", "move")]
    return _stage(calls), _cause(transcript, calls, termination)


def _results(calls: list[dict[str, Any]]) -> list[tuple[str, str, bool]]:
    """(primitive, reason, ok) of each call that returned a result. A ``move`` is a pick, then a place."""
    found = []
    for call in calls:
        result = call.get("result")
        if isinstance(result, dict):
            found.append((call["call"], str(result.get("reason")), bool(result.get("ok"))))
    return found


def _stage(calls: list[dict[str, Any]]) -> str:
    stage = "none" if not calls else "approach"
    for name, reason, ok in _results(calls):
        if name in ("place", "move") and ok:  # a move that worked is a pick and a place
            return "place"
        if name == "place" and reason == "dropped":
            stage = max(stage, "carry", key=STAGES.index)
        elif ok and name in ("pick", "move"):
            stage = max(stage, "lift", key=STAGES.index)
        elif name == "pick" and reason == "empty_grasp":
            stage = max(stage, "grasp", key=STAGES.index)
    return stage


def _cause(transcript: Mapping[str, Any], calls: list[dict[str, Any]], termination: str | None) -> str:
    status = transcript.get("status")
    error = str(transcript.get("error") or "") + " ".join(str(c.get("error", "")) for c in calls)
    if "UnknownObject" in error or "no object called" in error:
        return "perception"
    if status in ("error", "rejected", "aborted"):
        return "program"
    if termination == "max_steps" and status == "running":
        return "timeout"
    if status == "finished" and _all_inside(transcript):
        return "settle"  # in by the program's own last look, after any failed call it recovered from
    failed = [(name, reason) for name, reason, ok in _results(calls) if not ok]
    if ("pick", "holding") in failed:  # the picks after it never moved: the trial ended there
        return "holding"
    if failed:
        return "grasp" if failed[-1][0] == "pick" else "place"
    return "place" if calls else "program"


def judge(transcript: Mapping[str, Any] | None, termination: str | None, cause: str) -> tuple[str, str]:
    """``(verdict, detail)``: whether the cameras' answers failed a CaP trial (one of :data:`PERCEPTION_ERRORS`), and
    what was wrong. ``("", "")`` for a trial that succeeded, a policy with no transcript, or exact perception."""
    if not transcript or "program" not in transcript or termination == "success":
        return "", ""
    if not transcript.get("audited"):
        if not str(transcript.get("program") or "").startswith(VISION_PROGRAM):
            return "", ""
        error = str(transcript.get("error") or "")
        return "unrecorded", error.removeprefix("UnknownObject: ") if cause == "perception" else ""
    calls = list(transcript.get("calls") or [])
    latest: dict[str, Mapping[str, Any]] = {}  # each name's last answer, as of the call the failure is read from
    listed: dict[str, tuple[int, int]] = {}  # each kind: the most objects(kind) ever listed, and how many there are
    for call in calls[: _failing(calls, cause) + 1]:
        for seen in call.get("seen") or []:
            if "objects" in seen:
                most = max(len(seen.get("names") or []), listed.get(seen["objects"], (0, 0))[0])
                listed[seen["objects"]] = (most, len(seen.get("meant") or []))
            elif "locate" in seen:
                latest[seen["locate"]] = seen
    wrong = [found for seen in latest.values() if (found := _wrong(seen)) is not None]
    wrong += [
        ("missed", f"objects({kind!r}) listed {most} of {there}")
        for kind, (most, there) in listed.items()
        if most < there
    ]
    if not wrong:
        return "none", ""
    wrong.sort(key=lambda found: PERCEPTION_ERRORS.index(found[0]))  # stable: in the order asked within a kind
    return wrong[0][0], ". ".join(detail for _, detail in wrong)


def _failing(calls: list[Mapping[str, Any]], cause: str) -> int:
    """The index of the call the failure is read from: the last that failed, for a failure read from one."""
    if cause in ("grasp", "holding", "place", "perception"):
        failed = [i for i, call in enumerate(calls) if "error" in call or _not_ok(call)]
        if failed:
            return failed[-1]
    return len(calls) - 1


def _not_ok(call: Mapping[str, Any]) -> bool:
    result = call.get("result")
    return isinstance(result, dict) and result.get("ok") is False


def _cm(metres: float) -> str:
    return f"{metres * 100:.1f} cm"


def _wrong(seen: Mapping[str, Any]) -> tuple[str, str] | None:
    """What was wrong with one answer, as ``(verdict, detail)``, or None when it was right (or cannot be checked)."""
    name, meant = seen["locate"], seen.get("meant") or []
    if seen.get("found") is False:  # nothing found: SAM's miss, unless the scene has no such object
        return ("missed", f"nothing found for {name!r}") if meant else None
    off, away, nearest = seen.get("off"), float(seen.get("away") or 0.0), seen.get("is")
    if seen.get("put"):  # where CaP let it go, remembered: wrong only if it moved since
        if off is not None and off > OFF:
            return "unseen", f"{name!r} {_cm(off)} from where it was let go, not seen since"
        return None
    if away > NOTHING_THERE and nearest not in meant:
        return "wrong_object", f"{name!r}: nothing there, the nearest object ({nearest}) {_cm(away)} away"
    if meant and nearest not in meant:
        return "wrong_object", f"{name!r} was the {nearest}"
    if off is not None and off > OFF:
        return "off", f"{name!r} {_cm(off)} off"
    return None


def _all_inside(transcript: Mapping[str, Any]) -> bool:
    """The program's last ``is_inside`` of each (object, container) it asked about returned true, and it asked at
    least once. False when calls went unrecorded: the last checks may be among them."""
    if transcript.get("calls_not_recorded"):
        return False
    last: dict[tuple[str, ...], Any] = {}
    for call in transcript.get("calls") or []:
        if call.get("call") == "is_inside" and "result" in call:
            given = [str(a) for a in call.get("args") or []]
            given += [f"{k}={v}" for k, v in sorted((call.get("kwargs") or {}).items())]
            last[tuple(given)] = call["result"]
    return bool(last) and all(result is True for result in last.values())

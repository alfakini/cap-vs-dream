"""Stage and cause of a CaP trial, from the calls in its policy transcript."""

from __future__ import annotations

import pytest

from phd_cap.analysis.failures import classify, judge


def call(name, ok=True, reason="done"):
    return {"call": name, "args": ["x"], "result": {"ok": ok, "reason": reason}}


def pick(ok=True, reason="done"):
    return call("pick", ok, reason)


def place(ok=True, reason="done"):
    return call("place", ok, reason)


def inside(name, result, container="bin"):
    return {"call": "is_inside", "args": [name, container], "result": result}


def transcript(*calls, status="finished", error=None):
    return {"program": "p.py", "status": status, "error": error, "calls": list(calls)}


def test_a_trial_that_ended_on_success_reached_place_even_if_its_last_call_has_no_result():
    cut = {"call": "place", "args": ["y"]}  # the trial ended while the program was inside this call
    assert classify(transcript(pick(), cut, status="running"), "success") == ("place", "")


@pytest.mark.parametrize(
    ("calls", "stage", "cause"),
    [
        ((pick(False, "unreachable"),), "approach", "grasp"),
        ((pick(False, "empty_grasp"), pick(False, "empty_grasp")), "grasp", "grasp"),
        ((pick(), place(False, "unreachable")), "lift", "place"),
        ((pick(), place(False, "dropped")), "carry", "place"),
        ((pick(), place()), "place", "place"),  # everything said done, and the task is not
        ((pick(False, "empty_grasp"), pick(), place(False, "dropped")), "carry", "place"),
    ],
    ids=["unreachable-pick", "empty-grasps", "unreachable-place", "dropped", "all-done", "dropped-after-a-retry"],
)
def test_the_furthest_stage_and_the_last_failed_call_say_how_a_trial_failed(calls, stage, cause):
    assert classify(transcript(*calls), "max_steps") == (stage, cause)


def test_a_place_that_left_the_part_held_and_the_picks_it_refused_after_are_a_full_hand():
    """T5 in the vision pilot: a place out of the arm's reach kept the part in the hand, and every pick after it said
    "holding". Labelled grasp, from the last failed call, it read as fingers closing on nothing."""
    calls = (pick(), place(False, "unreachable"), pick(False, "holding"), pick(False, "holding"), inside("b", False))
    assert classify(transcript(*calls), "max_steps") == ("lift", "holding")


@pytest.mark.parametrize("termination", ["max_steps", "policy_stop"])
def test_every_part_inside_by_the_programs_last_checks_and_still_a_failure_is_a_part_that_did_not_settle(termination):
    """T6 in round 1: three picks and places done, each part inside by its last check, and the parts still rocking."""
    calls = []
    for part in ("multimeter", "spark plug", "orange fuse"):
        calls += [inside(part, False), pick(), place(), inside(part, True)]
    calls += [inside(part, True) for part in ("multimeter", "spark plug", "orange fuse")]
    assert classify(transcript(*calls), termination) == ("place", "settle")


def test_a_part_outside_at_the_last_check_or_never_checked_is_a_place_miss():
    assert classify(transcript(inside("fuse", False), pick(), place(), inside("fuse", False)), "max_steps") == (
        "place",
        "place",
    )
    two = (pick(), place(), inside("fuse", True), pick(), place(), inside("relay", False))
    assert classify(transcript(*two), "max_steps")[1] == "place"  # one of the two is out
    assert classify(transcript(pick(), place()), "max_steps")[1] == "place"  # it never looked


def test_settle_needs_a_finished_program_and_every_call_recorded_and_forgives_a_recovered_failure():
    recovered = (pick(False, "empty_grasp"), pick(), place(), inside("battery", True))
    assert classify(transcript(*recovered), "max_steps")[1] == "settle"  # the retry got it in
    gave_up = (inside("plug", False), pick(False, "empty_grasp"), inside("fuse", True), inside("plug", False))
    assert classify(transcript(*gave_up), "max_steps")[1] == "grasp"  # the plug never went in
    running = (pick(), place(), inside("battery", True))
    assert classify(transcript(*running, status="running"), "max_steps")[1] == "timeout"
    unrecorded = transcript(*running) | {"calls_not_recorded": 3}
    assert classify(unrecorded, "max_steps")[1] == "place"


def test_a_move_that_worked_picked_and_placed():
    assert classify(transcript(call("move")), "max_steps") == ("place", "place")
    assert classify(transcript(call("move", False, "unreachable")), "max_steps") == ("approach", "place")


def test_a_program_that_crashed_or_was_refused_failed_in_the_program():
    assert classify(transcript(status="error", error="ZeroDivisionError: x"), "max_steps") == ("none", "program")
    assert classify(transcript(status="rejected", error="ProgramRejected: import"), "max_steps")[1] == "program"
    assert classify(transcript(), "max_steps") == ("none", "program")  # it ended without trying


def test_a_name_perception_does_not_know_is_a_perception_failure():
    failed = {"call": "pick", "args": ["cube"], "error": "UnknownObject: no object called 'cube'"}
    assert classify(transcript(failed, status="error", error="UnknownObject: no object called 'cube'"), None) == (
        "approach",
        "perception",
    )


def test_a_program_still_running_when_the_steps_ran_out_timed_out():
    assert classify(transcript(pick(), status="running"), "max_steps") == ("lift", "timeout")


def test_another_policys_transcript_or_none_is_not_classified():
    assert classify(None, "max_steps") == ("", "")
    assert classify({"requests": [{"step": 32}]}, "max_steps") == ("", "")


# -- whether the cameras failed it ---------------------------------------------------------------------------------


def answer(name, meant=None, nearest=None, off=0.004, away=None, **extra):
    """An answer as ``oracle.audit`` records it: by default right, half a centimetre from the object meant."""
    meant = [name] if meant is None else meant
    nearest = nearest if nearest is not None else (meant[0] if meant else "white fuse")
    away = off if away is None else away
    return {"locate": name, "pos": [0.1, 0.0, 0.8], "is": nearest, "away": away, "meant": meant, "off": off, **extra}


def not_found(name, meant=None):
    return {"locate": name, "found": False, "meant": [name] if meant is None else meant}


def listed(kind, names, meant):
    return {"objects": kind, "names": names, "meant": meant}


def seeing(call, *answers):
    return call | {"seen": list(answers)}


def cameras(*calls, status="finished", error=None):
    """A transcript of CaP with the cameras, its answers checked."""
    return transcript(*calls, status=status, error=error) | {"program": "cap_vision.py", "audited": True}


def judged(t, termination="max_steps"):
    return judge(t, termination, classify(t, termination)[1])


def test_only_a_failed_trial_with_the_cameras_is_judged():
    right = cameras(seeing(pick(), answer("battery")), seeing(place(), answer("bin")))
    assert judged(right, "success") == ("", "")
    assert judged(transcript(pick(False, "empty_grasp"))) == ("", "")  # the oracle: the truth itself
    assert judged(None) == ("", "") and judged({"requests": []}) == ("", "")  # Dream-1


def test_a_trial_with_the_cameras_from_before_the_check_is_unrecorded():
    old = transcript(pick(False, "empty_grasp")) | {"program": "cap_vision.py"}
    assert judged(old) == ("unrecorded", "")
    error = "UnknownObject: nothing in the cameras looks like 'relay'"
    raised = transcript({"call": "pick", "args": ["relay"], "error": error}, status="error", error=error)
    assert judged(raised | {"program": "cap_vision.py"}) == ("unrecorded", "nothing in the cameras looks like 'relay'")


def test_right_answers_put_the_failure_on_another_issue():
    t = cameras(seeing(pick(False, "empty_grasp"), answer("spark plug"), answer("spark plug", off=0.012)))
    assert judged(t) == ("none", "")


def test_a_part_taken_for_another_is_a_wrong_object():
    """T5 in a pilot: SAM called the orange fuse a battery, and the left arm picked it and could not reach the box."""
    taken = answer("battery 3", meant=["battery 1", "battery 2"], nearest="orange fuse", off=0.37, away=0.01)
    t = cameras(
        seeing(call("objects", True), listed("battery", ["battery 1", "battery 3"], ["battery 1", "battery 2"])),
        seeing(pick(), taken),
        seeing(place(False, "unreachable"), answer("small box", container=True)),
    )
    assert judged(t) == ("wrong_object", "'battery 3' was the orange fuse")


def test_an_answer_with_no_object_near_it_found_nothing_that_is_there():
    phantom = answer("part 2", meant=[], nearest="relay", away=0.08, off=None)
    assert judged(cameras(seeing(pick(False, "empty_grasp"), phantom))) == (
        "wrong_object",
        "'part 2': nothing there, the nearest object (relay) 8.0 cm away",
    )
    near = answer("part 1", meant=[], nearest="relay", away=0.01, off=None)  # a part the task has no word for
    assert judged(cameras(seeing(pick(False, "empty_grasp"), near)))[0] == "none"


def test_the_right_object_more_than_2_cm_off_is_off():
    t = cameras(seeing(pick(False, "empty_grasp"), answer("spark plug", off=0.031)))
    assert judged(t) == ("off", "'spark plug' 3.1 cm off")


def test_only_the_latest_answer_about_an_object_counts():
    first = answer("battery", off=0.04)  # the top camera's first guess
    t = cameras(seeing(pick(False, "empty_grasp"), first, answer("battery")))  # the close look got it right
    assert judged(t) == ("none", "")


def test_answers_after_the_failing_call_do_not_count():
    later = answer("fuse", nearest="battery", meant=["fuse"])
    t = cameras(seeing(pick(False, "empty_grasp"), answer("plug")), seeing(inside("fuse", False), later))
    assert judged(t) == ("none", "")  # the failure is read from the pick: the wrong answer came after it


def test_nothing_found_for_an_object_that_is_there_is_a_miss_and_for_one_that_is_not_the_programs_error():
    error = "UnknownObject: no object called 'relay' in the cameras, also from close by"
    raised = {"call": "pick", "args": ["relay"], "error": error}
    missed = cameras(seeing(raised, not_found("relay")), status="error", error=error)
    assert judged(missed) == ("missed", "nothing found for 'relay'")
    named_nothing = cameras(seeing(raised, not_found("red block", meant=[])), status="error", error=error)
    assert judged(named_nothing) == ("none", "")


def test_a_kind_listed_short_of_what_the_scene_holds_is_a_miss():
    t = cameras(
        seeing(call("objects", True), listed("fuse", ["fuse 1"], ["orange fuse", "white fuse"])),
        seeing(pick(), answer("fuse 1", meant=["orange fuse", "white fuse"])),
        seeing(place(), answer("bin", container=True)),
        seeing(inside("fuse 1", True), answer("fuse 1", meant=["orange fuse", "white fuse"])),
    )
    assert judged(t) == ("missed", "objects('fuse') listed 1 of 2")
    found_later = cameras(
        seeing(call("objects", True), listed("fuse", ["fuse 1"], ["orange fuse", "white fuse"])),
        seeing(call("objects", True), listed("fuse", ["fuse 1", "fuse 2"], ["orange fuse", "white fuse"])),
        seeing(pick(), answer("fuse 1", meant=["orange fuse", "white fuse"])),
    )
    assert judged(found_later) == ("none", "")


def test_a_part_that_moved_from_where_it_was_let_go_and_was_not_seen_again_is_unseen():
    """The program's last check found it inside, by perception's memory of where it let it go: it had bounced out."""
    remembered = answer("orange fuse", off=0.045, put=True)
    t = cameras(
        seeing(pick(), answer("orange fuse")), seeing(place(), answer("bin")), seeing(inside("o", True), remembered)
    )
    assert classify(t, "max_steps")[1] == "settle"
    assert judged(t) == ("unseen", "'orange fuse' 4.5 cm from where it was let go, not seen since")
    stayed = answer("orange fuse", off=0.004, put=True)
    t = cameras(
        seeing(pick(), answer("orange fuse")), seeing(place(), answer("bin")), seeing(inside("o", True), stayed)
    )
    assert judged(t) == ("none", "")


def test_the_verdict_is_the_first_kind_of_error_and_the_detail_names_each():
    t = cameras(
        seeing(pick(), answer("plug", off=0.03)),
        seeing(pick(False, "empty_grasp"), answer("fuse", nearest="battery", away=0.01, off=0.2), not_found("relay")),
    )
    verdict, detail = judged(t)
    assert verdict == "missed"
    assert detail == "nothing found for 'relay'. 'fuse' was the battery. 'plug' 3.0 cm off"

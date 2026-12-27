"""The dry run: what it lets through and what it refuses, on a blocks-and-bowls scene."""

from __future__ import annotations

import numpy as np
import pytest
from yam_arena import station

from phd_cap.cap import dryrun, motion, prompt
from phd_cap.cap.perception import Located
from phd_cap.cap.primitives import Skills
from phd_cap.oracle.perception import OraclePerception

TOP = station.TABLE_TOP
SCENE = {
    "red_block": ((0.13, 0.08), (0.04, 0.04, 0.04)),
    "green_block": ((0.25, 0.08), (0.04, 0.04, 0.04)),
    "yellow_block": ((0.25, -0.08), (0.04, 0.04, 0.04)),
    "blue_bowl": ((0.36, 0.0), (0.14, 0.14, 0.05)),
}


DESK = {  # the scene of the prompt's examples
    "marker_1": ((0.15, 0.08), (0.14, 0.02, 0.02)),
    "marker_2": ((0.20, -0.08), (0.14, 0.02, 0.02)),
    "mug": ((0.36, 0.0), (0.09, 0.09, 0.10)),
    "notebook": ((0.12, 0.0), (0.10, 0.07, 0.015)),
    "tray": ((0.30, 0.12), (0.30, 0.20, 0.03)),
    "stapler": ((0.25, 0.0), (0.15, 0.04, 0.05)),
    "sponge": ((0.18, -0.12), (0.08, 0.06, 0.03)),
}


def perception(states, scene=SCENE):
    return OraclePerception({name: (name,) for name in scene}, states)


def dry(program, scene=SCENE):
    return dryrun.dry_run(program, scene, TOP, lambda states: perception(states, scene))


@pytest.mark.parametrize("example", prompt.examples(), ids=lambda e: e.splitlines()[0][:40])
def test_the_prompts_examples_pass_their_own_dry_run(example):
    report = dry(example, DESK)
    assert report.ok, str(report)


def test_a_program_that_names_an_object_that_is_not_there_crashes_the_dry_run():
    report = dry('pick("purple cube")')
    assert not report.ok and "no object called 'purple cube'" in str(report)


def test_a_program_that_never_moves_anything_is_refused():
    assert "never picked anything up" in str(dry('print(locate("red block").pos)'))


def test_a_loop_that_never_ends_is_stopped():
    report = dry('while True:\n    locate("red block")')
    assert "more than 200 primitive calls" in str(report)


def test_a_loop_that_hides_behind_except_exception_is_stopped_too():
    program = 'while True:\n    try:\n        locate("red block")\n    except Exception:\n        pass'
    assert "more than 200" in str(dry(program))


def test_a_position_written_in_the_program_is_refused_and_one_read_from_locate_passes():
    hardcoded = 'pick("red block")\nplace((0.36, 0.0))'
    assert "same position" in str(dry(hardcoded))
    computed = 'pick("red block")\nplace(locate("blue bowl").pos[:2])'
    assert dry(computed).ok


def test_a_pick_that_misses_is_reported_to_the_program_not_a_crash():
    program = 'r = pick("blue bowl")\nprint(r.reason)\npick("red block")\nplace("blue bowl")'
    assert dry(program).ok  # the bowl is too wide for the fingers: too_wide, and the program carries on


def world_and_skills(seed=0):
    world = dryrun.DryWorld(SCENE, TOP, seed)
    return world, Skills(perception(world.states), world, TOP)


def test_the_world_carries_what_the_fingers_close_on_and_lets_it_go_where_the_arm_does():
    world, skills = world_and_skills()
    assert skills.pick("red block").ok and skills.place("blue bowl").ok
    assert skills.is_inside("red block", "blue bowl")
    assert world.pos["red_block"][2] < TOP + 0.05  # on the bowl's floor, not up in the air


def test_a_loop_that_calls_no_primitive_is_stopped_by_the_time_limit(monkeypatch):
    monkeypatch.setattr(dryrun, "TIME_LIMIT", 0.2)
    assert "without finishing" in str(dry("while True:\n    pass"))


def test_a_pick_that_closes_on_nothing_is_an_empty_grasp(monkeypatch):
    monkeypatch.setattr(dryrun, "GRASP_RADIUS", -1.0)  # the fingers find nothing to close on
    world = dryrun.DryWorld(SCENE, TOP, seed=0)
    skills = dryrun.Skills(perception(world.states), world, TOP)
    assert skills.pick("red block").reason == "empty_grasp"


def test_the_world_reacts_to_the_waypoint_labels_the_motion_module_really_emits():
    """The stand-in world matches waypoints by label: it would silently stop carrying if motion renamed one."""
    obj = Located(pos=np.array([0.2, 0.0, TOP + 0.02]), size=np.array([0.04, 0.04, 0.04]))
    emitted = {w.label for w in motion.grab(obj, 0.0, TOP + 0.12) + motion.lift(obj, 0.0, TOP + 0.12)}
    emitted |= {w.label for w in motion.carry((0.3, 0.0, TOP + 0.05), TOP + 0.12, 0.0)}
    emitted |= {w.label for w in motion.release((0.3, 0.0, TOP + 0.05), TOP + 0.12, 0.0)}
    assert {"close", "lift", "carry", "release"} <= emitted


def test_a_trace_from_a_real_skills_run_is_classified_the_way_the_analysis_reads_it():
    """The analysis reads the trace by hand-typed dicts in its own tests: this one feeds it the real thing."""
    from phd_cap.analysis.failures import classify

    _, skills = world_and_skills()
    api = skills.api()  # the traced functions: what a program calls
    assert api["pick"]("red block").ok and api["place"]("blue bowl").ok
    transcript = {"program": "p.py", "status": "finished", "error": None, "calls": skills.trace}
    assert classify(transcript, "max_steps") == ("place", "place")  # everything worked, the task is not done
    api["pick"]("blue bowl")  # too wide for the fingers
    assert classify({**transcript, "calls": skills.trace}, "max_steps") == ("place", "grasp")


def test_a_dry_layout_turns_the_objects_it_is_told_to_and_a_held_one_turns_with_the_wrist():
    """Turns come from their own generator, so the shifts are those of a layout without turns. The oracle reads each
    object's turn from its orientation, its box as its spawn yaw lays it."""
    objects = {"relay": ((0.2, -0.1), (0.0809, 0.0553, 0.03), np.pi / 2), "bowl": ((0.36, 0.0), (0.14, 0.14, 0.05))}
    plain, turned = dryrun.DryWorld(objects, TOP, 3), dryrun.DryWorld(objects, TOP, 3, {"relay": np.pi})
    assert plain.pos["relay"] == pytest.approx(turned.pos["relay"]) and turned.turn["bowl"] == 0.0
    turn = turned.turn["relay"]
    assert 0 < abs(turn) <= np.pi and plain.turn["relay"] == 0.0
    oracle = OraclePerception(
        {"relay": ("relay",), "bowl": ("bowl",)}, turned.states, shapes={"relay": ((0.0809, 0.0553, 0.03), np.pi / 2)}
    )
    outline = oracle.footprint("relay")
    assert np.cos(outline.yaw - turn) == pytest.approx(1.0)
    c, s = abs(np.cos(turn)), abs(np.sin(turn))
    assert oracle.locate("relay").size[:2] == pytest.approx([c * 0.0809 + s * 0.0553, s * 0.0809 + c * 0.0553])
    skills = Skills(oracle, turned, TOP)
    assert skills.pick("relay").ok
    assert np.cos(2 * (turned.turn["relay"] - skills.held.yaw)) == pytest.approx(1.0)  # square with the carry

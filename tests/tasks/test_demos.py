"""Offline checks every task's scripted demo shares: its file is the task plus a demo(), its poses are reachable, it
ends within the demo condition's steps, and its fingers move no faster than the run's guardrails let them. What only
one task's demo does is checked in that task's folder (tests/tasks/<task>/test_demo.py)."""

from __future__ import annotations

import pytest
from yam_arena.constants import CONTROL_HZ
from yam_arena.demo import ArmPlan
from yam_arena.station import BASES
from yam_arena.task_file import load

from phd_cap.harness import experiments
from phd_cap.harness.runs import TASKS

CONFIG = experiments.load()
EVERY_TASK = pytest.mark.parametrize("task", sorted(CONFIG.tasks))
BOTH_ARMS = {"T5", "T6"}  # the tasks whose demo moves both arms: the others move the right one only
ROOM_S = 3.0  # what a demo leaves before the condition's last step: the second its success must hold, and to settle


def demo_of(task: str):
    return load(TASKS / task / "demo.py")


@EVERY_TASK
def test_the_demo_file_is_the_task_with_a_demo(task):
    plain, with_demo = load(TASKS / task / "task.py"), demo_of(task)
    assert plain.demo is None and with_demo.demo is not None
    assert with_demo.names == plain.names and with_demo.docs == plain.docs and with_demo.scene == plain.scene
    # forwarded as they are
    assert with_demo.success is not None and with_demo.score is not None and with_demo.distance is None


@EVERY_TASK
def test_the_demo_is_reachable_by_each_arm_it_moves(task):
    plans = demo_of(task).demo()
    assert set(plans) == ({"left", "right"} if task in BOTH_ARMS else {"right"})
    for arm, waypoints in plans.items():
        plan = ArmPlan(waypoints, BASES[arm])
        t = 0.0
        while t < plan.duration + 0.5:
            plan.action7(t)
            t += 0.05
        assert plan.worst_ik_mm < 2.0, (arm, plan.worst_ik_mm)
        assert plan.worst_ik_deg < 1.0, (arm, plan.worst_ik_deg)


@EVERY_TASK
def test_the_demo_ends_within_the_demo_conditions_steps_with_time_to_hold_the_success(task):
    """The demo condition stops at its ``max_steps`` (600: 30 s at 20 Hz), read from tasks/experiments.toml."""
    run = experiments.resolve(CONFIG, task, "demo")
    seconds = run.max_steps / float(run.embodiment_args.get("control_hz", CONTROL_HZ))
    longest = max(sum(w.duration for w in waypoints) for waypoints in demo_of(task).demo().values())
    assert longest < seconds - ROOM_S, f"{longest:.1f} s of {seconds:.0f}"


@EVERY_TASK
def test_the_fingers_close_and_open_no_faster_than_the_runs_guardrails_let_them(task):
    """The guardrails move a gripper at most 5 % of its range a step, so a shorter close lifts with the fingers still
    half open."""
    for arm, waypoints in demo_of(task).demo().items():
        closes = [w.duration for w in waypoints if w.label == "close"]
        releases = [w.duration for w in waypoints if w.label == "release"]
        assert closes and releases, arm  # an arm that moves picks and lets go
        assert min(closes) >= 0.8 and min(releases) >= 0.6, arm

"""Offline checks for what only this task's scripted demo does: how it holds the spark plug, and how its two arms
share the bin. What every task's demo shares (it is the task with a demo(), reachable, in time, at the fingers' pace)
is in tests/tasks/test_demos.py."""

from __future__ import annotations

import pathlib

from yam_arena.task_file import load

TASK_DIR = pathlib.Path(__file__).resolve().parents[3] / "tasks" / "T6"
TASK = load(TASK_DIR / "demo.py")
DEMO = TASK.demo


def test_the_fingers_hold_closed_on_the_spark_plug_before_the_lift():
    """As cap.motion.grab does: closing at the guardrails' pace, they reach the spark plug only at the end of the
    close. The left arm's only grasp is the spark plug's."""
    left = DEMO()["left"]
    i = next(i for i, w in enumerate(left) if w.label == "close")
    close, settle = left[i], left[i + 1]
    assert settle.label == "settle" and settle.duration >= 0.3 and left[i + 2].label == "lift"
    assert settle.pos == close.pos and settle.finger == close.finger


def test_the_left_arm_leaves_the_bin_straight_toward_the_robot_over_its_front_wall():
    """A diagonal move from the release point to where it waits would sweep the open fingers through the side wall."""
    left = DEMO()["left"]
    out = next(i for i, w in enumerate(left) if w.label == "back out")
    release, back = left[out - 1].pos, left[out].pos
    assert back[1] == release[1] and back[0] < TASK.module.BIN_XY[0] - TASK.module.BIN_HALF[0]


def test_the_arms_are_never_in_the_bin_at_the_same_time():
    """The left arm puts its part in and leaves before the right arm lowers one into the bin."""
    left, right = DEMO()["left"], DEMO()["right"]
    left_done = sum(w.duration for w in left)
    t = 0.0
    for w in right:
        if w.label == "lower" and abs(w.pos[1]) < TASK.module.BIN_HALF[1]:
            assert t >= left_done, (w, t, left_done)
        t += w.duration

"""The ``cap`` policy end to end, against a kinematic stand-in for the simulator: the arms go exactly where they are
told, fingers close on an object they surround, and a carried object follows the hand. It checks the whole stack
(the program's thread, the hand-off to ``act()``, IK, the primitives, the oracle) without Isaac Sim, so it proves the
plumbing and the geometry, not the physics of a grasp."""

from __future__ import annotations

import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from inspect_robots.types import Observation
from inspect_robots_yam.packing import STATE_KEY, pack, split
from yam_arena import ik, station, task_file
from yam_arena.constants import READY

from phd_cap.cap import motion
from phd_cap.cap.policy import ARMS, CapPolicy
from phd_cap.oracle.perception import OraclePerception, names_of

ROOT = Path(__file__).resolve().parents[2]
T1 = ROOT / "tasks" / "T1" / "task.py"
ENV_ID = "isaaclab-arena-0.3.1-yam-bimanual-station-task-task"
PROGRAM = ROOT / "tasks" / "T1" / "cap_oracle.py"
TOP = station.TABLE_TOP
DT = 0.1  # 10 Hz keeps the test short


class World:
    def __init__(self, slips: int = 0) -> None:
        self.size = {"battery": np.array([0.0175, 0.027, 0.0534]), "picking_bin": np.array([0.2275, 0.275, 0.136])}
        self.pos = {
            "battery": np.array([0.19, 0.0, TOP + 0.0267]),
            "picking_bin": np.array([0.415, 0.0, TOP + 0.068]),
        }
        self.q = {arm: np.array(READY) for arm in ARMS}
        self.grip = dict.fromkeys(ARMS, 1.0)
        self.holding: dict[str, str | None] = dict.fromkeys(ARMS)
        self.slips = slips  # grasps that close on nothing, as if the object slid out
        self.slipping = dict.fromkeys(ARMS, False)

    def observe(self, t: float) -> Observation:
        data = pack(*(np.r_[self.q[arm], self.grip[arm]] for arm in ARMS))
        return Observation(state={STATE_KEY: data}, state_time=t)

    def states(self):
        zero = np.zeros(3)
        return {
            name: task_file.ObjectState(
                pos, np.array([0, 0, 0, 1.0]), zero, zero, pos - self.size[name] / 2, pos + self.size[name] / 2
            )
            for name, pos in self.pos.items()
        }

    def step(self, data) -> None:
        for arm, seven in zip(ARMS, split(np.asarray(data)), strict=True):
            self.q[arm] = np.array(seven[:6])
            command = float(seven[6])
            tcp = ik.tcp_pose(self.q[arm], station.BASES[arm])[0]
            held = self.holding[arm]
            if held is not None and command > 0.5:  # let go: it falls to the bin's floor or the table
                over_bin = np.all(np.abs(tcp[:2] - self.pos["picking_bin"][:2]) < self.size["picking_bin"][:2] / 2)
                floor = TOP + 0.002 if over_bin else TOP
                self.pos[held] = np.array([*tcp[:2], floor + self.size[held][2] / 2])
                self.holding[arm] = held = None
            if held is not None:
                self.pos[held] = np.array([*tcp[:2], tcp[2] - 0.033 + self.size[held][2] / 2])
                self.grip[arm] = self.size[held][1] / motion.OPEN_GAP
                continue
            self.grip[arm] = command
            battery = self.pos["battery"]
            around = (
                np.all(np.abs(tcp[:2] - battery[:2]) < 0.02) and abs(tcp[2] - (battery[2] - 0.0267 + 0.033)) < 0.015
            )
            if command > 0.5:
                self.slipping[arm] = False
            if around and command <= self.size["battery"][1] / motion.OPEN_GAP and not self.slipping[arm]:
                if self.slips:  # this closing slides off: the fingers stay empty until the gripper opens again
                    self.slips -= 1
                    self.slipping[arm] = True
                else:
                    self.holding[arm] = "battery"

    def in_bin(self) -> bool:
        battery, box = self.pos["battery"], self.pos["picking_bin"]
        return bool(
            np.all(np.abs(battery[:2] - box[:2]) < self.size["picking_bin"][:2] / 2) and battery[2] < TOP + 0.03
        )


def policy_for(program: Path | str, world: World, tmp_path: Path, hold_s: float = 1.0, perception=None) -> CapPolicy:
    """A policy that plays ``program`` (a file or its source) on the world's oracle, or on ``perception``, bound and
    reset."""
    path = tmp_path / "program.py"
    path.write_text(program.read_text() if isinstance(program, Path) else program)
    task = task_file.load(T1)
    task_file.register(ENV_ID, task)
    seen = perception or OraclePerception(names_of(task), world.states)
    policy = CapPolicy(path, lambda info: seen, hold_s=hold_s, think_s=30)
    policy.bind(SimpleNamespace(control_hz=1 / DT, environment_id=ENV_ID))
    policy.reset(None)
    return policy


def play(program: Path | str, world: World, tmp_path: Path, hold_s: float = 1.0, steps: int = 400):
    policy = policy_for(program, world, tmp_path, hold_s)
    actions, stopped = [], False
    for step in range(steps):
        chunk = policy.act(world.observe(step * DT))
        actions.append(np.asarray(chunk.actions[0].data))
        world.step(chunk.actions[0].data)
        if chunk.actions[0].meta.get("request_stop"):
            stopped = True
            break
    return policy, actions, stopped


def test_the_oracle_program_puts_the_battery_in_the_bin_and_the_trial_stops(tmp_path):
    world = World()
    policy, _, stopped = play(PROGRAM, world, tmp_path)
    assert world.in_bin() and stopped
    transcript = policy.transcript()
    assert transcript["status"] == "finished" and transcript["error"] is None
    assert transcript["audited"] is False  # the oracle's answers are the truth: nothing to check
    calls = [(c["call"], c["result"]) for c in transcript["calls"]]
    assert [call for call in calls if call[0] != "is_inside"] == [
        ("pick", {"ok": True, "reason": "done"}),
        ("place", {"ok": True, "reason": "done"}),
    ]
    assert calls[-1] == ("is_inside", True)  # the program checks the goal once more at the end


def test_the_arm_that_is_not_used_holds_the_ready_pose_with_its_gripper_open(tmp_path):
    _, actions, _ = play(PROGRAM, World(), tmp_path)
    left, right = (np.array([split(a)[i] for a in actions]) for i in (0, 1))
    still, moved = (left, right) if np.ptp(left, axis=0).max() < 1e-9 else (right, left)
    assert still == pytest.approx(np.r_[READY, 1.0] * np.ones((len(actions), 1)))
    assert np.ptp(moved[:, :6], axis=0).max() > 0.5  # the other one did the work


def test_a_held_part_stays_squeezed_from_one_motion_to_the_next_until_it_is_let_go(tmp_path):
    """The fingers on a held part measure its width, and their target is closed. Each motion (the lift, the carry,
    the lowering) goes on from the target, so the closed command never eases off before the release opens it."""
    world = World()
    policy = policy_for(PROGRAM, world, tmp_path)
    held = []  # the grip command of the arm that holds the battery, on each step it starts with it in the fingers
    for step in range(400):
        holding = [i for i, arm in enumerate(ARMS) if world.holding[arm] is not None]
        chunk = policy.act(world.observe(step * DT))
        if holding:
            held.append(float(split(np.asarray(chunk.actions[0].data))[holding[0]][6]))
        world.step(chunk.actions[0].data)
        if world.in_bin():
            break
    assert world.in_bin() and len(held) > 20
    closed = next(i for i, g in enumerate(held) if g < 1e-9)  # the close may still be ending as the fingers hold
    opening = next(i for i in range(closed, len(held)) if held[i] > 1e-9)  # the release starts opening them
    assert opening - closed > 20 and held[closed:opening] == pytest.approx([0.0] * (opening - closed))
    assert all(b >= a for a, b in zip(held[opening:], held[opening + 1 :], strict=False))  # and only opens them


def test_a_grasp_that_closes_on_nothing_is_reported_and_the_program_tries_again(tmp_path):
    world = World(slips=1)
    policy, _, _ = play(PROGRAM, world, tmp_path)
    reasons = [c["result"]["reason"] for c in policy.transcript()["calls"] if c["call"] in ("pick", "place")]
    assert reasons == ["empty_grasp", "done", "done"] and world.in_bin()
    assert policy.transcript()["output"][0] == "attempt 0: could not pick the 9-volt battery, pick says empty_grasp"


def test_a_program_that_is_refused_does_not_move_and_the_trial_still_stops(tmp_path):
    policy, actions, stopped = play("import os\n", World(), tmp_path, hold_s=0.5)
    assert stopped and policy.transcript()["status"] == "rejected"
    assert all(a == pytest.approx(np.r_[READY, 1.0, READY, 1.0]) for a in actions)


def test_an_endless_hold_keeps_still_after_the_program_and_never_stops_the_trial(tmp_path):
    """hold_s = inf in tasks/experiments.toml reaches the policy as the text "inf": the episode's end stops it."""
    policy, actions, stopped = play("import os\n", World(), tmp_path, hold_s="inf", steps=100)
    assert not stopped and len(actions) == 100 and policy.transcript()["status"] == "rejected"
    assert all(a == pytest.approx(actions[-1]) for a in actions[-10:])


def test_a_program_that_names_something_unknown_ends_with_the_error_in_the_transcript(tmp_path, capsys):
    policy, _, stopped = play("pick('the red cube')\n", World(), tmp_path, hold_s=0.5)
    assert stopped and policy.transcript()["status"] == "error"
    assert "UnknownObject" in policy.transcript()["error"]
    err = capsys.readouterr().err  # in the run's log at once, with where it raised
    assert "cap: the program stopped, error: UnknownObject" in err and "Traceback" in err


def test_a_new_trial_ends_the_program_of_the_old_one(tmp_path):
    world = World()
    policy = policy_for("pick('battery')\nplace('picking bin')\n", world, tmp_path)
    policy.act(world.observe(0.0))  # the program is now waiting for its pick to be played
    first = policy._session
    policy.reset(None)
    first._thread.join(timeout=5)
    assert not first._thread.is_alive() and first.outcome.status == "aborted"


def test_each_reset_tells_a_per_trial_perception_which_trial_starts(tmp_path):
    """The oracle's noise is drawn per trial: the policy counts its resets, one per trial, from 0."""
    started = []

    class PerTrialScene:
        def locate(self, name):
            raise AssertionError("not called")

        def objects(self, kind):
            return []

        def start_trial(self, trial):
            started.append(trial)

    policy = policy_for("pass\n", World(), tmp_path, hold_s=0.2, perception=PerTrialScene())  # reset once
    assert started == [0]
    for _ in range(2):
        policy.reset(None)
    assert started == [0, 1, 2]


def test_the_policy_needs_the_embodiment_of_a_task_file():
    policy = CapPolicy("unused.py", lambda info: None)
    with pytest.raises(ValueError, match="task file"):
        policy.bind(SimpleNamespace(control_hz=10.0, environment_id="isaaclab-arena-0.3.1-yam-bimanual-station"))


def test_the_program_starts_at_the_first_observation_not_at_reset(tmp_path):
    """inspect-robots resets the policy before the embodiment: at reset the simulator has not started, and for a
    later trial it still shows the last trial's objects. A program that locates at once would read the wrong world
    (a LookupError on the first trial, which is how this was found)."""
    world = World()
    oracle = OraclePerception(names_of(task_file.load(T1)), world.states)
    calls = []

    def locate(name):
        calls.append(name)
        return oracle.locate(name)

    policy = policy_for("locate('battery')\n", world, tmp_path, hold_s=0.2, perception=SimpleNamespace(locate=locate))
    time.sleep(0.3)
    assert calls == []  # the program has not looked at the world yet
    policy.act(world.observe(0.0))
    assert calls == ["battery"]


def test_a_joint_move_goes_smoothly_from_where_the_arm_is_to_the_pose_and_holds_the_fingers():
    from phd_cap.cap.policy import JointMove

    move = JointMove([0.0] * 6, [1.0] * 6, grip=0.4, duration=2.0)
    start, middle, end = (move.action7(t)[0] for t in (0.0, 1.0, 5.0))
    assert start[:6] == pytest.approx([0.0] * 6) and end[:6] == pytest.approx([1.0] * 6)
    assert middle[:6] == pytest.approx([0.5] * 6)  # smoothstep is half way at half the time
    assert start[6] == end[6] == 0.4

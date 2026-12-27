"""Inspect Robots policy ``cap``: plays a program that calls the primitives.

The program runs on its own thread, and the rollout takes turns with it. A primitive that moves an arm posts its
waypoints and blocks. Each ``act()`` plays the next step of them (IK on the URDF, like ``yam_scripted``) and, when
the last one has been played, lets the program go on, so ``locate`` and the checks after a motion read the world as
the simulator left it. The arm that is not moving holds its pose, the other starts at the ready pose with its
gripper open. When the program ends the policy holds still for ``hold_s`` seconds, so the task's success can be
held, and then stops the trial.

Perception is a factory, called when the policy is bound to an embodiment: ``cap`` never imports ``oracle`` or
``vision``, the wiring in ``phd_cap.plugins`` chooses one. A perception that keeps something per trial
(:class:`~phd_cap.cap.perception.PerTrial`, the oracle's noise) is told at each reset which trial starts, counted
from 0: inspect-robots resets the policy once per trial, in the order of the epochs.
"""

from __future__ import annotations

import sys
import threading
import traceback
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from inspect_robots.policy import PolicyBase, PolicyInfo
from inspect_robots.types import Action, ActionChunk, Observation
from inspect_robots_yam.config import action_box
from inspect_robots_yam.packing import STATE_KEY, pack, split
from yam_arena import ik, station, task_file
from yam_arena.constants import CONTROL_HZ, FINGER_OPEN, LEFT_BASE_POS, READY, RIGHT_BASE_POS
from yam_arena.demo import ArmPlan, Waypoint

from phd_cap.cap import sandbox
from phd_cap.cap.perception import Audited, Perception, PerTrial
from phd_cap.cap.primitives import Skills

ARMS = ("left", "right")
PerceptionFactory = Callable[[Any], Perception]  # the embodiment's info -> perception


class JointMove:
    """An arm's move in joint space, from ``q_start`` to ``q_end`` in ``duration`` seconds, its fingers as they were:
    for poses the gripper does not point down in (the arm folded out of the top camera's view)."""

    def __init__(self, q_start: Sequence[float], q_end: Sequence[float], grip: float, duration: float) -> None:
        self.q_start, self.q_end = np.asarray(q_start, float), np.asarray(q_end, float)
        self.grip, self.duration = float(grip), float(duration)

    def action7(self, t: float) -> tuple[np.ndarray]:
        s = ik.smoothstep(min(max(t / self.duration, 0.0), 1.0))
        return (np.r_[(1 - s) * self.q_start + s * self.q_end, self.grip],)


class _Plan:
    def __init__(self, arm: str, plan: ArmPlan | JointMove) -> None:
        self.arm, self.plan = arm, plan
        self.t0: float | None = None  # the state time it started at


class Session:
    """One trial's program, on its own thread, taking turns with ``act()``. It is the robot the primitives see."""

    def __init__(
        self,
        source: str,
        perception: Perception,
        bases: dict[str, Sequence[float]],
        table_top: float,
        dt: float,
        hold_s: float,
        think_s: float,
    ) -> None:
        self.bases = bases
        self._dt, self._hold_s, self._think_s = dt, hold_s, think_s
        self._cond = threading.Condition()
        self._plan: _Plan | None = None
        self._finished = False
        self._aborted = False
        self._finish_time: float | None = None
        self._q = {arm: np.array(READY, dtype=float) for arm in ARMS}
        self._grip = dict.fromkeys(ARMS, 1.0)
        self._last = dict.fromkeys(ARMS, np.r_[READY, 1.0])  # the action each arm holds
        self.skills = Skills(perception, self, table_top)
        self.outcome = sandbox.Outcome("running")
        self._source = source
        self._thread = threading.Thread(target=self._main, name="cap-program", daemon=True)
        self._started = False

    def abort(self) -> None:
        """Wake the program wherever it waits and make it stop."""
        with self._cond:
            self._aborted = True
            self._cond.notify_all()

    # -- the robot, for the program's thread -----------------------------------------------------------------

    def pose(self, arm: str, joints: Sequence[float], duration: float) -> None:
        """Move the arm to ``joints`` in joint space, from the target it holds, and return when it is there."""
        with self._cond:
            self._check_aborted()
            last = self._last[arm]
            plan = self._plan = _Plan(arm, JointMove(last[:6], joints, last[6], duration))
            self._cond.notify_all()
            while self._plan is plan:
                self._cond.wait()
                self._check_aborted()

    def play(self, arm: str, waypoints: Sequence[Waypoint]) -> None:
        with self._cond:
            self._check_aborted()
            # The fingers go on from the target they hold, not from their measured opening: on a held part those
            # differ by the squeeze (the target is closed, the opening the part's width), and a plan that started
            # from the opening would let go of the part for the first moments of each motion, the carry's too.
            arm_plan = ArmPlan(
                list(waypoints), self.bases[arm], q_start=self._q[arm], finger_start=self._last[arm][6] * FINGER_OPEN
            )
            plan = self._plan = _Plan(arm, arm_plan)
            self._cond.notify_all()
            while self._plan is plan:  # until step() has played it and cleared it
                self._cond.wait()
                self._check_aborted()

    def grip(self, arm: str) -> float:
        with self._cond:
            return self._grip[arm]

    def _check_aborted(self) -> None:
        if self._aborted:
            raise sandbox.ProgramAborted

    def _main(self) -> None:
        try:
            self.outcome = sandbox.run(self._source, self.skills.api())
        except sandbox.ProgramAborted:
            self.outcome = sandbox.Outcome("aborted")
        except BaseException as error:  # a bug here, not in the program: report it, don't hang the rollout
            self.outcome = sandbox.Outcome("error", f"{type(error).__name__}: {error}", trace=traceback.format_exc())
        if self.outcome.status in ("error", "rejected"):
            # The transcript keeps it too, but only at the trial's end: with hold_s = inf that is the episode's end.
            print(f"cap: the program stopped, {self.outcome.status}: {self.outcome.error}", file=sys.stderr, flush=True)
            if self.outcome.trace:
                print(self.outcome.trace, file=sys.stderr, flush=True)
        with self._cond:
            self._finished = True
            self._cond.notify_all()

    # -- the rollout's side ----------------------------------------------------------------------------------

    def step(self, observation: Observation) -> tuple[np.ndarray, bool]:
        """The 14-D action for this control step, and whether the trial is over. The program starts here, on the
        first observation: the rollout resets the policy before the embodiment, so at reset the simulator has not
        started yet (or still shows the last trial's objects)."""
        if not self._started:
            self._started = True
            self._thread.start()
        with self._cond:
            self._read(observation)
            waiting = self._plan is None and not self._finished
            if waiting and not self._cond.wait_for(lambda: self._plan is not None or self._finished, self._think_s):
                raise TimeoutError(f"the program neither moved nor ended in {self._think_s:.0f} s")
            stop = False
            if self._plan is not None:
                plan = self._plan
                if plan.t0 is None:
                    plan.t0 = float(observation.state_time)
                t = float(observation.state_time) + self._dt - plan.t0  # where the arm should be after this step
                self._last[plan.arm] = plan.plan.action7(t)[0]
                if t >= plan.plan.duration:
                    self._plan = None
                    self._cond.notify_all()
            else:
                if self._finish_time is None:
                    self._finish_time = float(observation.state_time)
                stop = float(observation.state_time) >= self._finish_time + self._hold_s
            return pack(*(self._last[arm] for arm in ARMS)), stop

    def _read(self, observation: Observation) -> None:
        for arm, seven in zip(ARMS, split(np.asarray(observation.state[STATE_KEY], dtype=float)), strict=True):
            self._q[arm], self._grip[arm] = np.array(seven[:6]), float(seven[6])


class CapPolicy(PolicyBase):
    """Plays the program in ``program`` (a file) with the perception ``perception`` builds for the embodiment."""

    def __init__(self, program: str | Path, perception: PerceptionFactory, hold_s: float = 2.0, think_s: float = 120.0):
        low, high = np.append(ik.LOWER, 0.0), np.append(ik.UPPER, 1.0)
        self.info = PolicyInfo(name="cap", action_space=action_box(pack(low, low), pack(high, high)))
        self.program = Path(program)
        self.hold_s, self.think_s = float(hold_s), float(think_s)
        self._factory = perception
        self._perception: Perception | None = None
        self._dt = 1.0 / CONTROL_HZ
        self._bases: dict[str, Sequence[float]] = {}
        self._table_top = 0.0
        self._session: Session | None = None
        self._trials = 0  # resets so far: the trial that starts next

    def bind(self, embodiment_info: Any) -> None:
        """Adopt the embodiment's control rate, rig (arm bases) and table, and build its perception."""
        if embodiment_info.control_hz:
            self._dt = 1.0 / float(embodiment_info.control_hz)
        task = task_file.lookup(embodiment_info.environment_id)
        if task is None:
            raise ValueError("the cap policy plays on the embodiment of a task file: run with -E task=<file.py>")
        self._bases = (
            dict(station.BASES) if task.scene == "station" else {"left": LEFT_BASE_POS, "right": RIGHT_BASE_POS}
        )
        self._table_top = task.table_top
        self._perception = self._factory(embodiment_info)

    def reset(self, scene: Any) -> None:
        if self._perception is None:
            raise RuntimeError("the policy was not bound to an embodiment")
        if self._session is not None:
            self._session.abort()
        if isinstance(self._perception, PerTrial):
            self._perception.start_trial(self._trials)
        self._trials += 1
        self._session = Session(
            self.program.read_text(),
            self._perception,
            self._bases,
            self._table_top,
            self._dt,
            self.hold_s,
            self.think_s,
        )

    def act(self, observation: Observation) -> ActionChunk:
        if self._session is None:
            raise RuntimeError("act() before reset()")
        data, stop = self._session.step(observation)
        meta = {"request_stop": True} if stop else {}
        return ActionChunk(actions=[Action(data=data, meta=meta)], control_hz=1.0 / self._dt)

    def transcript(self) -> Any | None:
        """The primitives' calls and what the program did, for the trial's log. ``audited`` says whether the calls
        carry perception's checked answers (``seen``, :class:`~phd_cap.cap.perception.Audited`)."""
        if self._session is None:
            return None
        outcome = self._session.outcome
        return {
            "program": self.program.name,
            "status": outcome.status,
            "error": outcome.error,
            "output": outcome.output,
            "calls": self._session.skills.trace,
            "calls_not_recorded": self._session.skills.dropped,
            "audited": isinstance(self._perception, Audited),
        }

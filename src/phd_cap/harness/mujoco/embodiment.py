# The two parts marked "from yam_arena" are the same as in yam-isaac-lab-arena's inspect_embodiment.py. Most of that
# repository is ported from YAM-inspect-Isaac by Thomas Pierson. Neither has a licence yet, so the MIT licence of this
# one does not cover those parts. The README has the links.
"""Inspect Robots embodiment ``yam_mujoco``: the bimanual YAM and a task file's scene in MuJoCo, on this Mac.

    inspect-robots run --task phd_cap ... --embodiment yam_mujoco -E task=demo.py --policy yam_scripted

The contract of Isaac Lab-Arena's ``yam_arena`` (``yam_arena.inspect_embodiment``), so the same policies, task files
and ``-E`` flags run on both:

- images ``top_cam``, ``left_cam`` and ``right_cam``, RGB uint8, ``cam_height`` x ``cam_width``, through the rig's
  calibrated lenses. Isaac Sim renders 640x360 and resizes, and rendering at the final size through the same lens
  gives the same view.
- state ``joint_pos``: 14-D ``[left j0..j5, left gripper, right j0..j5, right gripper]``, joints in rad, grippers
  normalized (0 closed, 1 open).
- action: the same 14-D layout as absolute joint targets, clipped to the URDF's limits, held for one control period.
- ``-E task=file.py`` (required), ``-E object_jitter`` (m, default 0.03) and ``-E control_hz``. A seed gives the same
  layout as on ``yam_arena``: the same generator shifts the same objects in the same order, and the task file's
  ``YAW_JITTER`` turns them as ``phd_cap.harness.jitter`` turns them there. yam_arena's Isaac Sim flags (``scene``,
  ``headless``, ``device``, ``wrist_cam_mount``) are accepted and change nothing here.
- a task file's ``success()`` (held for its ``SUCCESS_HOLD_S``), ``score()`` and ``distance()``, scored as
  ``yam_arena`` scores them.

A reset puts the arms at READY with the grippers open and every object back (free ones shifted and turned when seeded),
then holds READY for 0.5 s so the objects settle. Physics: MuJoCo at 500 Hz (:mod:`phd_cap.harness.mujoco.model`).

The environment id names MuJoCo and the rig (``mujoco-yam-bimanual-station-calibrated-task-<file>``), so a log says
which simulator ran, and ``yam_scripted`` finds the station's arm bases and the task file in it, as on ``yam_arena``.

``-E viewer=true`` opens MuJoCo's viewer through the rig's top camera (``top_cam``) and paces the run to real time so
it can be watched (``scripts/local.sh --viewer``). In the window, ``[`` and ``]`` step through the other cameras (the
wrists') and Esc frees the view. It changes nothing the policy sees. On macOS the viewer needs the process started by
``mjpython``. Closing the window lets the run go on without it.

Importing this module loads no MuJoCo: the model is built on the first reset.
"""

from __future__ import annotations

import os
import re
import sys
import time
from importlib.metadata import PackageNotFoundError, version
from typing import Any

import numpy as np
from inspect_robots import Scene
from inspect_robots.embodiment import PRIVILEGED_SUCCESS, RESETTABLE, SEEDABLE, EmbodimentBase, EmbodimentInfo
from inspect_robots.types import Observation, StepResult
from inspect_robots_yam.config import DEFAULT_CAMERAS, action_box, observation_space
from inspect_robots_yam.packing import STATE_KEY, pack, split
from yam_arena import ik, station, task_file
from yam_arena.constants import ARM_JOINTS, CONTROL_HZ, FINGER_JOINTS, FINGER_OPEN, READY
from yam_arena.inspect_embodiment import JOINT_GUIDE, ROOM_DOCS
from yam_arena.rig import TABLETOP

from phd_cap.harness import jitter
from phd_cap.harness.mujoco import model as mjcf

NAME = "yam_mujoco"
SETTLE_S = 0.5  # yam_arena's: hold READY this long after a reset, so the objects settle
OBJECT_JITTER = 0.03  # m, yam_arena's default
ARMS = mjcf.ARMS


def load_mujoco() -> Any:
    """MuJoCo, rendering offscreen through CGL on macOS: it needs no window and no main thread (GLFW needs both)."""
    if sys.platform == "darwin":
        os.environ.setdefault("MUJOCO_GL", "cgl")
    try:
        import mujoco
    except ImportError as error:
        raise ImportError("yam_mujoco needs MuJoCo, the dependency group mujoco: run uv sync") from error
    return mujoco


def _simulator() -> str:
    try:
        return f"MuJoCo {version('mujoco')}"
    except PackageNotFoundError:
        return "MuJoCo"


def environment_id(rig_name: str, task: task_file.TaskFile) -> str:
    return f"mujoco-yam-bimanual-{rig_name}-task-{task.name}"


def _open_viewer(mujoco: Any, m: Any, d: Any) -> Any:
    """MuJoCo's passive viewer, through the rig's top camera (``top_cam``, what the policy sees from above)."""
    import mujoco.viewer

    try:
        viewer = mujoco.viewer.launch_passive(m, d, show_left_ui=False, show_right_ui=False)
    except RuntimeError as error:  # macOS: "launch_passive requires that the Python script be run under mjpython"
        raise RuntimeError(f"-E viewer=true: {error}. Run through scripts/local.sh --viewer") from error
    with viewer.lock():
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
        viewer.cam.fixedcamid = m.camera("top_cam").id
    return viewer


class YamMujocoEmbodiment(EmbodimentBase):
    """The bimanual YAM in MuJoCo with a task file's objects, observed through the rig's three cameras."""

    def __init__(
        self,
        *,
        task: str | None = None,
        cam_height: int = 224,
        cam_width: int = 224,
        control_hz: float = CONTROL_HZ,
        top_cam: str | None = None,
        object_jitter: float = OBJECT_JITTER,
        viewer: bool = False,
        scene: str | None = None,
        headless: bool = True,  # yam_arena's Isaac Sim flags: accepted so the instance's -E flags run unchanged
        device: str = "cpu",
        wrist_cam_mount: str = "link",
    ) -> None:
        if not task:
            raise ValueError(f"{NAME} runs a task file: -E task=<file.py>")
        self.task = task_file.load(task)
        if scene not in (None, self.task.scene):
            raise ValueError(f"{self.task.path.name} sets SCENE={self.task.scene!r}: drop -E scene={scene}")
        if top_cam is not None and self.task.scene != "station":
            raise ValueError("top_cam applies to the station")
        self.object_jitter = float(object_jitter)
        if not self.object_jitter >= 0:
            raise ValueError(f"object_jitter must be >= 0 metres, got {object_jitter!r}")
        self.cam_height, self.cam_width = int(cam_height), int(cam_width)
        self.rig = station.rig(top_cam or "calibrated") if self.task.scene == "station" else TABLETOP
        low, high = np.append(ik.LOWER, 0.0), np.append(ik.UPPER, 1.0)  # the URDF's limits, as yam_arena's
        self._low, self._high = pack(low, low), pack(high, high)
        room, found = re.subn(r"Isaac Lab-Arena [\w.]+, PhysX", _simulator(), ROOM_DOCS[self.task.scene])
        if not found:  # yam_arena reworded its docs: they would tell the policy it runs in PhysX
            raise RuntimeError("yam_arena's ROOM_DOCS no longer name Isaac Lab-Arena and PhysX: update yam_mujoco")
        self.info = EmbodimentInfo(
            name=NAME,
            action_space=action_box(self._low, self._high),
            observation_space=observation_space(self.cam_height, self.cam_width, DEFAULT_CAMERAS),
            control_hz=float(control_hz),
            is_simulated=True,
            capabilities=frozenset(
                {SEEDABLE, RESETTABLE} | ({PRIVILEGED_SUCCESS} if self.task.success is not None else set())
            ),
            docs="\n\n".join(d for d in (JOINT_GUIDE, room, self.task.docs) if d),
            environment_id=environment_id(self.rig.name, self.task),
            environment_revision=self.task.sha256[:12],
        )
        task_file.register(self.info.environment_id, self.task)
        self._mj: Any = None
        self._model: Any = None
        self._data: Any = None
        self._renderer: Any = None
        self.viewer = bool(viewer)
        self._viewer: Any = None
        self._wall0 = 0.0  # wall-clock time of the episode's start, for the viewer's real-time pacing
        self._bounds: dict[str, mjcf.Bounds] = {}
        self._instruction: str | None = None
        self._t = 0.0
        self._held = 0  # consecutive control steps the task's success() has held
        self._best_score = 0.0  # the best its score() has reached this episode

    # -- the simulation ----------------------------------------------------------------------------------------------

    def _ensure_sim(self) -> None:
        if self._model is not None:
            return
        mujoco = self._mj = load_mujoco()
        built = mjcf.build(self.task, self.rig, (self.cam_width, self.cam_height))
        m = self._model = mujoco.MjModel.from_xml_string(built.xml)
        self._data = mujoco.MjData(m)
        self._bounds = built.bounds
        self.decimation = max(1, round(1.0 / (self.info.control_hz * m.opt.timestep)))
        self.step_dt = self.decimation * m.opt.timestep
        joint = {name: m.joint(name) for name in (f"{s}_{j}" for s in ARMS for j in (*ARM_JOINTS, *FINGER_JOINTS))}
        self._arm_q = {s: np.array([joint[f"{s}_{j}"].qposadr[0] for j in ARM_JOINTS]) for s in ARMS}
        self._finger_q = {s: np.array([joint[f"{s}_{j}"].qposadr[0] for j in FINGER_JOINTS]) for s in ARMS}
        self._arm_u = {s: np.array([m.actuator(f"{s}_{j}").id for j in ARM_JOINTS]) for s in ARMS}
        self._finger_u = {s: np.array([m.actuator(f"{s}_{j}").id for j in FINGER_JOINTS]) for s in ARMS}
        self._body = {name: m.body(name).id for name in self.task.names}
        self._free = {name: m.joint(name).qposadr[0] for name in built.free}
        for name, damping in built.angular_damping.items():
            dof = m.joint(name).dofadr[0]
            m.dof_damping[dof + 3 : dof + 6] = damping  # a free joint's rotations, about its body's axes
        if self.viewer:
            self._viewer = _open_viewer(mujoco, m, self._data)

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
        if self._viewer is not None:
            self._viewer.close()
        self._renderer = self._viewer = self._model = self._data = None

    def _show(self) -> None:
        """Draw the step in the viewer, if it is open, once the wall clock has caught up with the simulation."""
        if self._viewer is None or not self._viewer.is_running():
            return
        time.sleep(max(0.0, self._wall0 + self._t - time.perf_counter()))
        self._viewer.sync()

    # -- the embodiment contract ---------------------------------------------------------------------------------------

    def reset(self, scene: Scene, *, seed: int | None = None) -> Observation:
        """Arms at READY with the grippers open, every object back (free ones shifted and turned if seeded), then
        settle."""
        self._ensure_sim()
        mujoco, m, d = self._mj, self._model, self._data
        self._instruction = scene.instruction
        self._held, self._best_score = 0, 0.0
        mujoco.mj_resetData(m, d)  # every object back at its pose in the model (qpos0)
        for side in ARMS:
            d.qpos[self._arm_q[side]] = READY
            d.qpos[self._finger_q[side]] = FINGER_OPEN
        if seed is not None and self.object_jitter > 0:
            rng = np.random.default_rng(seed)  # as yam_arena: one draw per free object, in the task file's order
            yaws = jitter.draws(self.task, seed)  # and the turns, as phd_cap.harness.jitter adds them there
            for name in self.task.free_objects:
                adr = self._free[name]
                d.qpos[adr : adr + 2] += rng.uniform(-self.object_jitter, self.object_jitter, size=2)
                if yaws[name]:
                    w, x, y, z = d.qpos[adr + 3 : adr + 7]  # a free joint's orientation, w first
                    x, y, z, w = jitter.turn_xyzw((x, y, z, w), yaws[name])
                    d.qpos[adr + 3 : adr + 7] = (w, x, y, z)
        self._command(pack(np.r_[READY, 1.0], np.r_[READY, 1.0]))
        mujoco.mj_forward(m, d)
        for _ in range(max(1, round(SETTLE_S / self.step_dt))):
            mujoco.mj_step(m, d, nstep=self.decimation)
        self._t = 0.0
        self._wall0 = time.perf_counter()
        self._show()
        return self._observation()

    def step(self, action: Any) -> StepResult:
        """Hold the 14-D absolute joint target for one control period."""
        target = np.clip(np.asarray(action.data, dtype=np.float64).reshape(-1), self._low, self._high)
        self._command(target)
        self._mj.mj_step(self._model, self._data, nstep=self.decimation)
        self._t += self.step_dt
        self._show()
        return self._task_step()

    # -- reading the world ---------------------------------------------------------------------------------------------

    def object_states(self) -> dict[str, task_file.ObjectState]:
        """Each object's bounding-box centre, orientation, velocities and world-aligned bounds, as yam_arena's."""
        mujoco, m, d = self._mj, self._model, self._data
        out = {}
        velocity = np.zeros(6)
        for name in self.task.names:
            body = self._body[name]
            bounds = self._bounds[name]
            points = d.xpos[body] + bounds.points @ d.xmat[body].reshape(3, 3).T
            low, high = points.min(axis=0) - bounds.radius, points.max(axis=0) + bounds.radius
            w, x, y, z = d.xquat[body]
            if name in self._free:
                mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, body, velocity, 0)  # world frame
                ang, lin = velocity[:3].copy(), velocity[3:].copy()
            else:
                ang = lin = np.zeros(3)
            out[name] = task_file.ObjectState(
                pos=(low + high) / 2, quat_xyzw=np.array([x, y, z, w]), lin_vel=lin, ang_vel=ang, low=low, high=high
            )
        return out

    # -- internals ---------------------------------------------------------------------------------------------------

    def _command(self, target: np.ndarray) -> None:
        """Set the servos to a 14-D target already within the limits (grippers 0..1)."""
        d = self._data
        for side, seven in zip(ARMS, split(target), strict=True):
            d.ctrl[self._arm_u[side]] = seven[:6]
            d.ctrl[self._finger_u[side]] = seven[6] * FINGER_OPEN

    def _task_step(self) -> StepResult:
        """yam_arena's scoring: success() must hold for SUCCESS_HOLD_S, distance() and score() go in ``info``."""
        task = self.task
        states = self.object_states()
        # from yam_arena, to the end of the method
        info: dict[str, Any] = {}
        success = False
        if task.success is not None:
            self._held = self._held + 1 if task.success(states) else 0
            success = self._held >= max(1, round(task.success_hold_s * self.info.control_hz))
            info["success"] = success
        if task.distance is not None:
            info["distance"] = float(task.distance(states))
        if task.score is not None:
            now = min(max(float(task.score(states)), 0.0), 1.0)
            self._best_score = max(self._best_score, now)
            info["score"] = self._best_score if task.score_over == "best" else now
        return StepResult(
            observation=self._observation(),
            terminated=success,
            termination_reason="success" if success else None,
            info=info,
        )

    def _observation(self) -> Observation:
        if self._renderer is None:
            self._renderer = self._mj.Renderer(self._model, height=self.cam_height, width=self.cam_width)
        images = {}
        for name in DEFAULT_CAMERAS:
            self._renderer.update_scene(self._data, camera=name)
            images[name] = self._renderer.render().copy()
        d = self._data
        per_arm = []
        for side in ARMS:
            grip = float(np.clip(d.qpos[self._finger_q[side]].mean() / FINGER_OPEN, 0.0, 1.0))
            per_arm.append(np.append(d.qpos[self._arm_q[side]].astype(np.float64), grip))
        # from yam_arena, to the end of the method
        return Observation(
            images=images,
            state={STATE_KEY: pack(*per_arm)},
            instruction=self._instruction,
            image_times=dict.fromkeys(images, self._t),
            state_time=self._t,
        )


def yam_mujoco_embodiment(**kwargs: Any) -> YamMujocoEmbodiment:
    """Embodiment ``yam_mujoco``: ``-E task=file.py`` (required), ``-E object_jitter=0`` for the fixed layout,
    yam_arena's ``cam_height``, ``cam_width``, ``control_hz`` and ``top_cam``, and ``-E viewer=true`` to watch it."""
    return YamMujocoEmbodiment(**kwargs)

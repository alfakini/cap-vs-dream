"""Embodiment ``yam_arena_rec``: the ``yam_arena`` embodiment of a task file, plus a record of the objects.

It only reads: physics, rendering, scoring and the observations are the stock embodiment's. After every step it
publishes the objects' exact states (:func:`live_states`, which ``oracle`` reads), and every ``trace_every`` steps it
puts their positions in the step's ``info["objects"]``, so a trial's log shows where everything went. CaP runs on it.
Dream-1 runs on the stock ``yam_arena``.

With ``-E frame_width=1280 -E frame_height=720`` it renders the three cameras at that size instead of yam_arena's
640x360, and every observation is still resized to ``cam_width`` x ``cam_height``, as on the stock embodiment.
:func:`live_frames` then gives each camera's latest image at the render size, with the camera's world pose and
intrinsics at that moment, for ``vision`` (``harness.capture`` reads them now), copied from the GPU only when asked
for. The larger render still costs on every step, asked or not: the stock observation copies and resizes each camera's
full image, and a step takes about 15% longer at 1280x720 than at 640x360 (``scripts/capture.sh``'s timings).
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import sys
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from inspect_robots import Scene
from inspect_robots.types import Observation, StepResult
from inspect_robots_yam.config import DEFAULT_CAMERAS  # the cameras yam_arena renders and observes
from yam_arena.inspect_embodiment import YamArenaEmbodiment
from yam_arena.task_file import ObjectState

from phd_cap.harness.hooks import when_imported

NAME = "yam_arena_rec"
TRACE_EVERY = 20  # steps: one second at 20 Hz
ARMS_MODULE = "yam_arena.embodiment"  # where yam_arena builds the arms and their cameras (it needs Isaac Sim)

_LIVE: dict[str, YamArenaRecEmbodiment] = {}  # by environment id: the embodiment that last reset it, until it closes


@dataclass(frozen=True, eq=False)
class Frame:
    """One camera's latest image at its render size, and the camera as it was when it took it."""

    rgb: np.ndarray  # (height, width, 3) uint8
    pos: np.ndarray  # (3,) the optical centre in the world frame, metres
    rot_xyzw: np.ndarray  # (4,) the camera's orientation, ROS optical convention: +z forward, +x right, +y down
    k: np.ndarray  # (3, 3) the intrinsics at the render size


def _live(environment_id: str) -> YamArenaRecEmbodiment:
    try:
        return _LIVE[environment_id]
    except KeyError:
        raise LookupError(f"no {NAME} embodiment has published states for {environment_id!r}") from None


def live_states(environment_id: str) -> Mapping[str, ObjectState]:
    """Each object's state after the latest step (or reset) of the embodiment with this environment id."""
    return _live(environment_id).states


def live_frames(environment_id: str) -> Mapping[str, Frame]:
    """Each camera's image as the latest step (or reset) of the embodiment with this environment id rendered it. The
    embodiment copies them on the simulator's thread after each step: the CaP policy's program asks from a thread of
    its own, and Isaac's cameras are not to be read from there (one raised "Operation not permitted" in a pilot)."""
    emb = _live(environment_id)
    if emb.frame_size is None:
        raise LookupError(f"the {NAME} embodiment of {environment_id!r} has no -E frame_width: it publishes no frames")
    return emb.frames()


class YamArenaRecEmbodiment(YamArenaEmbodiment):
    """``yam_arena`` with ``-E task=file.py`` (required), publishing the task's objects as it steps."""

    def __init__(
        self,
        *,
        trace_every: int = TRACE_EVERY,
        frame_width: int | None = None,
        frame_height: int | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        if self.task is None:
            raise ValueError(f"{NAME} needs a task file: -E task=<file.py>")
        self.trace_every = int(trace_every)
        if self.trace_every < 1:
            raise ValueError(f"trace_every must be a positive number of steps, got {trace_every!r}")
        if (frame_width is None) != (frame_height is None):
            raise ValueError("give frame_width and frame_height together")
        self.frame_size = None if frame_width is None else (int(frame_width), int(frame_height))
        if self.frame_size is not None and min(self.frame_size) < 1:
            raise ValueError(f"frame_width and frame_height must be positive, got {self.frame_size}")
        self.info = dataclasses.replace(self.info, name=NAME)
        self._steps = 0
        self.states: Mapping[str, ObjectState] = {}  # after the latest step or reset
        self._frames: dict[str, Frame] = {}  # likewise, with a render size

    def _ensure_sim(self, goal: Any) -> None:
        if self.frame_size is None:
            return super()._ensure_sim(goal)
        with render_size(*self.frame_size):
            return super()._ensure_sim(goal)

    def frames(self) -> dict[str, Frame]:
        """Each camera's image at the render size after the latest step or reset, with its pose and intrinsics."""
        return dict(self._frames)

    def _read_frames(self) -> dict[str, Frame]:
        cameras = {}
        for name in DEFAULT_CAMERAS:
            data = self._base.scene[name].data
            cameras[name] = Frame(
                rgb=np.ascontiguousarray(_numpy(data.output["rgb"])[0, ..., :3], dtype=np.uint8),
                pos=_numpy(data.pos_w)[0].astype(float),
                rot_xyzw=_numpy(data.quat_w_ros)[0].astype(float),  # warp's quaternions are (x, y, z, w)
                k=_numpy(data.intrinsic_matrices)[0].astype(float),
            )
        return cameras

    def close(self) -> None:
        if _LIVE.get(self.info.environment_id) is self:  # its simulator is gone: nothing more to read
            del _LIVE[self.info.environment_id]
        super().close()

    def _read_states(self) -> Mapping[str, ObjectState]:
        from yam_arena.scene import object_states  # needs the simulator, which starts on the first reset

        return object_states(self._env, self.task.names)

    def _publish(self) -> Mapping[str, ObjectState]:
        self.states = self._read_states()
        if self.frame_size is not None:
            self._frames = self._read_frames()
        _LIVE[self.info.environment_id] = self
        return self.states

    def reset(self, scene: Scene, *, seed: int | None = None) -> Observation:
        observation = super().reset(scene, seed=seed)
        self._steps = 0
        self._publish()
        return observation

    def step(self, action: Any) -> StepResult:
        result = super().step(action)
        self._steps += 1
        states = self._publish()
        if self._steps % self.trace_every:
            return result
        free = self.task.free_objects
        objects = {name: [round(float(v), 4) for v in states[name].pos] for name in free}
        return dataclasses.replace(result, info={**result.info, "objects": objects})


def yam_arena_rec_embodiment(**kwargs: Any) -> YamArenaRecEmbodiment:
    """Embodiment ``yam_arena_rec``: ``-E task=file.py``, ``-E trace_every=20``, ``-E frame_width=1280 -E
    frame_height=720`` and the stock embodiment's options."""
    return YamArenaRecEmbodiment(**kwargs)


def _numpy(value: Any) -> np.ndarray:
    """A camera buffer (Isaac Lab's ProxyArray, a torch tensor or an array) as a NumPy array on the CPU."""
    value = value.torch if hasattr(value, "torch") else value
    return value.detach().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)


@contextlib.contextmanager
def render_size(width: int, height: int) -> Iterator[None]:
    """While it lasts, yam_arena builds its arms' cameras at ``width`` x ``height``. yam_arena's sim start builds them
    with no size, so they get its 640x360, and their module needs Isaac Sim, which that same start launches: it is
    patched as it is imported (or now, if it is), and put back on the way out."""

    def sized(module: Any) -> None:
        module.BimanualYamEmbodiment = functools.partial(
            module.BimanualYamEmbodiment, cam_width=width, cam_height=height
        )

    stop_waiting = when_imported(ARMS_MODULE, sized)
    try:
        yield
    finally:
        stop_waiting()
        module = sys.modules.get(ARMS_MODULE)
        if module is not None and isinstance(module.BimanualYamEmbodiment, functools.partial):
            module.BimanualYamEmbodiment = module.BimanualYamEmbodiment.func

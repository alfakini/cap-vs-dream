"""Yaw jitter: a seeded reset also turns every loose part of a task file about the vertical, besides shifting it.

yam_arena's seeded reset shifts each loose object (a task file's objects with a mass) by up to ``-E object_jitter`` in
x and y, and never turns one. A task file that sets ``YAW_JITTER`` (radians) gets its loose parts turned as well, each
by a turn drawn uniformly within that many radians either way, from how the task file lays it:

    YAW_JITTER = math.pi                                 # every loose part, any way round
    YAW_JITTER = {"battery": math.pi, "relay": 0.5}      # those parts only, the others never turn

The turns come from their own generator, ``numpy.random.default_rng([seed, 1])``, one draw per loose object in the task
file's order (scaled by its range, so a part's turn does not depend on the others' ranges). yam_arena draws its shifts
from ``default_rng(seed)``, which this leaves alone, so a seed shifts every part as it did before. Like the shift, the
turn needs a seed and ``object_jitter`` > 0: the scripted demo's fixed layout (``object_jitter=0``) stays fixed.

Importing this module hooks ``yam_arena.inspect_embodiment.YamArenaEmbodiment.reset``, on the class, so both
``yam_arena`` (Dream-1) and its subclass ``yam_arena_rec`` (CaP) turn the parts, without changing yam_arena: when that
module is imported, or now if it already is. Every task file imports it. Its reset writes each shifted pose and then
steps the simulation to let the objects settle: the hook writes each part's pose once more just before the first of
those steps, the same shift (drawn again from the same seed) and the turn, about the vertical through the part's
origin. The MuJoCo twin (``phd_cap.harness.mujoco.embodiment``) turns its parts the same way.

Isaac Lab 3 poses are ``(x, y, z, qx, qy, qz, qw)``, as yam_arena reads them (``yam_arena.scene.object_states``).
Pure Python at import time: the simulator is reached only through the embodiment's own attributes.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np

from phd_cap.harness.hooks import when_imported

__all__ = ["draws", "ranges", "turn_xyzw"]

ATTRIBUTE = "YAW_JITTER"


def _module(task: Any) -> Any:
    return getattr(task, "module", task)  # a TaskFile, or the task file's module


def ranges(task: Any) -> dict[str, float]:
    """Each loose object of ``task`` (a ``TaskFile`` or a task file's module) and how far its resets turn it either
    way (rad), from its ``YAW_JITTER``: 0 for an object it does not list. Raises for a range that is not a number in
    [0, pi] or an object that is not loose."""
    module = _module(task)
    free = [o.name for o in module.OBJECTS if o.free]
    given = getattr(module, ATTRIBUTE, 0.0)
    if isinstance(given, Mapping):
        unknown = sorted(set(given) - set(free))
        if unknown:
            raise ValueError(f"{ATTRIBUTE} turns {unknown}, which are not loose objects of the task")
        out = {name: float(given.get(name, 0.0)) for name in free}
    else:
        out = dict.fromkeys(free, float(given))
    bad = sorted(name for name, r in out.items() if not 0.0 <= r <= math.pi)
    if bad:
        raise ValueError(f"{ATTRIBUTE} must be in [0, pi] radians, not for {bad}")
    return out


def draws(task: Any, seed: int) -> dict[str, float]:
    """The turn (rad) a reset with ``seed`` gives each loose object of ``task``: one draw per loose object, in the
    task file's order, from ``default_rng([seed, 1])``, scaled by its range."""
    rng = np.random.default_rng([int(seed), 1])
    return {name: float(rng.uniform(-1.0, 1.0)) * spread for name, spread in ranges(task).items()}


def turn_xyzw(quat_xyzw: Any, yaw: float) -> np.ndarray:
    """The orientation ``quat_xyzw`` (x, y, z, w, or an array of them along the last axis) turned ``yaw`` about the
    world's vertical: the yaw's quaternion times it."""
    q = np.asarray(quat_xyzw, dtype=float)
    c, s = math.cos(yaw / 2), math.sin(yaw / 2)
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack([c * x - s * y, c * y + s * x, c * z + s * w, c * w - s * z], axis=-1)


# -- the hook on yam_arena's reset -------------------------------------------------------------------------------------


class _TurnFirst:
    """Stands in for the embodiment's env during its reset: the first ``step`` runs ``turn`` before it steps."""

    def __init__(self, env: Any, turn: Callable[[], None]) -> None:
        self._env, self._turn = env, turn

    def step(self, *args: Any, **kwargs: Any) -> Any:
        if self._turn is not None:
            turn, self._turn = self._turn, None
            turn()
        return self._env.step(*args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._env, name)


def _write_turns(emb: Any, seed: int, yaws: Mapping[str, float]) -> None:
    """Write each turned part's pose: its default pose, yam_arena's shift for ``seed`` and its turn."""
    torch, base = emb._torch, emb._base
    rng = np.random.default_rng(seed)  # yam_arena's shifts, drawn again: one per loose object, in the same order
    for name in emb._free_objects:
        shift = rng.uniform(-emb.object_jitter, emb.object_jitter, size=2)
        if not yaws.get(name):
            continue
        obj = base.scene[name]
        pose = obj.data.default_root_pose.torch.clone()
        pose[:, :3] += base.scene.env_origins
        pose[:, :2] += torch.tensor(shift, dtype=pose.dtype, device=pose.device)
        turned = turn_xyzw(pose[:, 3:7].detach().cpu().numpy(), yaws[name])
        pose[:, 3:7] = torch.tensor(turned, dtype=pose.dtype, device=pose.device)
        obj.write_root_pose_to_sim_index(root_pose=pose)
        obj.write_root_velocity_to_sim_index(root_velocity=torch.zeros_like(obj.data.default_root_vel.torch))


def _patch(module: Any) -> None:
    cls = module.YamArenaEmbodiment
    if getattr(cls.reset, "turns_parts", False):
        return
    reset = cls.reset

    def reset_turning_parts(self, scene, *, seed: int | None = None):
        if self.task is None or seed is None or not self.object_jitter > 0:
            return reset(self, scene, seed=seed)
        yaws = draws(self.task, seed)
        if not any(yaws.values()):
            return reset(self, scene, seed=seed)
        self._ensure_sim(None)  # a task file's env (no station goal), which the reset's own call then finds built
        env = self._env
        self._env = _TurnFirst(env, lambda: _write_turns(self, seed, yaws))
        try:
            return reset(self, scene, seed=seed)
        finally:
            self._env = env

    reset_turning_parts.__doc__ = reset.__doc__
    reset_turning_parts.turns_parts = True  # type: ignore[attr-defined]
    cls.reset = reset_turning_parts


# Patched now if yam_arena.inspect_embodiment is imported, and as it is imported otherwise.
when_imported("yam_arena.inspect_embodiment", _patch)

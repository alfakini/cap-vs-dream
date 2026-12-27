"""The inspect-robots entry point of the ``cap`` policy (pyproject.toml). It wires the packages together, so this is
the one module that imports ``cap``, ``oracle`` and ``harness`` side by side.

- policy ``cap``: ``-P program=cap_oracle.py`` plays that file, relative to the folder the run starts in (the
  task's), with the oracle's perception. ``-P locate_noise=0.02`` puts every loose object off in x and y by a
  Gaussian error (that standard deviation, in metres) fixed for the trial, and ``-P noise_seed`` seeds it with each
  trial's index. ``-P perception=vision`` plays it with the vision perception instead: the camera frames
  ``yam_arena_rec`` publishes (it needs ``-E frame_width``, ``-E frame_height``), segmented by the SAM 3.1 service at
  ``-P sam_url`` (``scripts/sam3.sh start``, on the same machine). Its answers are checked against the exact state
  as it gives them (``oracle.audit``), for the trial's log only: the program sees the cameras' answers alone.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from yam_arena import task_file
from yam_arena.task_file import ObjectState, TaskFile

from phd_cap.cap.policy import CapPolicy
from phd_cap.harness.embodiment import live_frames, live_states
from phd_cap.oracle.audit import Audit
from phd_cap.oracle.perception import OraclePerception, kinds_of, names_of, shapes_of
from phd_cap.vision.camera import View
from phd_cap.vision.perception import VisionPerception
from phd_cap.vision.segment import Sam3Client

PERCEPTIONS = ("oracle", "vision")


def oracle_perception(
    task: TaskFile, states: Callable[[], Mapping[str, ObjectState]], noise: float = 0.0, seed: int = 0
) -> OraclePerception:
    """The oracle's perception of ``task``'s objects (their names, kinds and declared boxes), reading their states from
    ``states``. The fixed objects (no mass: the boxes) are never off."""
    fixed = [name for name in task.names if name not in task.free_objects]
    return OraclePerception(
        names_of(task), states, noise=noise, seed=seed, kinds=kinds_of(task), fixed=fixed, shapes=shapes_of(task)
    )


def vision_perception(environment_id: str, table_top: float, sam_url: str | None = None) -> VisionPerception:
    """The vision perception of the embodiment ``environment_id``: its published camera frames as views, and the SAM
    3.1 service at ``sam_url`` (Sam3Client's default when None)."""

    def frames() -> dict[str, View]:
        return {name: View.from_pose(f.rgb, f.pos, f.rot_xyzw, f.k) for name, f in live_frames(environment_id).items()}

    return VisionPerception(frames, Sam3Client(sam_url) if sam_url else Sam3Client(), table_top)


def cap_policy(
    program: str,
    locate_noise: float = 0.0,
    noise_seed: int = 0,
    perception: str = "oracle",
    sam_url: str | None = None,
    **kwargs: Any,
) -> CapPolicy:
    """Policy ``cap``: the program file ``program`` on the oracle's perception, or the vision perception's."""
    path = Path(program).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"no program {path}")
    if perception not in PERCEPTIONS:
        raise ValueError(f"perception must be one of {PERCEPTIONS}, got {perception!r}")

    def build(info: Any) -> OraclePerception | Audit:
        task = task_file.lookup(info.environment_id)
        if task is None:
            raise ValueError("the cap policy reads a task file's objects: run with -E task=<file.py>")

        def states() -> Mapping[str, ObjectState]:
            return live_states(info.environment_id)

        if perception == "vision":  # checked against the exact state, for the log: never shown to the program
            cameras = vision_perception(info.environment_id, task.table_top, sam_url)
            return Audit(cameras, oracle_perception(task, states))
        return oracle_perception(task, states, locate_noise, noise_seed)

    return CapPolicy(path, build, **kwargs)

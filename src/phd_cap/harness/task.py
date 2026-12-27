"""The inspect-robots task plugin ``phd_cap``: a run's task and trials carry our task's name (T1 to T6).

An ``--instruction`` run's task is ``adhoc`` and its one scene ``scene-0``, so every log was ``adhoc_<id>.json`` and
every trial ``scene-0-e<epoch>``, whatever the task. ``scripts/run.sh`` runs ``--task phd_cap -T name=T1 -T
instruction=... -T scorer=... -T max_steps=...`` instead (``phd_cap.harness.experiments``), and this builds the same
one-scene task under our name: the log says ``task: T1``, and its trials are ``T1-e0`` to ``T1-e9``. It is registered
in pyproject.toml (entry point group ``inspect_robots.tasks``), so the Arena venv needs ``scripts/sync.sh --install``
after that changes.

On the instance, inspect-robots lowercases the log's file name (``t1_<id>.json``) and percent-encodes capitals in frame
file names (``~f1~%541-e0~top_cam_000000.npy``). ``scripts/pull.sh`` renames what it copies to this Mac.

The scene has no ``init_seed``, like the ad hoc one: inspect-robots derives each trial's seed from ``--seed``, the
scene's ``init_seed`` and the epoch, so the layouts are those of an ``--instruction`` run with the same seed.

``-T trials=2,4,6`` replays those trials of a run with the same ``--seed`` (``scripts/run.sh --trials``): its epoch 0
gets trial 2's seed, and so its layout, epoch 1 trial 4's, and so on. It is how trials that errored are run again on
their own layouts. inspect-robots has no option to start at a later epoch, so :func:`replay` swaps the seed function
its eval loop calls, in this process only. The scene's metadata keeps the list (``{"trials": [2, 4, 6]}``), so the log
says which trials it replayed, and the analysis and ``scripts/pull.sh`` give its trials their replayed epochs.
"""

from __future__ import annotations

import importlib
from typing import Any

from inspect_robots.rollout import derive_seed
from inspect_robots.scene import Scene
from inspect_robots.task import Task

NAME = "phd_cap"  # the plugin's name for --task, as registered in pyproject.toml
# The module whose loop seeds each trial. Not ``inspect_robots.eval``: the package exports its eval() under that name.
EVAL_LOOP = importlib.import_module("inspect_robots.eval")


def phd_cap_task(name: str, instruction: str, scorer: str, max_steps: int, trials: Any = "") -> Task:
    """One scene named like the task, so a trial is ``<name>-e<epoch>``. With ``trials``, the run replays them."""
    chosen = parse_trials(trials)
    if chosen:
        replay(chosen)
    return Task(
        name=name,
        scenes=[Scene(id=name, instruction=instruction, metadata={"trials": chosen} if chosen else {})],
        scorer=scorer,
        max_steps=max_steps,
        metadata={"instruction": instruction},
    )


def parse_trials(trials: Any) -> list[int]:
    """``-T trials=2,4,6`` as inspect-robots passes it (``"2,4,6"``, or ``8`` for one trial) to ``[2, 4, 6]``."""
    text = str(trials).strip()
    if not text:
        return []
    try:
        chosen = [int(part) for part in text.split(",")]
    except ValueError:
        raise ValueError(f"trials={trials!r}: give epochs counted from 0, e.g. trials=2,4,6") from None
    if min(chosen) < 0 or len(set(chosen)) < len(chosen):
        raise ValueError(f"trials={trials!r}: each epoch once, counted from 0")
    return chosen


def replay(trials: list[int]) -> None:
    """Give epoch ``k`` of the runs in this process the seed of epoch ``trials[k]``: the same layout, as inspect-robots
    derives a trial's seed from ``--seed``, the scene's ``init_seed`` and the epoch. A run with more epochs than
    ``trials`` stops at the first one past them."""

    def replayed(eval_seed: int | None, scene_seed: int | None, epoch: int) -> int:
        if epoch >= len(trials):
            raise ValueError(f"epoch {epoch} is past the {len(trials)} trial(s) to replay: run --epochs {len(trials)}")
        return derive_seed(eval_seed, scene_seed, trials[epoch])

    EVAL_LOOP.derive_seed = replayed

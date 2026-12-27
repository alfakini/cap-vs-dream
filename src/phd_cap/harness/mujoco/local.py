"""A run of ``tasks/experiments.toml`` in MuJoCo on this Mac, for ``scripts/local.sh``.

    uv run python -m phd_cap.harness.mujoco.local T1 demo [--epochs N] [--seed S] [--tag T]

The command is the instance's, as ``phd_cap.harness.experiments`` builds it for ``scripts/run.sh``, with each
embodiment replaced by its MuJoCo twin (``yam_arena`` by ``yam_mujoco``). Every other flag stays, so a task file,
policy and seed run the same way locally. Its logs go to ``tasks/<task>/logs-mujoco/<condition>[-<tag>]``, beside
the instance's ``logs/``, which the analysis and ``results.csv`` read: MuJoCo's contacts are not PhysX's, so a local
run checks code, not success rates. A run that spends Dream-1 credits has no local twin: Dream-1 runs on the instance.

It prints one JSON object: the run's name, the folder to run in (``cwd``, relative to the repository), its log
folder (``log_dir``, and ``logs`` relative to the repository), the embodiment, the command as a list (``argv``) and
as one line (``command``), and the number of trials.
"""

from __future__ import annotations

import argparse
import json
import shlex
import sys
from pathlib import Path, PurePosixPath
from typing import Any

from phd_cap.harness.experiments import Run, load, paid, resolve
from phd_cap.harness.runs import REPO_ROOT, parse_name

# Each embodiment the instance runs, and its twin in MuJoCo: the same contract and flags.
TWINS = {"yam_arena": "yam_mujoco"}
LOGS = "logs-mujoco"  # beside each task's logs/


def logs_dir(name: str, root: Path = REPO_ROOT) -> Path:
    """Where a local run keeps its logs: ``tasks/<task>/logs-mujoco/<condition>[-<tag>]``."""
    task, condition, tag = parse_name(name)
    return root / "tasks" / task / LOGS / "-".join(part for part in (condition, tag) if part)


def plan(run: Run, root: Path = REPO_ROOT) -> dict[str, Any]:
    """The local run of ``run``: its command with the embodiment's twin and no Live View, logging under ``root``."""
    if paid(run.policy):
        raise ValueError(f"{run.name} spends Dream-1 credits: it runs on the instance only (scripts/run.sh)")
    if run.embodiment not in TWINS:
        raise ValueError(f"{run.name}: embodiment {run.embodiment} has no MuJoCo twin (twins: {TWINS})")
    twin = run.model_copy(update={"embodiment": TWINS[run.embodiment], "live_view": False})
    log_dir = logs_dir(run.name, root)
    argv = [*twin.argv(), "--log-dir", str(log_dir)]
    return {
        "name": run.name,
        "cwd": str(PurePosixPath(run.file).parent),
        "log_dir": str(log_dir),
        "logs": str(log_dir.relative_to(root)),
        "embodiment": twin.embodiment,
        "argv": argv,
        "command": shlex.join(argv),
        "trials": run.epochs,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("task")
    parser.add_argument("condition")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--tag", default="")
    args = parser.parse_args(argv)
    try:
        run = resolve(
            load(),
            args.task,
            args.condition,
            epochs=args.epochs,
            seed=args.seed,
            tag=args.tag,
        )
        print(json.dumps(plan(run)))
    except KeyError as error:
        parser.exit(2, f"{error.args[0]}\n")
    except (ValueError, OSError) as error:  # pydantic's ValidationError and tomllib's TOMLDecodeError are ValueErrors
        parser.exit(2, f"{error}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())

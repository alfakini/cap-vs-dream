"""Run names and where their logs live. The standard library only, so the analysis needs nothing else from here.

A run's name is ``<task>-<condition>[-<tag>]``: its job name and log folder on the instance (``~/yam-eval/<name>``).
On this Mac its logs live with the task, in ``tasks/<task>/logs/<condition>[-<tag>]``. The name is also an argument
in the scripts' remote shell commands. Tasks and conditions have no "-", so the name splits back into its parts.
The scripts take a run as ``<task> <condition> [--tag T]``, the way ``scripts/run.sh`` does.

    uv run python -m phd_cap.harness.runs T1 dream [--tag T]            the run's log folder on this Mac
    uv run python -m phd_cap.harness.runs T1 dream [--tag T] --remote   on the instance, relative to its home
    uv run python -m phd_cap.harness.runs T1 dream [--tag T] --name     the run's name
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
TASKS = REPO_ROOT / "tasks"
REMOTE_LOGS = "yam-eval"  # under the instance's home

KEY = r"[A-Za-z0-9_]+"  # a task or condition
TAG = r"[A-Za-z0-9._-]+"
NAME = re.compile(rf"({KEY})-({KEY})(?:-({TAG}))?")


def parse_name(name: str) -> tuple[str, str, str]:
    """``<task>-<condition>[-<tag>]`` to (task, condition, tag), the tag "" when there is none."""
    match = NAME.fullmatch(name)
    if not match:
        raise ValueError(f"{name!r} is not a run name (<task>-<condition>[-<tag>])")
    return match[1], match[2], match[3] or ""


def run_name(task: str, condition: str, tag: str = "") -> str:
    """``<task>-<condition>[-<tag>]``, refused unless it splits back into the same parts."""
    name = "-".join(part for part in (task, condition, tag) if part)
    if parse_name(name) != (task, condition, tag):  # e.g. a condition with a "-" in it
        raise ValueError(f"{name!r} is not a run name (<task>-<condition>[-<tag>])")
    return name


def logs_dir(name: str, tasks: Path = TASKS) -> Path:
    """Where a run's logs go on this Mac: ``tasks/<task>/logs/<condition>[-<tag>]``."""
    task, condition, tag = parse_name(name)
    return tasks / task / "logs" / "-".join(part for part in (condition, tag) if part)


def logs_name(folder: Path) -> str:
    """The run name of a log folder made by :func:`logs_dir`."""
    name = f"{folder.parent.parent.name}-{folder.name}"
    parse_name(name)
    return name


def remote_logs(name: str) -> str:
    """Where a run's logs go on the instance, relative to its home: ``yam-eval/<name>``."""
    parse_name(name)
    return f"{REMOTE_LOGS}/{name}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("task")
    parser.add_argument("condition")
    parser.add_argument("--tag", default="")
    show = parser.add_mutually_exclusive_group()
    show.add_argument("--remote", action="store_true", help="the log folder on the instance, relative to its home")
    show.add_argument("--name", action="store_true", help="the run's name, <task>-<condition>[-<tag>]")
    args = parser.parse_args(argv)
    try:
        name = run_name(args.task, args.condition, args.tag)
    except ValueError as error:
        parser.exit(2, f"{error}\n")
    if args.name:
        print(name)
    elif args.remote:
        print(remote_logs(name))
    else:
        print(logs_dir(name))
    return 0


if __name__ == "__main__":
    sys.exit(main())

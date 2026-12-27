"""The experiments (``tasks/experiments.toml``) to inspect-robots runs. Plain Python: it runs on the Mac.

A task (T1 to T6) is a variant of the scene: a task file and an instruction. A condition is a policy with its options.
A run's settings are ``[defaults]``, then the task's, then the condition's, then the command line's, so every
condition of a task runs with the same flags except what a condition overrides on purpose (the demo's fixed layout).

A run is named ``<task>-<condition>[-<tag>]`` (``phd_cap.harness.runs``, which also places its logs).

    uv run python -m phd_cap.harness.experiments list
    uv run python -m phd_cap.harness.experiments plan T1 dream [--epochs 10] [--seed 0] [--tag T]
    uv run python -m phd_cap.harness.experiments plan T5 dream --trials 2,4,6 --tag retry

``plan`` prints one JSON object for ``scripts/run.sh``: the run's name, the folder to run in on the instance, the
command (its paths start at the instance's ``$HOME``), whether it loads ``~/.env`` and streams to Dream's Live View,
the Dream-1 requests it may spend and how long to wait.

``--trials 2,4,6`` replays those trials of the run with the same seed, on their layouts (``phd_cap.harness.task``): one
epoch per trial, under a tag of its own, as a run's folder holds one run. The tag ``retry`` is the one the report
reads (``phd_cap.analysis.report``): a retry run's trials stand for trials of the untagged run that errored.
"""

from __future__ import annotations

import argparse
import json
import math
import shlex
import sys
import tomllib
from pathlib import Path, PurePosixPath
from typing import Annotated, Any

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeInt,
    PositiveInt,
    StrictBool,
    StrictFloat,
    StrictInt,
    StrictStr,
    ValidationError,
)

from phd_cap.harness.runs import KEY, REPO_ROOT, TAG, TASKS, logs_dir, remote_logs, run_name

CONFIG = TASKS / "experiments.toml"
TASK_PLUGIN = "phd_cap"  # phd_cap.harness.task, registered in pyproject.toml: names the task and its trials after ours

# Dream-1 holds still for 32 steps, then asks for one 48-row chunk per 48 steps (inspect-robots-dream's defaults).
DREAM_PREROLL_STEPS = 32
DREAM_ROWS_PER_REQUEST = 48

Key = Annotated[str, Field(pattern=rf"^{KEY}$")]
Scalar = StrictBool | StrictInt | StrictFloat | StrictStr  # what a -P or -E value may be


class Table(BaseModel):
    """A table of tasks/experiments.toml: no unknown keys, and no type coercion ("false" is not a bool)."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


class Settings(Table):
    """What [defaults], a task and a condition may each set. A setting left out falls through to the level before."""

    embodiment: str | None = None
    scorer: str | None = None
    max_steps: PositiveInt | None = None
    epochs: PositiveInt | None = None
    seed: int | None = None
    embodiment_args: dict[str, Scalar] = {}
    policy_args: dict[str, Scalar] = {}


class TaskSettings(Settings):
    title: str = ""
    file: str | None = None  # the task file, relative to the repository root
    instruction: str | None = None


class ConditionSettings(Settings):
    policy: str | None = None
    file: str | None = None  # a file in the task's folder that replaces the task's own (the demo's)
    dotenv: bool | None = None  # load ~/.env on the instance
    live_view: bool | None = None  # run through inspect-robots-live, which streams Dream-1's frames to Live View


class Experiments(Table):
    defaults: Settings = Settings()
    tasks: dict[Key, TaskSettings] = {}
    conditions: dict[Key, ConditionSettings] = {}


def paid(policy: str | None) -> bool:
    """A policy that spends money besides instance time: Dream-1 spends Dream credits."""
    return policy == "dream"


class Run(Table):
    """One (task, condition, tag), every setting resolved."""

    task: Key  # e.g. "T1"
    condition: Key
    tag: Annotated[str, Field(pattern=rf"^({TAG})?$")] = ""
    file: str
    instruction: str
    policy: str
    embodiment: str
    scorer: str
    max_steps: PositiveInt
    epochs: PositiveInt
    seed: int
    trials: tuple[NonNegativeInt, ...] = ()  # the trials (epochs) of the run with this seed that this run replays
    policy_args: dict[str, Scalar] = {}
    embodiment_args: dict[str, Scalar] = {}
    dotenv: bool = False
    live_view: bool = False

    @property
    def name(self) -> str:
        """``<task>-<condition>[-<tag>]``."""
        return run_name(self.task, self.condition, self.tag)

    def argv(self) -> list[str]:
        """The inspect-robots command, run from the task's folder, without its --log-dir. The task is our plugin's,
        named after ours (T1), so the log and its trials (T1-e0, ...) say which task they are. With ``live_view`` it
        goes through ``inspect-robots-live`` (installed on the instance), which takes the same arguments."""
        program = "inspect-robots-live" if self.live_view else "inspect-robots"
        args = [program, "run", "--task", TASK_PLUGIN]
        task = {"name": self.task, "instruction": self.instruction, "scorer": self.scorer, "max_steps": self.max_steps}
        if self.trials:
            task["trials"] = ",".join(map(str, self.trials))
        for key, value in task.items():
            args += ["-T", f"{key}={_value(value)}"]
        args += ["--embodiment", self.embodiment, "--policy", self.policy]
        for key, value in self.policy_args.items():
            args += ["-P", f"{key}={_value(value)}"]
        args += ["-E", f"task={PurePosixPath(self.file).name}"]
        for key, value in self.embodiment_args.items():
            args += ["-E", f"{key}={_value(value)}"]
        args += ["--epochs", str(self.epochs), "--seed", str(self.seed), "--store-frames"]
        return args

    def requests(self) -> int | None:
        """At most this many Dream-1 requests (fewer when trials end early on success), or None for free policies."""
        if not paid(self.policy):
            return None
        rows = self.policy_args.get("rows_per_request", DREAM_ROWS_PER_REQUEST)
        preroll = self.policy_args.get("preroll_steps", DREAM_PREROLL_STEPS)
        return self.epochs * math.ceil(max(self.max_steps - preroll, 0) / rows)

    def timeout_s(self) -> int:
        """How long to wait for the whole run: about 4 s of wall time per simulated second, 2 s per Dream-1 request
        (the simulation waits for each answer), and 2 minutes to start."""
        from yam_arena.constants import CONTROL_HZ  # yam_arena's own rate, when the experiments set none

        hz = float(self.embodiment_args.get("control_hz", CONTROL_HZ))
        return 120 + self.epochs * max(120, round(4 * self.max_steps / hz)) + 2 * (self.requests() or 0)

    def plan(self) -> dict[str, Any]:
        """The run for scripts/run.sh: ``log_dir`` starts at ``$HOME``, which the instance's shell expands, and ``cwd``
        is the task's folder in the repository."""
        log_dir = f"$HOME/{remote_logs(self.name)}"  # the name has no characters a shell treats specially
        return {
            "name": self.name,
            "cwd": str(PurePosixPath(self.file).parent),
            "log_dir": log_dir,
            "logs": str(logs_dir(self.name).relative_to(REPO_ROOT)),
            "command": f'{shlex.join(self.argv())} --log-dir "{log_dir}"',
            "dotenv": self.dotenv,
            "live_view": self.live_view,
            "trials": self.epochs,
            "replays": list(self.trials),
            "requests": self.requests(),
            "timeout_s": self.timeout_s(),
        }


def _value(value: bool | int | float | str) -> str:
    """A ``-P``/``-E`` value as inspect-robots parses it back. A string it would read as a bool, a number or None
    (``"true"``, ``"10"``, ``"none"``) is quoted, which inspect-robots documents as the way to keep a literal string."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if not isinstance(value, str):
        return str(value)
    if value.strip().lower() in ("true", "false", "none", "null") or _number(value) or value[:1] in ("'", '"'):
        return f'"{value}"' if "'" in value else f"'{value}'"
    return value


def _trials(text: str) -> tuple[int, ...]:
    """``--trials 2,4,6``: epochs counted from 0."""
    try:
        return tuple(int(part) for part in text.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r}: give epochs counted from 0, e.g. 2,4,6") from None


def _number(text: str) -> bool:
    try:
        float(text)
    except ValueError:
        return False
    return True


def load(path: Path = CONFIG) -> Experiments:
    """``tasks/experiments.toml``, checked: names, keys and types."""
    try:
        return Experiments.model_validate(tomllib.loads(path.read_text()))
    except ValidationError as error:  # pydantic names the model, not the file
        raise ValueError(f"{path}: {error}") from error


def resolve(
    config: Experiments,
    task: str,
    condition: str,
    *,
    epochs: int | None = None,
    seed: int | None = None,
    tag: str = "",
    trials: tuple[int, ...] = (),
    root: Path = REPO_ROOT,
) -> Run:
    if task not in config.tasks:
        raise KeyError(f"no task {task!r} (tasks: {', '.join(config.tasks)})")
    if condition not in config.conditions:
        raise KeyError(f"no condition {condition!r} (conditions: {', '.join(config.conditions)})")
    merged: dict[str, Any] = {}
    for level in (config.defaults, config.tasks[task], config.conditions[condition]):
        for key, value in level.model_dump(exclude_unset=True).items():
            merged[key] = {**merged.get(key, {}), **value} if isinstance(value, dict) else value
    if trials:
        if not tag:
            raise ValueError("a run that replays trials needs a tag of its own, e.g. --tag retry")
        if epochs is not None and epochs != len(trials):
            raise ValueError(f"--trials gives {len(trials)} trial(s) and --epochs {epochs}: give one of them")
        epochs = len(trials)
    if len(set(trials)) < len(trials):
        raise ValueError(f"--trials names a trial twice: {','.join(map(str, trials))}")
    cli = {"epochs": epochs, "seed": seed, "trials": tuple(trials) or None}
    merged.update({key: value for key, value in cli.items() if value is not None})
    merged.pop("title", None)
    own = config.conditions[condition].file  # a name in the task's folder, so it goes beside the task's own file
    if own is not None:
        if config.tasks[task].file is None:
            raise ValueError(f"{task} has no file, and condition {condition} names {own} beside it")
        merged["file"] = str(PurePosixPath(config.tasks[task].file).parent / own)
    run = Run(task=task, condition=condition, tag=tag, **merged)  # a setting no level gave is a ValidationError
    if not (root / run.file).is_file():
        raise FileNotFoundError(f"{task}: no task file {run.file}")
    program = run.policy_args.get("program")  # a cap condition's program sits in the task's folder, beside its file
    folder = root / PurePosixPath(run.file).parent
    if run.policy == "cap" and (program is None or not (folder / str(program)).is_file()):
        raise FileNotFoundError(f"{task}: no program {program} next to {run.file}, for condition {condition}")
    return run


def availability(config: Experiments, root: Path = REPO_ROOT) -> dict[str, dict[str, str | None]]:
    """For each task and condition: None when the run can start, else why not (a task file or a program is missing)."""
    status: dict[str, dict[str, str | None]] = {task: {} for task in config.tasks}
    for task in config.tasks:
        for condition in config.conditions:
            try:
                resolve(config, task, condition, root=root)
                status[task][condition] = None
            except ValidationError as error:
                # A setting is missing or wrong: name the fields, not "9 validation errors".
                status[task][condition] = "invalid settings: " + ", ".join(
                    ".".join(map(str, e["loc"])) for e in error.errors()
                )
            except (FileNotFoundError, ValueError) as error:
                status[task][condition] = str(error).splitlines()[0].removeprefix(f"{task}: ")
    return status


def availability_table(status: dict[str, dict[str, str | None]]) -> str:
    """The runs that can start (✓) and those that cannot (✗), with the reason under the table."""
    conditions = list(dict.fromkeys(c for row in status.values() for c in row))
    lines = [
        "runs that can start (✓) and those that cannot (✗):",
        f"{'':6}" + "".join(f"{c:>{len(c) + 2}}" for c in conditions),
    ]
    for task, row in status.items():
        marks = "".join(f"{'✓' if row[c] is None else '✗':>{len(c) + 2}}" for c in conditions)
        lines.append(f"{task:6}{marks}")
    lines += [f"  {task} {c}: {why}" for task, row in status.items() for c, why in row.items() if why]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="the tasks and conditions, and which runs can start")
    plan = sub.add_parser("plan", help="one run as JSON, for scripts/run.sh")
    plan.add_argument("task")
    plan.add_argument("condition")
    plan.add_argument("--epochs", type=int)
    plan.add_argument("--seed", type=int)
    plan.add_argument("--tag", default="")
    plan.add_argument("--trials", type=_trials, default=(), help="replay these trials of the run, e.g. 2,4,6")
    args = parser.parse_args(argv)

    try:
        config = load()
        if args.command == "list":
            for name, task in config.tasks.items():
                print(f"task {name}: {task.title}")
            for name, condition in config.conditions.items():
                spends = " (spends Dream-1 credits)" if paid(condition.policy) else ""
                print(f"condition {name}: --policy {condition.policy}{spends}")
            print()
            print(availability_table(availability(config)))
            return 0
        cli = {"epochs": args.epochs, "seed": args.seed, "tag": args.tag, "trials": args.trials}
        print(json.dumps(resolve(config, args.task, args.condition, **cli).plan()))
    except KeyError as error:
        parser.exit(2, f"{error.args[0]}\n")
    except (ValueError, OSError) as error:  # pydantic's ValidationError and tomllib's TOMLDecodeError are ValueErrors
        parser.exit(2, f"{error}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())

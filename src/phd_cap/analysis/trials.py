"""inspect-robots eval logs to one row per trial.

A log (``inspect_robots.log.EvalLog`` as JSON) has one sample per scene, and each sample has one entry per epoch in
``epochs`` (the scorers' values) and ``termination_reasons``. Our task plugin's runs have one scene, so a run with
``--epochs 10`` gives ten trials. The eval seed and the epoch pick the layout: inspect-robots derives each trial's
seed from both, so the same (seed, epoch) is the same layout under every policy.

A run of ``scripts/run.sh --trials 2,4,6`` replays those trials (``phd_cap.harness.task``), and its scene's metadata
lists them: its trials get the epochs they replayed (2, 4 and 6), not their place in the run (0, 1 and 2).

The JSON is read by hand, not with ``EvalLog.from_dict``: that refuses fields it doesn't know, and the instance may run
a newer inspect-robots than this Mac.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, fields
from pathlib import Path

from phd_cap.analysis.failures import classify, judge
from phd_cap.harness.runs import logs_name, parse_name


@dataclass(frozen=True)
class Trial:
    task: str  # e.g. "T1"
    condition: str
    tag: str
    log: str  # the log file's name
    policy: str
    seed: int | None  # the eval seed (--seed)
    epoch: int
    task_score: float | None
    scored: bool  # False when the trial errored or was cancelled: inspect-robots records it with no scores
    success: bool  # the trial ended with termination reason "success"
    termination: str | None
    status: str  # the scene's status: success, error or cancelled
    environment_revision: str | None  # sha256 of the task file
    instruction: str | None
    seconds: float | None  # simulated seconds: the trial's control steps over the control rate
    stage: str  # CaP only: how far it got (phd_cap.analysis.failures), "" for a policy with no transcript
    cause: str  # CaP only: why it failed, "" when it succeeded
    perception_error: str  # CaP with the cameras only: whether perception failed it (failures.judge), "" otherwise
    perception_detail: str  # what perception got wrong, "" when nothing


COLUMNS = [f.name for f in fields(Trial)]


@dataclass(frozen=True)
class RunLogs:
    name: str  # <task>-<condition>[-<tag>]
    trials: list[Trial] = field(default_factory=list)
    empty_logs: list[str] = field(default_factory=list)  # no trials: the eval crashed or was cancelled early
    failed_logs: list[str] = field(default_factory=list)  # "<log> (<status>)": the eval did not end with "success"
    bad_logs: list[str] = field(default_factory=list)  # "<log> (<error>)": not a readable eval log


def is_live_snapshot(path: Path) -> bool:
    """inspect-robots' live-view sink writes ``<task>_<id>.live.json`` next to the final ``<task>_<id>.json``.
    scripts/pull.sh doesn't copy them: this guards a folder filled some other way."""
    return path.name.endswith(".live.json")


def _steps(events: list) -> int | None:
    """The control steps of a trial: one past the last step event's ``t`` (steps are counted from 0)."""
    steps = [e["t"] for e in events if e.get("kind") == "step"]
    return int(max(steps)) + 1 if steps else None


def read_log(path: Path, name: str) -> tuple[str, list[Trial]]:
    """The eval's status and the trials of one log JSON of run ``name``."""
    task, condition, tag = parse_name(name)
    data = json.loads(path.read_text())
    spec = data["eval"]
    hz = (spec.get("embodiment_info") or {}).get("control_hz")
    trials = []
    for sample in data.get("samples") or []:
        ends = list(sample.get("termination_reasons") or [])
        replayed = list((sample.get("scene_metadata") or {}).get("trials") or [])
        for epoch, scores in enumerate(sample.get("epochs") or []):
            end = ends[epoch] if epoch < len(ends) else None
            score = scores.get("task_score")
            events = sample.get("events") or []
            steps = _steps(events[epoch] if epoch < len(events) else [])
            transcripts = sample.get("policy_transcripts") or []
            transcript = transcripts[epoch] if epoch < len(transcripts) else None
            stage, cause = classify(transcript, end)
            perception_error, perception_detail = judge(transcript, end, cause)
            trials.append(
                Trial(
                    task=task,
                    condition=condition,
                    tag=tag,
                    log=path.name,
                    policy=spec.get("policy", ""),
                    seed=spec.get("seed"),
                    epoch=int(replayed[epoch]) if replayed else epoch,
                    task_score=None if score is None else float(score),
                    scored=bool(scores),
                    success=end == "success",
                    termination=end,
                    status=sample.get("status", ""),
                    environment_revision=spec.get("environment_revision"),
                    instruction=sample.get("instruction"),
                    seconds=None if steps is None or not hz else steps / float(hz),
                    stage=stage,
                    cause=cause,
                    perception_error=perception_error,
                    perception_detail=perception_detail,
                )
            )
    return data.get("status", ""), trials


def read_run(folder: Path) -> RunLogs:
    """Every trial in the log JSONs of a run's folder (``tasks/<task>/logs/<condition>[-<tag>]``). A log that can't be
    read is reported in ``bad_logs`` and the others are still read."""
    run = RunLogs(name=logs_name(folder))
    logs = sorted(p for p in folder.glob("*.json") if not is_live_snapshot(p))
    if not logs:
        raise FileNotFoundError(f"No log JSON in {folder}")
    for log in logs:
        try:
            status, found = read_log(log, run.name)
        except (ValueError, KeyError, TypeError, AttributeError) as error:  # json.JSONDecodeError is a ValueError
            run.bad_logs.append(f"{log.name} ({type(error).__name__}: {error})")
            continue
        run.trials.extend(found)
        if not found:
            run.empty_logs.append(log.name)
        if status != "success":
            run.failed_logs.append(f"{log.name} ({status})")
    return run


def warnings(run: RunLogs) -> list[str]:
    """What makes a run's numbers doubtful, one sentence each. Comparing two runs will need the same checks."""
    trials = run.trials
    scored = [t for t in trials if t.scored]
    found = []
    if len({t.policy for t in trials}) > 1:
        found.append("the trials ran different policies")
    if len({t.environment_revision for t in trials}) > 1:
        found.append("the trials ran different task files")
    if len(scored) < len(trials):
        found.append(f"{len(trials) - len(scored)} trial(s) errored or were cancelled, left out of the rate")
    bad_scenes = sorted({t.status for t in trials if t.status != "success"})
    if bad_scenes:
        found.append(f"trials in a scene with status {bad_scenes}")
    if run.failed_logs:
        found.append(f"evals that did not end with status success: {', '.join(run.failed_logs)}")
    if run.empty_logs:
        found.append(f"logs with no trials (crashed or cancelled): {', '.join(run.empty_logs)}")
    if run.bad_logs:
        found.append(f"logs that could not be read: {', '.join(run.bad_logs)}")
    return found

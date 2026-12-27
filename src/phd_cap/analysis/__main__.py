"""Summarize a task's runs and write their trials to the task's results CSV.

    uv run python -m phd_cap.analysis T1            every run in tasks/T1/logs/, then tasks/T1/results.csv
    uv run python -m phd_cap.analysis T1 dream      only tasks/T1/logs/dream/

Run folders are what scripts/pull.sh writes: tasks/<task>/logs/<condition>[-<tag>]/. The CSV keeps the rows of the
runs not read here and replaces the rows of the runs read.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from dataclasses import asdict
from itertools import combinations
from pathlib import Path
from statistics import fmean, median

import pandas as pd

from phd_cap.analysis import report, stats
from phd_cap.analysis.failures import CAUSES, PERCEPTION_ERRORS, STAGES
from phd_cap.analysis.trials import COLUMNS, RunLogs, Trial, read_run, warnings
from phd_cap.harness.runs import TASKS, logs_dir, parse_name


def summary(run: RunLogs) -> str:
    """A run's rate, scores and trials, then its warnings: both counted from the same Trial objects."""
    trials = run.trials
    scored = [t for t in trials if t.scored]  # errored and cancelled trials say nothing about the policy
    header = run.name
    if trials:
        policies = ", ".join(sorted({t.policy for t in trials}))
        revisions = ", ".join(sorted({(t.environment_revision or "?")[:10] for t in trials}))
        header += f"  ({policies}, task file {revisions})"
    lines = [header]
    if scored:
        n, wins = len(scored), sum(t.success for t in scored)
        interval = stats.wilson(wins, n)
        scores = [t.task_score for t in scored if t.task_score is not None]
        spread = ", ".join(f"{score:g}: {count}" for score, count in sorted(Counter(scores).items()))
        lines.append(
            f"  success {wins}/{n} = {wins / n:.0%}, 95% Wilson interval {interval.low:.0%} to {interval.high:.0%}"
        )
        if scores:
            interval_text = ""
            if len(scores) > 1:  # one trial has no spread to resample
                mean = stats.bootstrap_mean(scores)
                interval_text = f", 95% bootstrap interval {mean.low:.3f} to {mean.high:.3f}"
            lines.append(f"  task_score mean {fmean(scores):.3f}{interval_text}  ({spread})")
        times = [t.seconds for t in scored if t.success and t.seconds is not None]
        if times:
            lines.append(
                f"  time to success: median {median(times):.0f} s, from {min(times):.0f} to {max(times):.0f} s"
            )
        lines += _failures(scored)
    else:
        lines.append("  no scored trials")
    lines += [f"    {t.log} epoch {t.epoch}: {t.task_score}  ({t.termination})" for t in trials]
    lines += [f"  WARNING: {warning}" for warning in warnings(run)]
    return "\n".join(lines)


def _failures(scored: list[Trial]) -> list[str]:
    """How far each CaP trial got and why the failed ones failed, when the policy kept a transcript, and, with the
    cameras, whether perception failed them."""
    if not any(t.stage for t in scored):
        return []
    stages = Counter(t.stage for t in scored)
    lines = ["  stage reached: " + ", ".join(f"{s} {stages[s]}" for s in STAGES if stages[s])]
    causes = Counter(t.cause for t in scored if t.cause)
    if causes:
        lines.append("  failure cause: " + ", ".join(f"{c} {causes[c]}" for c in CAUSES if causes[c]))
    errors = Counter(t.perception_error for t in scored if t.perception_error)
    if errors:
        lines.append("  perception: " + ", ".join(f"{e} {errors[e]}" for e in PERCEPTION_ERRORS if errors[e]))
    return lines


def comparisons(runs: list[RunLogs]) -> str:
    """Each pair of runs on the same seed with at least two epochs in common, paired by epoch: the same seed and epoch
    is the same layout. Empty when no pair qualifies."""
    lines = []
    for a, b in combinations(runs, 2):
        ta, tb = _by_epoch(a), _by_epoch(b)
        found = stats.compare({e: t.success for e, t in ta.items()}, {e: t.success for e, t in tb.items()})
        if found is None or {t.seed for t in ta.values()} != {t.seed for t in tb.values()}:
            continue
        shared, paired = found
        gain = fmean((tb[e].task_score or 0.0) - (ta[e].task_score or 0.0) for e in shared)
        lines.append(
            f"  {a.name} vs {b.name}: {paired.n} layouts, both {paired.both}, only {a.name} {paired.only_a}, "
            f"only {b.name} {paired.only_b}, neither {paired.neither}  (exact McNemar p = {paired.p:.3f}, "
            f"mean task_score {gain:+.3f})"
        )
    return "paired comparisons (same layouts)\n" + "\n".join(lines) if lines else ""


def _by_epoch(run: RunLogs) -> dict[int, Trial]:
    return {t.epoch: t for t in run.trials if t.scored}


def write_csv(path: Path, runs: list[RunLogs]) -> None:
    """Replace the rows of ``runs`` in the CSV at ``path`` and keep the others. Object columns keep each value as it
    is: None is written empty and whole numbers stay whole."""
    rows = pd.DataFrame([asdict(t) for run in runs for t in run.trials], columns=COLUMNS, dtype=object)
    if path.is_file():
        # Columns an older CSV has and Trial no longer has are dropped, columns it lacks are left empty. Done before
        # the rows are matched, so an older CSV without a tag column has its rows replaced instead of a KeyError.
        old = pd.read_csv(path, dtype=str, keep_default_na=False).reindex(columns=COLUMNS, fill_value="")
        replaced = [parse_name(run.name)[1:] for run in runs]  # (condition, tag)
        rows = pd.concat([old[~old.set_index(["condition", "tag"]).index.isin(replaced)], rows], ignore_index=True)
    rows = rows.sort_values(
        ["condition", "tag", "log", "epoch"],
        key=lambda c: pd.to_numeric(c, errors="coerce") if c.name == "epoch" else c,
    )
    # The logs are not committed, so the CSV may be the only copy of the kept rows: write it whole, then swap it in.
    tmp = path.with_suffix(".csv.tmp")
    rows.to_csv(tmp, index=False)
    tmp.replace(path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("task", help="a task of tasks/experiments.toml, e.g. T1")
    parser.add_argument("runs", nargs="*", help="run folders under tasks/<task>/logs/, e.g. dream (default: all)")
    parser.add_argument("--tasks", type=Path, default=TASKS, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    logs = args.tasks / args.task / "logs"
    try:  # a run named twice is read once
        folders = [logs_dir(f"{args.task}-{name}", args.tasks) for name in dict.fromkeys(args.runs)]
    except ValueError as error:
        parser.error(str(error))
    if not folders:
        folders = sorted(p for p in logs.glob("*") if p.is_dir())  # one per run: <condition>[-<tag>]
    runs = []
    for folder in folders:
        try:
            runs.append(read_run(folder))
        except (FileNotFoundError, ValueError) as error:  # no log JSON (a failed pull), or not a run folder
            if args.runs:
                parser.error(str(error))
            print(f"skipped {folder}: {error}", file=sys.stderr)
    if not runs:
        parser.error(f"no runs in {logs}")
    print("\n".join(summary(run) for run in runs))
    if table := comparisons(runs):
        print(table)
    out = args.tasks / args.task / "results.csv"
    write_csv(out, runs)
    print(f"wrote {sum(len(run.trials) for run in runs)} trial(s) of {len(runs)} run(s) to {out}")
    print(f"wrote the report {report.write(args.tasks)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""How far a run has got, from inspect-robots' live snapshots. The standard library only.

While a run goes on, inspect-robots rewrites ``<task>_<id>.live.json`` in its log folder when a trial starts or ends.
Each scene in it lists one termination reason per trial started: ``None`` while the trial runs, then why it ended
(``success``, ``max_steps``, ...). ``scripts/run.sh`` runs this on the instance, with the Arena venv's Python, for
its progress lines:

    python -m phd_cap.harness.progress ~/yam-eval/T1-dream 10     trial e7 (8 of 10), 7 done, 4 succeeded

Trials run one after another, so the running one is epoch ``e<done>``, the number in its files' names.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def progress(folder: Path) -> tuple[int, int, int]:
    """(running, done, succeeded) trials in the newest live snapshot in ``folder``, so one left by an earlier, stopped
    run doesn't add its trials. Raises ValueError on a snapshot caught while inspect-robots rewrites it."""
    newest = max(folder.glob("*.live.json"), key=lambda path: path.stat().st_mtime, default=None)
    if newest is None:
        return 0, 0, 0
    scenes = json.loads(newest.read_text()).get("samples") or []
    reasons = [reason for scene in scenes for reason in scene.get("termination_reasons") or []]
    running = reasons.count(None)
    return running, len(reasons) - running, reasons.count("success")


def describe(running: int, done: int, succeeded: int, trials: int) -> str:
    if running:
        return f"trial e{done} ({done + 1} of {trials}), {done} done, {succeeded} succeeded"
    if done:
        return f"{done} of {trials} trials done, {succeeded} succeeded"
    return "no trial started yet"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path, help="the run's log folder")
    parser.add_argument("trials", type=int, help="how many trials the run has")
    args = parser.parse_args(argv)
    try:
        counts = progress(args.folder)
    except (OSError, ValueError):  # a snapshot mid-rewrite: say nothing this time rather than something wrong
        return 0
    print(describe(*counts, args.trials))
    return 0


if __name__ == "__main__":
    sys.exit(main())

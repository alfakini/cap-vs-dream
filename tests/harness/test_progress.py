"""A run's progress from inspect-robots' live snapshots."""

from __future__ import annotations

import json
import os

from phd_cap.harness import progress

# 7 trials ended and the 8th running, as a snapshot of T1-dream had them in the first round (November 15, 2026).
REASONS = ["success", "max_steps", "max_steps", "success", "max_steps", "success", "success", None]


def snapshot(folder, reasons, name="adhoc_6917021e.live.json"):
    folder.mkdir(exist_ok=True)
    (folder / name).write_text(json.dumps({"status": "started", "samples": [{"termination_reasons": reasons}]}))


def test_the_running_trial_follows_the_ended_ones(tmp_path, capsys):
    snapshot(tmp_path, REASONS)
    assert progress.progress(tmp_path) == (1, 7, 4)
    assert progress.main([str(tmp_path), "10"]) == 0
    assert capsys.readouterr().out.strip() == "trial e7 (8 of 10), 7 done, 4 succeeded"


def test_before_the_first_trial_and_after_the_last():
    assert progress.describe(0, 0, 0, 10) == "no trial started yet"
    assert progress.describe(0, 10, 6, 10) == "10 of 10 trials done, 6 succeeded"


def test_only_live_snapshots_count(tmp_path):
    snapshot(tmp_path, REASONS)
    snapshot(tmp_path, ["success"] * 10, name="adhoc_6917021e.json")  # the finished log
    assert progress.progress(tmp_path) == (1, 7, 4)


def test_a_snapshot_left_by_a_stopped_run_is_ignored(tmp_path):
    snapshot(tmp_path, ["success", None], name="adhoc_old.live.json")
    os.utime(tmp_path / "adhoc_old.live.json", (0, 0))
    snapshot(tmp_path, REASONS)
    assert progress.progress(tmp_path) == (1, 7, 4)


def test_a_folder_not_made_yet_has_no_trials(tmp_path):
    assert progress.progress(tmp_path / "T1-dream") == (0, 0, 0)


def test_a_snapshot_caught_mid_rewrite_prints_nothing(tmp_path, capsys):
    (tmp_path / "adhoc_1.live.json").write_text('{"samples": [{"termination_reasons": ["succ')
    assert progress.main([str(tmp_path), "10"]) == 0
    assert capsys.readouterr().out == ""

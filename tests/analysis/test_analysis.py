"""Logs to trials, the summary with its Wilson interval, and the task's results CSV."""

from __future__ import annotations

import csv
import json

import pytest

# The analysis runs on the Mac: the instance's Arena venv may not have SciPy or pandas.
pytest.importorskip("scipy")
pytest.importorskip("pandas")

from inspect_robots.log import EvalLog, EvalResults, EvalSpec, EvalStats, SceneResult

from phd_cap.analysis.__main__ import comparisons, main, summary
from phd_cap.analysis.trials import read_run
from phd_cap.harness.runs import logs_dir

INSTRUCTION = "Put the 9-volt battery in the cardboard picking bin."
REVISION = "05fdf6aa2e" + "0" * 54


def eval_log(
    scores, ends, policy="dream", seed=0, revision=REVISION, status="success", log_status="success", replays=()
):
    """A log as inspect-robots writes it: one scene, one entry per epoch. A score of None is an errored trial, which
    inspect-robots records with no scores at all."""
    log = EvalLog(
        version=EvalLog.SCHEMA_VERSION,
        status=log_status,
        eval=EvalSpec(
            task="instruction",
            policy=policy,
            embodiment="yam_arena",
            created="2026-11-16T10:00:00",
            inspect_robots_version="1.0.0",
            seed=seed,
            environment_revision=revision,
        ),
        results=EvalResults(total_scenes=1, total_trials=len(scores)),
        stats=EvalStats(started_at="", completed_at="", duration_s=1.0, total_steps=1),
        samples=(
            SceneResult(
                scene_id="scene-0",
                status=status,
                instruction=INSTRUCTION,
                epochs=tuple({} if s is None else {"task_score": s} for s in scores),
                termination_reasons=tuple(ends),
                scene_metadata={"trials": list(replays)} if replays else {},
            ),
        ),
    )
    return log.to_dict()


def crashed_log():
    """An eval that crashed before its first trial ended: no samples."""
    return {**eval_log([], [], log_status="error"), "samples": None}


def write_run(tasks, run, *logs):
    """Logs as scripts/pull.sh leaves them in tasks/T1/logs/<condition>[-<tag>]/."""
    folder = logs_dir(f"T1-{run}", tasks)
    folder.mkdir(parents=True)
    for i, log in enumerate(logs):
        (folder / f"log_{i}.json").write_text(json.dumps(log))
    (folder / "instruction_0123abcd.live.json").write_text("{}")  # a live-view snapshot, ignored
    return folder


@pytest.mark.parametrize(("wins", "interval"), [(5, "24% to 76%"), (0, "0% to 28%"), (10, "72% to 100%")])
def test_the_rate_has_a_wilson_interval(tmp_path, wins, interval):
    log = eval_log([1.0] * wins + [0.0] * (10 - wins), ["success"] * wins + ["max_steps"] * (10 - wins))
    text = summary(read_run(write_run(tmp_path, "dream", log)))
    assert f"success {wins}/10" in text
    assert f"95% Wilson interval {interval}" in text


def test_a_run_folder_gives_one_trial_per_epoch(tmp_path):
    run = read_run(write_run(tmp_path, "dream", eval_log([1.0, 0.25, 0.0], ["success", "max_steps", "max_steps"])))
    assert run.name == "T1-dream"
    assert [(t.epoch, t.task_score, t.success) for t in run.trials] == [
        (0, 1.0, True),
        (1, 0.25, False),
        (2, 0.0, False),
    ]
    assert {(t.task, t.condition, t.tag, t.policy, t.seed) for t in run.trials} == {("T1", "dream", "", "dream", 0)}


def test_the_summary_reports_rate_interval_scores_and_each_trial(tmp_path):
    folder = write_run(tmp_path, "dream-pilot", eval_log([1.0, 0.5, 1.0, 0.0], ["success", "x", "success", "x"]))
    text = summary(read_run(folder))
    assert text.startswith("T1-dream-pilot")
    assert "success 2/4 = 50%" in text and "Wilson interval 15% to 85%" in text
    assert "task_score mean 0.625" in text and "log_0.json epoch 1: 0.5  (x)" in text and "WARNING" not in text


def test_the_summary_warns_about_mixed_task_files_failed_scenes_and_empty_logs(tmp_path):
    other = eval_log([0.0], ["error"], revision="ffff" + "0" * 60, status="error")
    text = summary(read_run(write_run(tmp_path, "dream", eval_log([1.0], ["success"]), other, crashed_log())))
    assert "different task files" in text and "status ['error']" in text
    assert "no trials (crashed or cancelled): log_2" in text and "log_2.json (error)" in text


def test_a_run_with_only_empty_logs_is_reported_not_a_crash(tmp_path):
    text = summary(read_run(write_run(tmp_path, "dream", crashed_log())))
    assert "no scored trials" in text and "WARNING" in text


def test_a_log_that_cannot_be_read_is_reported_and_the_others_are_kept(tmp_path):
    folder = write_run(tmp_path, "dream", eval_log([1.0], ["success"]))
    (folder / "log_9.json").write_text('{"status": "succ')  # truncated
    run = read_run(folder)
    assert [t.log for t in run.trials] == ["log_0.json"]
    assert "logs that could not be read: log_9.json (JSONDecodeError" in summary(run)


def test_errored_trials_are_left_out_of_the_rate_and_reported(tmp_path):
    log = eval_log([1.0, 0.0, None], ["success", "max_steps", None], log_status="error")
    text = summary(read_run(write_run(tmp_path, "dream", log)))
    assert "success 1/2 = 50%" in text
    assert "1 trial(s) errored or were cancelled" in text and "log_0.json (error)" in text


def test_a_run_that_replayed_trials_gives_them_the_epochs_they_replayed(tmp_path):
    log = eval_log([0.25, 0.0], ["max_steps", "max_steps"], replays=(2, 6))
    run = read_run(write_run(tmp_path, "dream-retry", log))
    assert [(t.epoch, t.task_score, t.tag) for t in run.trials] == [(2, 0.25, "retry"), (6, 0.0, "retry")]


def test_a_log_whose_name_has_live_in_it_is_read(tmp_path):
    folder = write_run(tmp_path, "dream")
    (folder / "deliver_battery_0123abcd.json").write_text(json.dumps(eval_log([1.0], ["success"])))
    assert [t.log for t in read_run(folder).trials] == ["deliver_battery_0123abcd.json"]


def test_the_csv_replaces_only_the_runs_read(tmp_path):
    dream = write_run(tmp_path, "dream", eval_log([1.0, 0.0], ["success", "x"]))
    write_run(tmp_path, "demo", eval_log([1.0], ["success"], policy="yam_scripted"))
    main(["T1", "--tasks", str(tmp_path)])
    (dream / "log_1.json").write_text(json.dumps(eval_log([0.25], ["x"], seed=1)))
    main(["T1", "dream", "--tasks", str(tmp_path)])
    with (tmp_path / "T1" / "results.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert rows[0]["task"] == "T1"
    assert [(r["condition"], r["log"], r["epoch"]) for r in rows] == [
        ("demo", "log_0.json", "0"),
        ("dream", "log_0.json", "0"),
        ("dream", "log_0.json", "1"),
        ("dream", "log_1.json", "0"),
    ]


def test_reading_a_tagged_run_replaces_its_own_rows_and_keeps_the_untagged_runs(tmp_path):
    """The logs are not committed, so the CSV may be the only copy of the untagged run's rows."""
    write_run(tmp_path, "dream", eval_log([1.0, 0.0, 0.0], ["success", "x", "x"]))
    main(["T1", "--tasks", str(tmp_path)])
    retry = write_run(tmp_path, "dream-retry", eval_log([0.25], ["x"], replays=(1,)))
    main(["T1", "dream-retry", "--tasks", str(tmp_path)])
    (retry / "log_0.json").write_text(json.dumps(eval_log([1.0, 0.5], ["success", "x"], replays=(1, 2))))
    main(["T1", "dream-retry", "--tasks", str(tmp_path)])  # read again: its two trials replace its one
    with (tmp_path / "T1" / "results.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert [(r["condition"], r["tag"], r["epoch"], float(r["task_score"])) for r in rows] == [
        ("dream", "", "0", 1.0),
        ("dream", "", "1", 0.0),
        ("dream", "", "2", 0.0),
        ("dream", "retry", "1", 1.0),
        ("dream", "retry", "2", 0.5),
    ]


def test_the_command_writes_the_report_of_every_task(tmp_path, capsys):
    write_run(tmp_path, "dream", eval_log([1.0, 0.0], ["success", "x"]))
    assert main(["T1", "--tasks", str(tmp_path)]) == 0
    page = tmp_path / "report.html"
    assert page.is_file() and "Dream-1" in page.read_text()
    assert f"wrote the report {page}" in capsys.readouterr().out


def test_an_older_csv_without_a_tag_column_has_its_rows_replaced(tmp_path):
    write_run(tmp_path, "dream", eval_log([1.0], ["success"]))
    out = tmp_path / "T1" / "results.csv"
    out.write_text("task,condition,log,epoch,old_column\nT1,dream,stale.json,0,x\nT1,demo,demo.json,0,y\n")
    main(["T1", "dream", "--tasks", str(tmp_path)])
    with out.open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert [(r["condition"], r["log"], r["tag"]) for r in rows] == [
        ("demo", "demo.json", ""),
        ("dream", "log_0.json", ""),
    ]
    assert "old_column" not in rows[0]


def test_a_run_folder_without_logs_is_skipped_unless_named(tmp_path, capsys):
    write_run(tmp_path, "dream", eval_log([1.0], ["success"]))
    logs_dir("T1-demo", tmp_path).mkdir()  # scripts/pull.sh makes the folder before it copies
    assert main(["T1", "--tasks", str(tmp_path)]) == 0
    assert "skipped" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("named", "why"),
    [("demo", "No log JSON in"), ("nothing", "No log JSON in"), ("bad name", "'T1-bad name' is not a run name")],
    ids=["a-folder-without-logs", "no-such-folder", "not-a-run-name"],
)
def test_a_run_named_on_the_command_line_that_cannot_be_read_is_refused(tmp_path, capsys, named, why):
    """Named beside a run that can be read: skipped quietly, the command would go on with that one."""
    write_run(tmp_path, "dream", eval_log([1.0], ["success"]))
    logs_dir("T1-demo", tmp_path).mkdir()
    with pytest.raises(SystemExit) as stop:
        main(["T1", "dream", named, "--tasks", str(tmp_path)])
    said = capsys.readouterr().err
    assert stop.value.code == 2 and why in said and "skipped" not in said
    assert not (tmp_path / "T1" / "results.csv").exists()  # and nothing is written


def with_cap_details(log, hz=20.0):
    """The log of a CaP trial: each epoch's steps (from its events), the control rate and a transcript."""
    sample = log["samples"][0]
    sample["events"] = [[{"kind": "step", "t": t} for t in range(200 + 20 * i)] for i in range(len(sample["epochs"]))]
    sample["policy_transcripts"] = [
        {"program": "p.py", "status": "finished", "error": None, "calls": [calls_of(ok)] if ok else []}
        for ok in (e["task_score"] == 1.0 for e in sample["epochs"])
    ]
    log["eval"]["embodiment_info"] = {"control_hz": hz}
    return log


def calls_of(ok):
    return {"call": "pick", "args": ["x"], "result": {"ok": ok, "reason": "done"}}


def test_the_summary_gives_time_to_success_and_how_far_cap_trials_got(tmp_path):
    log = with_cap_details(eval_log([1.0, 0.0, 1.0], ["success", "max_steps", "success"], policy="cap"))
    text = summary(read_run(write_run(tmp_path, "cap", log)))
    assert "time to success: median 11 s, from 10 to 12 s" in text  # 200 and 240 steps at 20 Hz
    assert "stage reached: none 1, place 2" in text and "failure cause: program 1" in text
    assert "95% bootstrap interval" in text


def test_a_cap_run_with_the_cameras_says_which_failures_perception_caused(tmp_path):
    log = with_cap_details(eval_log([1.0, 0.0, 0.0], ["success", "max_steps", "max_steps"], policy="cap"))
    taken = {"locate": "battery 3", "is": "orange fuse", "away": 0.01, "meant": ["battery"], "off": 0.3}
    right = {"locate": "spark plug", "is": "spark plug", "away": 0.003, "meant": ["spark plug"], "off": 0.003}
    failed = {"result": {"ok": False, "reason": "empty_grasp"}}
    for i, seen in ((1, taken), (2, right)):
        log["samples"][0]["policy_transcripts"][i] = {
            "program": "cap_vision.py",
            "status": "finished",
            "error": None,
            "audited": True,
            "calls": [{"call": "pick", "args": [seen["locate"]], **failed, "seen": [seen]}],
        }
    run = read_run(write_run(tmp_path, "cap_vision", log))
    assert [(t.perception_error, t.perception_detail) for t in run.trials] == [
        ("", ""),
        ("wrong_object", "'battery 3' was the orange fuse"),
        ("none", ""),
    ]
    assert "perception: wrong_object 1, none 1" in summary(run)


def test_a_dream_run_has_no_stage_or_cause_lines(tmp_path):
    text = summary(read_run(write_run(tmp_path, "dream", eval_log([1.0, 0.0], ["success", "max_steps"]))))
    assert "stage reached" not in text and "failure cause" not in text


def test_runs_on_the_same_seed_are_compared_by_epoch_and_other_seeds_are_not(tmp_path):
    dream = read_run(write_run(tmp_path, "dream", eval_log([0.0] * 8, ["max_steps"] * 8)))
    cap = read_run(write_run(tmp_path, "cap", eval_log([1.0] * 8, ["success"] * 8, policy="cap")))
    other = read_run(write_run(tmp_path, "cap-dev", eval_log([1.0] * 8, ["success"] * 8, policy="cap", seed=1)))
    text = comparisons([dream, cap, other])
    assert "T1-dream vs T1-cap: 8 layouts, both 0, only T1-dream 0, only T1-cap 8, neither 0" in text
    assert "exact McNemar p = 0.008" in text and "mean task_score +1.000" in text
    assert "T1-cap-dev" not in text  # another seed is another set of layouts


def test_one_run_or_runs_with_one_layout_in_common_have_no_comparison(tmp_path):
    one = read_run(write_run(tmp_path, "dream", eval_log([1.0], ["success"])))
    assert comparisons([one]) == ""
    two = read_run(write_run(tmp_path, "cap", eval_log([1.0], ["success"], policy="cap")))
    assert comparisons([one, two]) == ""

"""The local run: the instance's command with the embodiment's MuJoCo twin, logs apart from the instance's."""

from __future__ import annotations

import json

import pytest

pytest.importorskip("pydantic")  # harness.experiments runs on the Mac: the instance's Arena venv may not have pydantic

from phd_cap.harness import experiments
from phd_cap.harness.mujoco import local
from phd_cap.harness.runs import REPO_ROOT


def t1(condition: str, **overrides) -> experiments.Run:
    return experiments.resolve(experiments.load(), "T1", condition, **overrides)


def test_a_local_run_is_the_instances_command_with_the_embodiments_twin():
    run = t1("demo", tag="try")
    plan = local.plan(run)
    remote = run.argv()
    at = remote.index("--embodiment") + 1
    assert remote[at] == "yam_arena"
    # Every other argument is the instance's, then the log folder on this Mac.
    assert plan["argv"] == [*remote[:at], "yam_mujoco", *remote[at + 1 :], "--log-dir", plan["log_dir"]]
    assert (plan["name"], plan["cwd"], plan["logs"]) == ("T1-demo-try", "tasks/T1", "tasks/T1/logs-mujoco/demo-try")
    assert plan["log_dir"] == str(REPO_ROOT / "tasks" / "T1" / "logs-mujoco" / "demo-try")
    assert (plan["embodiment"], plan["trials"]) == ("yam_mujoco", 1)


def test_local_logs_sit_beside_the_instances_never_in_them(tmp_path):
    assert local.logs_dir("T1-demo", tmp_path) == tmp_path / "tasks" / "T1" / "logs-mujoco" / "demo"
    with pytest.raises(ValueError, match="not a run name"):
        local.logs_dir("T1-../x", tmp_path)


def test_dream_and_an_embodiment_without_a_twin_have_no_local_run():
    with pytest.raises(ValueError, match="instance only"):
        local.plan(t1("dream"))
    with pytest.raises(ValueError, match="no MuJoCo twin"):
        local.plan(t1("demo").model_copy(update={"embodiment": "yam_arms"}))


def test_the_command_prints_the_plan_or_refuses_without_a_traceback(capsys):
    assert local.main(["T1", "demo", "--epochs", "2", "--tag", "try"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["trials"] == 2 and "--embodiment yam_mujoco" in plan["command"]
    for argv in (["T1", "dream"], ["T1", "nope"]):
        with pytest.raises(SystemExit) as stop:
            local.main(argv)
        assert stop.value.code == 2

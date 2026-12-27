"""tasks/experiments.toml to inspect-robots commands."""

from __future__ import annotations

import json
import re

import pytest

pytest.importorskip("pydantic")  # the experiments run on the Mac: the instance's Arena venv may not have pydantic

from inspect_robots.cli import build_parser
from inspect_robots.defaults import _parse_value  # private: used here only to check what inspect-robots reads back
from inspect_robots.registry import resolve
from pydantic import ValidationError

from phd_cap.harness import experiments, task

INSTRUCTION = "Put the 9-volt battery in the cardboard picking bin."


def t1(condition: str, **overrides):
    return experiments.resolve(experiments.load(), "T1", condition, **overrides)


def parsed(args: list[str]) -> dict:
    """What inspect-robots reads from ``inspect-robots run ...``: the flags, and the -P/-E pairs parsed back."""
    ns = build_parser().parse_args([*args[1:], "--log-dir", "/x"])
    kvs = lambda pairs: {k: _parse_value(v) for k, _, v in (p.partition("=") for p in pairs)}  # noqa: E731
    return {
        **vars(ns),
        "task_args": kvs(ns.task_args),
        "policy_args": kvs(ns.policy_args),
        "embodiment_args": kvs(ns.embodiment_args),
    }


def test_t1_dream_runs_with_jitter_on_ten_seeds_as_inspect_robots_reads_it():
    run = t1("dream")
    got = parsed(run.argv())
    assert (got["command"], got["task"], got["policy"], got["embodiment"]) == ("run", "phd_cap", "dream", "yam_arena")
    assert got["task_args"] == {"name": "T1", "instruction": INSTRUCTION, "scorer": "task_score", "max_steps": 3600}
    assert (got["instruction"], got["scorer"], got["max_steps"]) == (None, None, None)  # refused with --task
    assert (got["epochs"], got["seed"], got["store_frames"]) == (10, 0, True)
    assert got["policy_args"] == {"model": "dreamlabs/dream-1-beta", "record": False, "rows_per_request": 16}
    assert got["embodiment_args"] == {
        "task": "task.py",
        "object_jitter": 0.03,
        "control_hz": 20,
        "cam_width": 320,
        "cam_height": 176,
    }


def test_the_demo_runs_its_own_file_of_the_task_folder_and_the_others_run_the_task_itself():
    assert t1("demo").file == "tasks/T1/demo.py" and "task=demo.py" in t1("demo").argv()
    assert t1("dream").file == "tasks/T1/task.py"
    assert t1("demo").plan()["cwd"] == "tasks/T1"


def test_t1_dream_plan_runs_in_the_task_folder_from_the_instances_home():
    plan = t1("dream").plan()
    assert plan["name"] == "T1-dream"
    assert plan["cwd"] == "tasks/T1"
    assert plan["log_dir"] == "$HOME/yam-eval/T1-dream"
    assert plan["logs"] == "tasks/T1/logs/dream"
    assert plan["command"].endswith(' --log-dir "$HOME/yam-eval/T1-dream"')  # double quotes: the shell expands $HOME
    assert plan["dotenv"] is True and plan["trials"] == 10
    assert plan["live_view"] is True and plan["command"].startswith("inspect-robots-live run ")
    assert plan["requests"] == 2230  # 10 x ceil((3600 - 32) / 16)


def test_inspect_robots_builds_our_task_from_the_command():
    """As ``inspect-robots run --task`` does: the plugin from its entry point, called with the -T pairs."""
    got = parsed(t1("dream").argv())
    built = resolve("task", got["task"], **got["task_args"])
    assert got["task"] == task.NAME and (built.name, [scene.id for scene in built.scenes]) == ("T1", ["T1"])
    assert (built.max_steps, built.metadata) == (3600, {"instruction": INSTRUCTION})
    # No init_seed, like the ad hoc scene: each trial's seed, and so its layout, is an --instruction run's.
    assert (built.scenes[0].instruction, built.scenes[0].init_seed) == (INSTRUCTION, None)


def test_the_demo_keeps_the_fixed_layout_its_own_length_and_spends_nothing():
    run = t1("demo")
    assert run.embodiment_args["object_jitter"] == 0 and run.embodiment_args["control_hz"] == 20
    assert (run.max_steps, run.epochs, run.requests()) == (600, 1, None)
    assert "object_jitter=0" in run.argv()
    assert run.argv()[:2] == ["inspect-robots", "run"] and run.plan()["live_view"] is False


def test_the_command_line_overrides_last_and_a_tag_names_the_run():
    run = t1("dream", epochs=2, seed=7, tag="pilot")
    assert (run.epochs, run.seed, run.max_steps, run.name) == (2, 7, 3600, "T1-dream-pilot")
    assert run.requests() == 2 * 223  # ceil((3600 - 32) / 16) = 223


def test_a_replay_runs_one_epoch_per_trial_under_its_own_tag_and_tells_the_task_which():
    run = t1("dream", trials=(2, 4, 6), tag="retry")
    got = parsed(run.argv())
    assert got["task_args"]["trials"] == "2,4,6" and (got["epochs"], got["seed"]) == (3, 0)
    assert (run.name, run.requests(), run.plan()["replays"]) == ("T1-dream-retry", 3 * 223, [2, 4, 6])
    one = parsed(t1("dream", trials=(8,), tag="retry").argv())
    assert task.parse_trials(one["task_args"]["trials"]) == [8]  # a lone number reaches the plugin as text
    assert "trials" not in parsed(t1("dream").argv())["task_args"] and t1("dream").plan()["replays"] == []


@pytest.mark.parametrize(
    ("overrides", "error"),
    [
        ({"trials": (2,)}, "needs a tag"),
        ({"trials": (2, 4), "epochs": 3, "tag": "retry"}, "give one of them"),
        ({"trials": (2, 2), "tag": "retry"}, "twice"),
    ],
)
def test_a_replay_needs_a_tag_its_own_epoch_count_and_each_trial_once(overrides, error):
    with pytest.raises(ValueError, match=error):
        t1("dream", **overrides)


def errors(error: Exception) -> set[tuple[tuple, str]]:
    """(location, type) of each pydantic error: its stable contract, unlike the wording of its message."""
    error = error.__cause__ if isinstance(error.__cause__, ValidationError) else error
    return {(e["loc"], e["type"]) for e in error.errors()}


def test_unknown_tasks_and_conditions_are_errors():
    config = experiments.load()
    with pytest.raises(KeyError, match="tasks: T1"):
        experiments.resolve(config, "T9", "dream")
    with pytest.raises(KeyError, match="conditions: dream"):
        experiments.resolve(config, "T1", "vision")
    with pytest.raises(ValidationError) as caught:
        experiments.resolve(config, "T1", "dream", tag="pilot 2")
    assert errors(caught.value) == {(("tag",), "string_pattern_mismatch")}


@pytest.mark.parametrize(
    ("body", "error"),
    [
        ('[conditions.x]\npolicy = "dream"\nepoch = 3\n', (("conditions", "x", "epoch"), "extra_forbidden")),
        ("[conditions.cap-oracle]\n", (("conditions", "cap-oracle", "[key]"), "string_pattern_mismatch")),
        ('[conditions.x]\npolicy = "dream"\ndotenv = "false"\n', (("conditions", "x", "dotenv"), "bool_type")),
        ("[defaults]\nepochs = true\n", (("defaults", "epochs"), "int_type")),
        ("[defaults]\nepochs = 2.5\n", (("defaults", "epochs"), "int_type")),
        ("[defaults]\nepochs = 0\n", (("defaults", "epochs"), "greater_than")),
        ("[tasks.T]\ninstruction = 5\n", (("tasks", "T", "instruction"), "string_type")),
        ('[conditions.x]\npolicy_args = "model=x"\n', (("conditions", "x", "policy_args"), "dict_type")),
        ("[defaults.policy_args]\ncams = [1]\n", (("defaults", "policy_args", "cams", "str"), "string_type")),
        ("[stages]\n", (("stages",), "extra_forbidden")),
    ],
    ids=[
        "unknown-key", "dash-in-a-name", "text-for-a-flag", "flag-for-a-count", "fraction-for-a-count", "zero-epochs",
        "number-for-text", "text-for-a-table", "list-for-a-value", "unknown-table",
    ],
)  # fmt: skip
def test_the_experiments_file_is_checked_on_load(tmp_path, body, error):
    path = tmp_path / "experiments.toml"
    path.write_text(body)
    with pytest.raises(ValueError, match=f"^{re.escape(str(tmp_path))}") as caught:  # the message names the file
        experiments.load(path)
    assert error in errors(caught.value)


def mini_config(tmp_path, condition: str, defaults: str = "max_steps = 480\nepochs = 2\nseed = 0\n"):
    (tmp_path / "t.py").write_text("")
    path = tmp_path / "experiments.toml"
    path.write_text(
        f'[defaults]\nembodiment = "yam_arena"\nscorer = "task_score"\n{defaults}'
        f'[tasks.T]\nfile = "t.py"\ninstruction = "do it"\n[conditions.c]\n{condition}'
    )
    return experiments.load(path)


def test_every_run_setting_must_come_from_the_experiments(tmp_path):
    config = mini_config(tmp_path, 'policy = "yam_scripted"\n', defaults="epochs = 2\n")
    with pytest.raises(ValidationError) as caught:
        experiments.resolve(config, "T", "c", root=tmp_path)
    assert errors(caught.value) == {(("max_steps",), "missing"), (("seed",), "missing")}


def test_a_run_needs_at_least_one_epoch_and_step(tmp_path):
    config = mini_config(tmp_path, 'policy = "yam_scripted"\n')
    with pytest.raises(ValidationError) as caught:
        experiments.resolve(config, "T", "c", epochs=0, root=tmp_path)
    assert errors(caught.value) == {(("epochs",), "greater_than")}


def test_the_wait_follows_yam_arenas_control_rate_when_the_experiments_set_none(tmp_path):
    run = experiments.resolve(mini_config(tmp_path, 'policy = "yam_scripted"\n'), "T", "c", root=tmp_path)
    assert run.timeout_s() == 120 + 2 * 192  # 4 x 480 steps / 10 Hz


def test_a_missing_task_file_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError, match=r"task\.py"):
        experiments.resolve(experiments.load(), "T1", "dream", root=tmp_path)


@pytest.mark.parametrize("value", [False, True, 0, 0.03, "a b", "dreamlabs/dream-1-beta", "none", "true", "10", "007"])
def test_values_read_back_as_written(value):
    assert _parse_value(experiments._value(value)) == value


def test_the_plan_command_refuses_an_unknown_condition_without_a_traceback(capsys):
    with pytest.raises(SystemExit) as stop:
        experiments.main(["plan", "T1", "nope"])
    assert stop.value.code == 2
    assert capsys.readouterr().err.startswith("no condition 'nope'")


def test_the_plan_command_prints_json(capsys):
    assert experiments.main(["plan", "T1", "dream", "--epochs", "3"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["trials"] == 3 and "--epochs 3" in plan["command"]


def test_the_cap_condition_plays_the_oracle_program_on_the_recording_embodiment():
    run = t1("cap")
    got = parsed(run.argv())
    assert (got["policy"], got["embodiment"], run.requests()) == ("cap", "yam_arena_rec", None)
    # The program is relative to the task's folder. hold_s = inf arrives as the string "inf" (inspect-robots keeps
    # non-finite floats as text), which CapPolicy turns back into a float: it holds until the episode ends.
    assert got["policy_args"] == {"program": "cap_oracle.py", "hold_s": "inf"}
    assert got["embodiment_args"]["task"] == "task.py" and got["embodiment_args"]["object_jitter"] == 0.03
    assert (got["epochs"], got["seed"]) == (10, 0)  # the same layouts as Dream-1's
    assert run.file == "tasks/T1/task.py"  # every condition but the demo runs the task itself


def test_availability_says_which_runs_can_start_and_why_not(tmp_path):
    (tmp_path / "t.py").write_text("")
    (tmp_path / "prog.py").write_text("")
    path = tmp_path / "experiments.toml"
    path.write_text(
        '[defaults]\nembodiment = "yam_arena"\nscorer = "task_score"\nmax_steps = 480\nepochs = 2\nseed = 0\n'
        '[tasks.T]\nfile = "t.py"\ninstruction = "do it"\n'
        '[conditions.scripted]\npolicy = "yam_scripted"\n'
        '[conditions.have]\npolicy = "cap"\n[conditions.have.policy_args]\nprogram = "prog.py"\n'
        '[conditions.lack]\npolicy = "cap"\n[conditions.lack.policy_args]\nprogram = "nope.py"\n'
    )
    status = experiments.availability(experiments.load(path), tmp_path)
    assert status["T"]["scripted"] is None and status["T"]["have"] is None
    table = experiments.availability_table(status)
    row = next(line for line in table.splitlines() if line.startswith("T "))
    assert row.split() == ["T", "✓", "✓", "✗"]
    assert "T lack: no program nope.py" in table


def test_the_list_command_adds_the_table_of_runs_that_can_start(capsys):
    assert experiments.main(["list"]) == 0
    out = capsys.readouterr().out.splitlines()
    assert "task T1: 9-volt battery into the picking bin, four blocks as distractors" in out
    assert "condition dream: --policy dream (spends Dream-1 credits)" in out
    assert "condition cap: --policy cap" in out  # free: no note
    assert any(line.startswith("runs that can start") for line in out)


def test_a_cap_policy_condition_needs_its_program_beside_the_task_file(tmp_path):
    config = experiments.load()
    (tmp_path / "tasks" / "T1").mkdir(parents=True)
    (tmp_path / "tasks" / "T1" / "task.py").write_text("")
    with pytest.raises(FileNotFoundError, match=r"cap_oracle\.py"):
        experiments.resolve(config, "T1", "cap", root=tmp_path)

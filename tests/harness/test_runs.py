"""Run names and their log folders, on this Mac and on the instance."""

from __future__ import annotations

import pytest

from phd_cap.harness import runs


def test_run_names_split_back_and_name_their_log_folders(tmp_path):
    assert runs.parse_name("T1-dream") == ("T1", "dream", "")
    assert runs.parse_name("T1-cap_oracle-pilot-2") == ("T1", "cap_oracle", "pilot-2")
    folder = runs.logs_dir("T1-dream-pilot", tasks=tmp_path)
    assert folder == tmp_path / "T1" / "logs" / "dream-pilot"
    assert runs.logs_name(folder) == "T1-dream-pilot"
    assert runs.remote_logs("T1-dream-pilot") == "yam-eval/T1-dream-pilot"


@pytest.mark.parametrize("bad", ["T1", "T1-", "T1 x-dream", "../T1-dream", "T1-dream-", "T1-dream-/../../x"])
def test_anything_else_is_not_a_run_name(bad):
    with pytest.raises(ValueError, match="not a run name"):
        runs.parse_name(bad)
    with pytest.raises(ValueError, match="not a run name"):
        runs.remote_logs(bad)


def test_a_run_name_is_made_from_parts_that_split_back():
    assert runs.run_name("T1", "dream") == "T1-dream"
    assert runs.run_name("T1", "cap_oracle", "pilot-2") == "T1-cap_oracle-pilot-2"
    for parts in [("T1", "dre-am"), ("", "dream"), ("T1", ""), ("T1", "dream", "../x")]:
        with pytest.raises(ValueError, match="not a run name"):
            runs.run_name(*parts)


def test_the_command_prints_the_folders_or_the_name_of_a_task_and_condition(capsys):
    assert runs.main(["T1", "dream"]) == 0
    assert capsys.readouterr().out.strip() == str(runs.TASKS / "T1" / "logs" / "dream")
    assert runs.main(["T1", "dream", "--tag", "pilot", "--remote"]) == 0
    assert capsys.readouterr().out.strip() == "yam-eval/T1-dream-pilot"
    assert runs.main(["T1", "dream", "--name"]) == 0
    assert capsys.readouterr().out.strip() == "T1-dream"


@pytest.mark.parametrize("argv", [["T1-dream"], ["T1", "dre-am"], ["T1", "dream", "--remote", "--name"]])
def test_the_command_refuses_anything_else(argv):
    with pytest.raises(SystemExit) as stop:
        runs.main(argv)
    assert stop.value.code == 2

"""The capture of development layouts for the vision perception: where its probes put a part, and its seed rule."""

from __future__ import annotations

import numpy as np
import pytest

from phd_cap.harness import capture, experiments
from phd_cap.harness.runs import TASKS

BIN = {"low": [0.226, -0.1375, 0.75], "high": [0.4535, 0.1375, 0.886]}  # T1's bin: x 0.2275, y 0.275, z 0.136
BATTERY = {"low": [0.18, -0.01, 0.75], "high": [0.2, 0.02, 0.80]}


def test_a_probe_puts_the_part_just_above_the_floor_in_the_middle_and_near_each_end_wall():
    shifts = capture.probe_shifts(BATTERY, BIN)
    centre = np.array([0.19, 0.005, 0.775])
    middle, front, back = (centre + shifts[spot] for spot in capture.SPOTS)
    assert middle == pytest.approx([0.33975, 0.0, 0.75 + 0.01 + 0.025])
    assert front[0] == pytest.approx(0.226 + capture.PROBE_MARGIN + 0.01)  # its near face that far inside the wall
    assert back[0] == pytest.approx(0.4535 - capture.PROBE_MARGIN - 0.01)
    assert front[1:] == pytest.approx(middle[1:]) and back[1:] == pytest.approx(middle[1:])


def test_the_evaluated_seed_is_refused(tmp_path, capsys):
    with pytest.raises(SystemExit) as stop:
        capture.main([str(TASKS / "T1" / "task.py"), "--out", str(tmp_path), "--seed", "0"])
    assert stop.value.code == 2 and "seed 0 gives the evaluated layouts" in capsys.readouterr().err
    assert not list(tmp_path.iterdir())  # refused before anything is captured


def test_states_and_cameras_are_written_as_plain_lists():
    from yam_arena.task_file import ObjectState

    from phd_cap.harness.embodiment import Frame

    pos = np.array([0.3, 0.0, 0.8])
    states = {"battery": ObjectState(pos, np.array([0, 0, 0, 1.0]), np.zeros(3), np.zeros(3), pos - 0.01, pos + 0.01)}
    assert capture.states_json(states)["battery"] == {
        "pos": [0.3, 0.0, 0.8],
        "quat_xyzw": [0.0, 0.0, 0.0, 1.0],
        "low": pytest.approx([0.29, -0.01, 0.79]),
        "high": pytest.approx([0.31, 0.01, 0.81]),
    }
    frame = Frame(np.zeros((720, 1280, 3), np.uint8), np.array([0.1, 0, 1.2]), np.array([0, 0, 0, 1.0]), np.eye(3))
    assert capture.frames_json({"top_cam": frame})["top_cam"] == {
        "pos": [0.1, 0.0, 1.2],
        "rot_xyzw_ros": [0.0, 0.0, 0.0, 1.0],
        "k": np.eye(3).tolist(),
    }


def test_the_embodiment_options_are_a_run_s_from_experiments_toml():
    task_file = TASKS / "T1" / "task.py"
    assert capture.run_embodiment_args(task_file) == experiments.load().defaults.embodiment_args

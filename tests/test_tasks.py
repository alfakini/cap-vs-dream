"""What every task shares: the picking bin is copied into each task file, and every copy must stay T1's, and every
loose part has yam_arena's friction for graspable objects."""

from __future__ import annotations

import pytest
from yam_arena import task_file
from yam_arena.constants import GRIPPY_FRICTION

from phd_cap.harness import experiments
from phd_cap.harness.runs import REPO_ROOT
from phd_cap.harness.simready import SimReady

BIN_CONSTANTS = ("BIN_SCALE", "BIN_XY", "BIN_YAW", "BIN_HALF", "BIN_FLOOR", "BIN_BACK")
TASKS = experiments.load().tasks
EVERY_TASK = pytest.mark.parametrize("name", sorted(TASKS))


def load(name: str) -> task_file.TaskFile:
    return task_file.load(REPO_ROOT / TASKS[name].file)


@EVERY_TASK
def test_every_tasks_bin_is_t1s(name):
    """A task file is loaded by path and cannot import its neighbours, and its sha256 is the task's revision. So each
    carries its own copy of the bin, and this test fails when a copy drifts."""
    assert len(TASKS) >= 2  # there is a copy to compare
    first, module = load("T1").module, load(name).module
    assert module.BIN == first.BIN, "the bin is not T1's"
    for constant in BIN_CONSTANTS:
        assert getattr(module, constant) == getattr(first, constant), f"{constant} is not T1's"


@EVERY_TASK
def test_every_loose_part_has_yam_arenas_grippy_friction_and_every_fixed_prop_its_files(name):
    """yam_arena gives its own graspable objects GRIPPY_FRICTION (T1's blocks get it from yam_arena): a SimReady part
    gets it from its ``friction``. The boxes keep the cardboard their files bind."""
    props = [spec for spec in load(name).objects if isinstance(spec, SimReady)]
    assert any(spec.free for spec in props) and not all(spec.free for spec in props), "nothing checked"
    for spec in props:
        want = GRIPPY_FRICTION if spec.free else None
        assert spec.friction == want, f"{spec.name}.friction is {spec.friction}"

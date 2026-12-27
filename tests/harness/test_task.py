"""The task plugin's replay of chosen trials (``-T trials=2,4,6``): each trial gets the seed, and so the layout, of the
trial it replays. Checked through inspect-robots' own eval loop, on its mock embodiment."""

from __future__ import annotations

import dataclasses

import pytest
from inspect_robots.mock.cubepick import CubePickEmbodiment
from inspect_robots.mock.policies import NoopPolicy
from inspect_robots.rollout import derive_seed

from phd_cap.harness import task


class Seeds(CubePickEmbodiment):
    """The mock embodiment, keeping the seed of each reset: one per trial."""

    def __init__(self) -> None:
        super().__init__()
        self.seeds: list[int | None] = []

    def reset(self, scene, *, seed=None):
        self.seeds.append(seed)
        return super().reset(scene, seed=seed)


@pytest.fixture
def run(tmp_path, monkeypatch):
    """A run of our task with ``epochs`` and ``trials``, as ``inspect-robots run --epochs`` builds it."""
    # The replay swaps the seed function for the process: put the original back after the test.
    monkeypatch.setattr(task.EVAL_LOOP, "derive_seed", task.EVAL_LOOP.derive_seed)

    def run(epochs: int, trials="", seed: int = 0):
        built = dataclasses.replace(
            task.phd_cap_task("T5", "sort the parts", "episode_length", 2, trials), epochs=epochs
        )
        robot = Seeds()
        (log,) = task.EVAL_LOOP.eval(
            built, NoopPolicy(), robot, log_dir=str(tmp_path), seed=seed, store_actions=False, store_records=False
        )
        return robot.seeds, log

    return run


def test_a_replay_gives_each_trial_the_seed_of_the_trial_it_replays(run):
    seeds, log = run(3, "2,4,6")
    assert seeds == [derive_seed(0, None, epoch) for epoch in (2, 4, 6)]
    assert log.samples[0].scene_metadata == {"trials": [2, 4, 6]}  # the log says which trials it replayed


def test_the_loop_the_replay_patches_is_the_one_that_seeds_the_trials():
    assert task.EVAL_LOOP.__name__ == "inspect_robots.eval" and task.EVAL_LOOP.derive_seed is derive_seed


def test_one_trial_reaches_the_plugin_as_a_number_or_as_text():
    assert task.parse_trials(8) == [8] and task.parse_trials("8") == [8] and task.parse_trials("") == []


def test_without_trials_the_seeds_are_inspect_robots_own(run):
    seeds, log = run(3, seed=7)
    assert seeds == [derive_seed(7, None, epoch) for epoch in range(3)]
    assert log.samples[0].scene_metadata == {}


def test_a_run_with_more_epochs_than_trials_stops_before_a_layout_it_was_not_given(run):
    with pytest.raises(ValueError, match="past the 2 trial"):
        run(3, "2,4")


@pytest.mark.parametrize("trials", ["2,x", "-1", "3,3"])
def test_trials_are_epochs_counted_from_zero_each_once(trials):
    with pytest.raises(ValueError, match="trials="):
        task.parse_trials(trials)

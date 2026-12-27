"""Intervals and the paired test."""

from __future__ import annotations

import pytest

pytest.importorskip("scipy")  # the analysis runs on the Mac: the instance's Arena venv may not have it

from phd_cap.analysis import stats


def test_the_wilson_interval_of_ten_trials_is_wide_and_stays_within_zero_and_one():
    interval = stats.wilson(10, 10)
    assert interval.low == pytest.approx(0.722, abs=0.001) and interval.high == pytest.approx(1.0)
    assert stats.wilson(2, 10).low == pytest.approx(0.057, abs=0.001)


def test_the_bootstrap_interval_of_a_mean_is_seeded_and_collapses_when_nothing_varies():
    flat = stats.bootstrap_mean([1.0] * 10)
    assert (flat.low, flat.high) == (1.0, 1.0)
    # Fine-grained on purpose: with scores on a coarse grid (0 and 1, or eighths) every seed gives the same interval.
    scores = [0.031, 0.117, 0.243, 0.296, 0.372, 0.528, 0.581, 0.664, 0.819, 0.973]  # their mean is 0.46
    first, again, other = stats.bootstrap_mean(scores), stats.bootstrap_mean(scores), stats.bootstrap_mean(scores, 1)
    assert (first.low, first.high) == (again.low, again.high)  # the same resamples
    assert (first.low, first.high) != (other.low, other.high)  # and others with another seed
    assert first.low < 0.46 < first.high and other.low < 0.46 < other.high


def test_mcnemar_counts_the_four_outcomes_and_tests_the_discordant_pairs():
    a = [True, True, False, False, False, False, False, False, False, False]
    b = [True, True, True, True, True, True, True, True, True, True]
    paired = stats.mcnemar(a, b)
    assert (paired.both, paired.only_a, paired.only_b, paired.neither, paired.n) == (2, 0, 8, 0, 10)
    assert paired.p == pytest.approx(2 * 0.5**8)  # 8 pairs, all one way


def test_mcnemar_with_no_discordant_pair_is_one_and_a_tie_is_not_significant():
    assert stats.mcnemar([True, False], [True, False]).p == 1.0
    assert stats.mcnemar([True, False, True, False], [False, True, False, True]).p == 1.0


def test_paired_runs_need_the_same_number_of_trials():
    with pytest.raises(ValueError, match="same number"):
        stats.mcnemar([True], [True, False])


def test_compare_pairs_the_shared_epochs_and_needs_two_of_them():
    shared, paired = stats.compare({0: True, 1: True, 2: False}, {1: False, 2: False, 3: True})
    assert shared == [1, 2] and (paired.only_a, paired.neither) == (1, 1)
    assert stats.compare({0: True, 1: True}, {1: False, 5: True}) is None

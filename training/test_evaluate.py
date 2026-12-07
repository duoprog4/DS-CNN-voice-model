"""Unit tests for :mod:`training.evaluate`.

Run from the repository root::

    python -m pytest training/test_evaluate.py -q
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from training.evaluate import (
    compute_window_metrics,
    evaluate_stream,
    simulate_stream_triggers,
)


# ---------------------------------------------------------------------------
# compute_window_metrics
# ---------------------------------------------------------------------------
def test_perfect_separation_hits_required_recall_with_zero_fa():
    result = compute_window_metrics(
        [0.9, 0.8], {"own_neg": [0.1, 0.2]}, {"own_neg": 1.0}
    )
    assert result["recall"] == pytest.approx(1.0)
    assert result["fa_per_hour"] == pytest.approx(0.0)
    assert result["per_bucket_fa_counts"] == {"own_neg": 0}
    assert result["per_bucket_fa_rates"] == {"own_neg": 0.0}
    assert result["threshold"] <= 0.8
    assert result["threshold"] > 0.2
    assert result["feasible"] is True


def test_threshold_buys_recall_up_to_fa_budget():
    # At 0.6 recall is 1.0 and one FA (exactly at the budget); at 0.7 recall
    # drops to 0.5 with no FA.  The budget allows the higher-recall point.
    result = compute_window_metrics(
        [0.9, 0.6], {"own_neg": [0.7, 0.2]}, {"own_neg": 1.0}, 1.0
    )
    assert result["threshold"] == pytest.approx(0.6)
    assert result["recall"] == pytest.approx(1.0)
    assert result["fa_per_hour"] == pytest.approx(1.0)
    assert result["per_bucket_fa_counts"] == {"own_neg": 1}


def test_strict_budget_rejects_the_noisier_threshold():
    result = compute_window_metrics(
        [0.9, 0.6], {"own_neg": [0.7, 0.2]}, {"own_neg": 1.0}, 0.5
    )
    assert result["recall"] == pytest.approx(0.5)
    assert result["fa_per_hour"] == pytest.approx(0.0)
    # Highest threshold retaining the one reachable positive (0.9).
    assert result["threshold"] == pytest.approx(0.9)


def test_per_bucket_counts_and_rates():
    result = compute_window_metrics(
        [0.95, 0.85, 0.5],
        {"own_neg": [0.9, 0.1], "near_miss": [0.8]},
        {"own_neg": 1.0, "near_miss": 2.0},
        1.0,
    )
    # Recall 1.0 at 0.5 costs one FA per bucket = 2 / 3 hours.
    assert result["threshold"] == pytest.approx(0.5)
    assert result["recall"] == pytest.approx(1.0)
    assert result["fa_per_hour"] == pytest.approx(2.0 / 3.0)
    assert result["per_bucket_fa_counts"] == {"own_neg": 1, "near_miss": 1}
    assert result["per_bucket_fa_rates"] == pytest.approx(
        {"own_neg": 1.0, "near_miss": 0.5}
    )
    assert result["total_fa"] == 2
    assert result["total_hours"] == pytest.approx(3.0)


def test_rates_use_per_bucket_hours():
    fixed = compute_window_metrics(
        [0.99],
        {"own_neg": [0.9], "other_neg": [0.95]},
        {"own_neg": 1.0, "other_neg": 3.0},
        threshold=0.9,
    )
    assert fixed["per_bucket_fa_counts"] == {"own_neg": 1, "other_neg": 1}
    assert fixed["per_bucket_fa_rates"] == pytest.approx(
        {"own_neg": 1.0, "other_neg": 1.0 / 3.0}
    )
    assert fixed["fa_per_hour"] == pytest.approx(2.0 / 4.0)

    auto = compute_window_metrics(
        [0.99],
        {"own_neg": [0.9], "other_neg": [0.95]},
        {"own_neg": 1.0, "other_neg": 3.0},
        1.0,
    )
    # Same recall, fewer FAs wins the tie-break; 0.99 clears every negative.
    assert auto["threshold"] == pytest.approx(0.99)
    assert auto["per_bucket_fa_counts"] == {"own_neg": 0, "other_neg": 0}
    assert auto["fa_per_hour"] == pytest.approx(0.0)


def test_empty_negative_set_gives_full_recall_and_zero_fa():
    result = compute_window_metrics([0.9, 0.4], {}, {})
    assert result["recall"] == pytest.approx(1.0)
    assert result["fa_per_hour"] == pytest.approx(0.0)
    assert result["per_bucket_fa_counts"] == {}
    assert result["per_bucket_fa_rates"] == {}
    # Highest threshold that still accepts every positive.
    assert result["threshold"] == pytest.approx(0.4)


def test_scalar_hours_are_split_proportionally():
    result = compute_window_metrics(
        [0.9],
        {"a": [0.1, 0.2], "b": [0.3, 0.4]},
        1.0,
        threshold=0.0,
    )
    assert result["total_hours"] == pytest.approx(1.0)
    assert result["per_bucket_fa_counts"] == {"a": 2, "b": 2}
    # 2 windows each => 0.5 h each, 4 FAs over 1 h total.
    assert result["per_bucket_fa_rates"] == pytest.approx({"a": 4.0, "b": 4.0})
    assert result["fa_per_hour"] == pytest.approx(4.0)


def test_zero_negative_hours_with_fa_is_infinite_until_threshold_clears_them():
    result = compute_window_metrics(
        [0.9], {"a": [0.9]}, {"a": 0.0}, target_fa_per_hour=0.0
    )
    assert result["recall"] == pytest.approx(0.0)
    assert result["fa_per_hour"] == pytest.approx(0.0)
    assert result["per_bucket_fa_counts"] == {"a": 0}
    assert result["threshold"] > 0.9

    at_threshold = compute_window_metrics(
        [0.9], {"a": [0.9]}, {"a": 0.0}, threshold=0.9
    )
    assert at_threshold["fa_per_hour"] == math.inf
    assert at_threshold["per_bucket_fa_rates"] == {"a": math.inf}
    assert at_threshold["feasible"] is False


def test_zero_hours_with_no_fa_is_zero_not_infinite():
    result = compute_window_metrics(
        [0.9], {"a": [0.1]}, {"a": 0.0}, threshold=0.5
    )
    assert result["fa_per_hour"] == 0.0
    assert result["per_bucket_fa_rates"] == {"a": 0.0}


def test_empty_bucket_is_reported_with_zero_counts():
    result = compute_window_metrics(
        [0.8],
        {"a": [], "b": [0.2]},
        {"a": 0.5, "b": 0.5},
        threshold=0.0,
    )
    assert result["per_bucket_fa_counts"] == {"a": 0, "b": 1}
    assert result["per_bucket_fa_rates"] == {"a": 0.0, "b": 2.0}
    assert result["n_neg"] == 1


def test_threshold_is_inclusive():
    result = compute_window_metrics(
        [0.5], {"a": [0.5]}, {"a": 1.0}, threshold=0.5
    )
    assert result["recall"] == pytest.approx(1.0)
    assert result["fa_per_hour"] == pytest.approx(1.0)
    assert result["per_bucket_fa_counts"] == {"a": 1}


def test_auto_metrics_match_fixed_threshold_replay():
    pos = np.array([0.95, 0.8, 0.55, 0.2])
    neg = {"own_neg": np.array([0.9, 0.7, 0.6, 0.1]), "noise": np.array([0.75])}
    hours = {"own_neg": 2.0, "noise": 1.0}
    auto = compute_window_metrics(pos, neg, hours, target_fa_per_hour=1.0)
    replay = compute_window_metrics(
        pos, neg, hours, target_fa_per_hour=1.0, threshold=auto["threshold"]
    )
    for key in (
        "threshold",
        "recall",
        "fa_per_hour",
        "per_bucket_fa_counts",
        "per_bucket_fa_rates",
    ):
        assert replay[key] == auto[key]


def test_tie_break_prefers_lower_fa_then_higher_threshold():
    result = compute_window_metrics(
        [0.9], {"a": [0.5]}, {"a": 1.0}, target_fa_per_hour=1.0
    )
    # Both 0.5 and 0.9 keep recall at 1.0 and are feasible; 0.9 has fewer FAs.
    assert result["threshold"] == pytest.approx(0.9)
    assert result["per_bucket_fa_counts"] == {"a": 0}


def test_infinite_budget_selects_zero_fa_operating_point():
    result = compute_window_metrics(
        [0.9, 0.8], {"a": [0.7, 0.3]}, {"a": 1.0}, target_fa_per_hour=math.inf
    )
    assert result["recall"] == pytest.approx(1.0)
    assert result["fa_per_hour"] == pytest.approx(0.0)
    assert result["threshold"] == pytest.approx(0.8)


def test_no_feasible_positive_point_still_returns_zero_accepts():
    result = compute_window_metrics(
        [0.2], {"a": [0.9]}, {"a": 1.0}, target_fa_per_hour=0.0
    )
    assert result["recall"] == pytest.approx(0.0)
    assert result["fa_per_hour"] == pytest.approx(0.0)
    assert result["threshold"] > 0.9


def test_fixed_threshold_can_be_infeasible_but_still_reported():
    result = compute_window_metrics(
        [0.9], {"a": [0.95]}, {"a": 1.0}, target_fa_per_hour=0.1, threshold=0.5
    )
    assert result["recall"] == pytest.approx(1.0)
    assert result["fa_per_hour"] == pytest.approx(1.0)
    assert result["feasible"] is False


def test_hours_mapping_with_extra_keys_is_ignored():
    result = compute_window_metrics(
        [0.9], {"a": [0.1]}, {"a": 1.0, "unused": 99.0}, threshold=0.5
    )
    assert result["total_hours"] == pytest.approx(1.0)
    assert set(result["per_bucket_fa_counts"]) == {"a"}


@pytest.mark.parametrize("bad_pos", [[], np.array([])])
def test_empty_positives_rejected(bad_pos):
    with pytest.raises(ValueError, match="pos_scores"):
        compute_window_metrics(bad_pos, {"a": [0.1]}, {"a": 1.0})


@pytest.mark.parametrize("bad_score", [math.nan, math.inf, -math.inf])
def test_non_finite_scores_rejected(bad_score):
    with pytest.raises(ValueError, match="non-finite"):
        compute_window_metrics([0.9], {"a": [bad_score]}, {"a": 1.0})


def test_missing_bucket_hours_rejected():
    with pytest.raises(ValueError, match="missing bucket"):
        compute_window_metrics([0.9], {"a": [0.1]}, {"b": 1.0})


@pytest.mark.parametrize("bad_hours", [-1.0, math.nan, math.inf])
def test_invalid_hours_rejected(bad_hours):
    with pytest.raises(ValueError, match="neg_hours"):
        compute_window_metrics([0.9], {"a": [0.1]}, {"a": bad_hours})


@pytest.mark.parametrize("bad_target", [-0.1, math.nan])
def test_invalid_fa_target_rejected(bad_target):
    with pytest.raises(ValueError, match="target_fa_per_hour"):
        compute_window_metrics([0.9], {"a": [0.1]}, {"a": 1.0}, bad_target)


def test_non_mapping_negatives_rejected():
    with pytest.raises(TypeError, match="mapping"):
        compute_window_metrics([0.9], [0.1], {"a": 1.0})


def test_non_string_bucket_rejected():
    with pytest.raises(TypeError, match="strings"):
        compute_window_metrics([0.9], {1: [0.1]}, {1: 1.0})


def test_multidimensional_pos_scores_rejected():
    with pytest.raises(ValueError, match="one-dimensional"):
        compute_window_metrics(np.zeros((2, 2)), {"a": [0.1]}, {"a": 1.0})


@pytest.mark.parametrize("bad_threshold", [math.nan, math.inf])
def test_non_finite_fixed_threshold_rejected(bad_threshold):
    with pytest.raises(ValueError, match="threshold"):
        compute_window_metrics([0.9], {"a": [0.1]}, {"a": 1.0}, threshold=bad_threshold)


def test_inputs_are_not_mutated():
    pos = [0.9, 0.2]
    neg = {"a": [0.8, 0.1]}
    compute_window_metrics(pos, neg, {"a": 1.0})
    assert pos == [0.9, 0.2]
    assert neg == {"a": [0.8, 0.1]}


# ---------------------------------------------------------------------------
# simulate_stream_triggers
# ---------------------------------------------------------------------------
def test_two_of_three_triggers_on_second_hit():
    assert simulate_stream_triggers([0.1, 0.9, 0.9, 0.9], 0.5) == [2]


def test_two_of_three_allows_non_consecutive_hits():
    assert simulate_stream_triggers([0.9, 0.1, 0.9, 0.9], 0.5) == [2]


def test_latch_prevents_repeated_triggers_while_held():
    assert simulate_stream_triggers([0.9, 0.9, 0.9, 0.9, 0.9], 0.5) == [1]


def test_rearm_after_probability_drops():
    assert simulate_stream_triggers([0.9, 0.9, 0.1, 0.9, 0.9], 0.5) == [1, 4]


def test_rearm_clears_stale_hits():
    probs = [0.9, 0.9, 0.1, 0.9, 0.1, 0.9, 0.9]
    # The single hit at index 3 cannot join a pre-drop hit, but it can pair
    # with the new hit at index 5, so the second trigger fires at 5.
    assert simulate_stream_triggers(probs, 0.5) == [1, 5]
    # With no second new hit, the re-armed detector stays silent.
    assert simulate_stream_triggers([0.9, 0.9, 0.1, 0.9, 0.1, 0.1], 0.5) == [1]


def test_single_hit_rule_triggers_immediately():
    assert simulate_stream_triggers([0.9, 0.9, 0.1, 0.9], 0.5, min_hits=1) == [0, 3]


def test_three_of_three_requires_full_window():
    assert simulate_stream_triggers([0.9, 0.9, 0.9, 0.9], 0.5, min_hits=3) == [2]


def test_three_of_five_sliding_window():
    probs = [0.9, 0.1, 0.9, 0.1, 0.9]
    assert simulate_stream_triggers(probs, 0.5, min_hits=3, window_size=5) == [4]


def test_threshold_is_inclusive_in_stream():
    assert simulate_stream_triggers([0.5, 0.5], 0.5) == [1]


def test_empty_stream_returns_no_triggers():
    assert simulate_stream_triggers([], 0.5) == []
    assert simulate_stream_triggers(np.array([], dtype=float), 0.5) == []


def test_stream_never_crosses_threshold_returns_nothing():
    assert simulate_stream_triggers([0.1, 0.2, 0.3], 0.5) == []


@pytest.mark.parametrize(
    "min_hits,window_size", [(0, 3), (4, 3), (2, 0), (-1, 3), (1, -3)]
)
def test_invalid_stream_parameters_rejected(min_hits, window_size):
    with pytest.raises(ValueError):
        simulate_stream_triggers([0.9], 0.5, min_hits, window_size)


@pytest.mark.parametrize("bad", [1.5, "2", None])
def test_non_integer_stream_parameters_rejected(bad):
    with pytest.raises(TypeError):
        simulate_stream_triggers([0.9], 0.5, min_hits=bad)
    with pytest.raises(TypeError):
        simulate_stream_triggers([0.9], 0.5, window_size=bad)


@pytest.mark.parametrize("bad_threshold", [math.nan, math.inf])
def test_stream_non_finite_threshold_rejected(bad_threshold):
    with pytest.raises(ValueError, match="threshold"):
        simulate_stream_triggers([0.9], bad_threshold)


def test_stream_multidimensional_input_rejected():
    with pytest.raises(ValueError, match="one-dimensional"):
        simulate_stream_triggers([[0.9, 0.8]], 0.5)


# ---------------------------------------------------------------------------
# evaluate_stream
# ---------------------------------------------------------------------------
def test_stream_recall_and_false_accepts_per_hour():
    result = evaluate_stream(
        [[0.1, 0.9, 0.9], [0.9]],
        {"own_neg": [[0.9, 0.9], [0.1]]},
        0.5,
        hop_s=0.1,
    )
    assert result["recall"] == pytest.approx(0.5)
    assert result["n_pos_detected"] == 1
    assert result["n_pos_clips"] == 2
    assert result["per_bucket_fa_counts"] == {"own_neg": 1}
    assert result["total_fa"] == 1
    assert result["total_windows"] == 3
    hours = 3 * 0.1 / 3600.0
    assert result["total_hours"] == pytest.approx(hours)
    assert result["fa_per_hour"] == pytest.approx(1.0 / hours)
    assert result["per_bucket_fa_rates"] == pytest.approx({"own_neg": 1.0 / hours})


def test_stream_per_bucket_rates_use_each_buckets_windows():
    result = evaluate_stream(
        [[0.9, 0.9]],
        {"own_neg": [[0.9, 0.9]], "near_miss": [[0.9, 0.9]]},
        0.5,
        hop_s=0.1,
    )
    hours = 2 * 0.1 / 3600.0
    assert result["per_bucket_fa_counts"] == {"own_neg": 1, "near_miss": 1}
    assert result["per_bucket_fa_rates"] == pytest.approx(
        {"own_neg": 1.0 / hours, "near_miss": 1.0 / hours}
    )
    assert result["per_bucket_windows"] == {"own_neg": 2, "near_miss": 2}
    assert result["per_bucket_false_clips"] == {"own_neg": 1, "near_miss": 1}
    assert result["fa_per_hour"] == pytest.approx(1.0 / hours)


def test_stream_hop_scales_hours_and_rate():
    at_100ms = evaluate_stream([[0.9, 0.9]], {"a": [[0.9, 0.9]]}, 0.5, 0.1)
    at_200ms = evaluate_stream([[0.9, 0.9]], {"a": [[0.9, 0.9]]}, 0.5, 0.2)
    assert at_200ms["total_hours"] == pytest.approx(2 * at_100ms["total_hours"])
    assert at_200ms["fa_per_hour"] == pytest.approx(at_100ms["fa_per_hour"] / 2)


def test_stream_latch_limits_a_held_negative_clip_to_one_event():
    result = evaluate_stream(
        [[0.9, 0.9]], {"a": [[0.9, 0.9, 0.9, 0.9]]}, 0.5, 0.1
    )
    assert result["per_bucket_fa_counts"] == {"a": 1}
    assert result["total_windows"] == 4
    assert result["per_bucket_windows"] == {"a": 4}


def test_stream_counts_repeated_events_after_rearm():
    result = evaluate_stream(
        [[0.9, 0.9]], {"a": [[0.9, 0.9, 0.1, 0.9, 0.9]]}, 0.5, 0.1
    )
    assert result["per_bucket_fa_counts"] == {"a": 2}
    assert result["per_bucket_false_clips"] == {"a": 1}


def test_stream_single_window_positive_cannot_trigger_two_of_three():
    result = evaluate_stream([[0.99]], {}, 0.5)
    assert result["recall"] == pytest.approx(0.0)
    assert result["n_pos_detected"] == 0
    assert result["fa_per_hour"] == 0.0


def test_stream_min_hits_override():
    result = evaluate_stream([[0.9]], {}, 0.5, 0.1, min_hits=1)
    assert result["recall"] == pytest.approx(1.0)
    assert result["min_hits"] == 1


def test_stream_accepts_2d_numpy_clips():
    probs = np.array([[0.1, 0.9, 0.9], [0.9, 0.1, 0.1]])
    result = evaluate_stream(probs, {}, 0.5)
    assert result["n_pos_clips"] == 2
    assert result["recall"] == pytest.approx(0.5)


def test_stream_empty_bucket_reported_as_zero():
    result = evaluate_stream(
        [[0.9, 0.9]], {"a": [], "b": [[0.1, 0.1]]}, 0.5, 0.1
    )
    assert result["per_bucket_fa_counts"] == {"a": 0, "b": 0}
    assert result["per_bucket_fa_rates"] == {"a": 0.0, "b": 0.0}
    assert result["n_neg_clips"] == 1


def test_stream_empty_numpy_bucket_is_zero_clips_not_an_empty_clip():
    result = evaluate_stream(
        np.array([[0.9, 0.9]]), {"a": np.array([])}, 0.5, 0.1
    )
    assert result["per_bucket_fa_counts"] == {"a": 0}
    assert result["per_bucket_windows"] == {"a": 0}


def test_stream_rejects_empty_positive_set():
    with pytest.raises(ValueError, match="pos_clips_probs"):
        evaluate_stream([], {"a": []}, 0.5)


def test_stream_rejects_empty_clip():
    with pytest.raises(ValueError, match="at least one window"):
        evaluate_stream([[]], {}, 0.5)


def test_stream_rejects_non_finite_probabilities():
    with pytest.raises(ValueError, match="non-finite"):
        evaluate_stream([[0.9, math.nan]], {}, 0.5)


@pytest.mark.parametrize("bad_hop", [0.0, -0.1, math.nan, math.inf])
def test_stream_rejects_invalid_hop(bad_hop):
    with pytest.raises(ValueError, match="hop_s"):
        evaluate_stream([[0.9, 0.9]], {}, 0.5, hop_s=bad_hop)


def test_stream_rejects_non_mapping_negatives():
    with pytest.raises(TypeError, match="mapping"):
        evaluate_stream([[0.9, 0.9]], [[0.9, 0.9]], 0.5)


@pytest.mark.parametrize("bad_threshold", [math.nan, math.inf])
def test_stream_rejects_non_finite_threshold(bad_threshold):
    with pytest.raises(ValueError, match="threshold"):
        evaluate_stream([[0.9, 0.9]], {}, bad_threshold)


def test_stream_inputs_are_not_mutated():
    pos = [[0.9, 0.9]]
    neg = {"a": [[0.9, 0.9]]}
    evaluate_stream(pos, neg, 0.5)
    assert pos == [[0.9, 0.9]]
    assert neg == {"a": [[0.9, 0.9]]}

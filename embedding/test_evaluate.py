"""Unit tests for :mod:`embedding.evaluate` (and enrollment helpers).

Run from the repository root::

    python -m pytest embedding/test_evaluate.py -q
"""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from embedding.enroll import (
    compute_centroid,
    save_voiceprint_header,
    save_voiceprint_json,
)
from embedding.evaluate import compute_eer, evaluate_owner_verification


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _brute_force_auc(scores: np.ndarray, labels: np.ndarray) -> float:
    targets = scores[labels == 1]
    impostors = scores[labels == 0]
    total = 0.0
    for target in targets:
        for impostor in impostors:
            if target > impostor:
                total += 1.0
            elif target == impostor:
                total += 0.5
    return total / (targets.size * impostors.size)


def _far_frr(scores: np.ndarray, labels: np.ndarray, threshold: float):
    targets = scores[labels == 1]
    impostors = scores[labels == 0]
    far = float(np.mean(impostors >= threshold))
    frr = float(np.mean(targets < threshold))
    return far, frr


# ---------------------------------------------------------------------------
# compute_eer: shape and contract
# ---------------------------------------------------------------------------
def test_compute_eer_returns_expected_keys_and_native_floats():
    result = compute_eer([0.9, 0.1], [1, 0])
    assert set(result) == {
        "eer",
        "threshold",
        "roc_auc",
        "far_at_eer",
        "frr_at_eer",
    }
    for value in result.values():
        assert isinstance(value, float)


def test_compute_eer_accepts_lists_and_boolean_labels():
    result = compute_eer([0.9, 0.8, 0.2, 0.1], [True, True, False, False])
    assert result["eer"] == pytest.approx(0.0)
    assert result["roc_auc"] == pytest.approx(1.0)


def test_compute_eer_does_not_modify_inputs():
    scores = np.array([0.9, 0.4, 0.8, 0.1])
    labels = np.array([1, 1, 0, 0])
    scores_copy = scores.copy()
    labels_copy = labels.copy()
    compute_eer(scores, labels)
    np.testing.assert_array_equal(scores, scores_copy)
    np.testing.assert_array_equal(labels, labels_copy)


# ---------------------------------------------------------------------------
# compute_eer: score-distribution cases
# ---------------------------------------------------------------------------
def test_perfect_separation_has_zero_eer_and_perfect_auc():
    scores = np.array([0.95, 0.90, 0.20, 0.10])
    labels = np.array([1, 1, 0, 0])
    result = compute_eer(scores, labels)

    assert result["eer"] == pytest.approx(0.0)
    assert result["far_at_eer"] == pytest.approx(0.0)
    assert result["frr_at_eer"] == pytest.approx(0.0)
    assert result["roc_auc"] == pytest.approx(1.0)
    # The EER threshold sits just above the highest impostor score.
    assert 0.20 < result["threshold"] < 0.90


def test_completely_inverted_scores_have_unit_eer_and_zero_auc():
    scores = np.array([0.10, 0.20, 0.80, 0.90])
    labels = np.array([1, 1, 0, 0])
    result = compute_eer(scores, labels)

    assert result["eer"] == pytest.approx(1.0)
    assert result["far_at_eer"] == pytest.approx(1.0)
    assert result["frr_at_eer"] == pytest.approx(1.0)
    assert result["roc_auc"] == pytest.approx(0.0)
    assert 0.20 < result["threshold"] <= 0.80


def test_identical_scores_give_chance_level_metrics():
    scores = np.full(6, 0.5)
    labels = np.array([1, 1, 1, 0, 0, 0])
    result = compute_eer(scores, labels)

    assert result["eer"] == pytest.approx(0.5)
    assert result["far_at_eer"] == pytest.approx(0.5)
    assert result["frr_at_eer"] == pytest.approx(0.5)
    assert result["roc_auc"] == pytest.approx(0.5)
    assert result["threshold"] == pytest.approx(0.5, abs=1e-12)


def test_known_overlap_example_eer_and_auc():
    # Targets win 6 of the 9 target/impostor comparisons -> AUC 2/3.
    # EER 1/3 because one of the three targets is rejected and one of the
    # three impostors is accepted at the same operating point.
    scores = np.array([0.9, 0.7, 0.5, 0.8, 0.6, 0.4])
    labels = np.array([1, 1, 1, 0, 0, 0])
    result = compute_eer(scores, labels)

    assert result["roc_auc"] == pytest.approx(2.0 / 3.0)
    assert result["eer"] == pytest.approx(1.0 / 3.0)
    assert result["threshold"] == pytest.approx(0.6, abs=1e-12)
    assert result["threshold"] > 0.6


def test_tie_between_one_target_and_one_impostor_is_half_auc():
    result = compute_eer([0.5, 0.5], [1, 0])
    assert result["roc_auc"] == pytest.approx(0.5)
    assert result["eer"] == pytest.approx(0.5)


def test_auc_matches_brute_force_with_many_ties():
    rng = np.random.default_rng(0)
    scores = np.round(rng.uniform(0.0, 1.0, size=60), 1)
    labels = np.array([1] * 25 + [0] * 35)
    result = compute_eer(scores, labels)
    assert result["roc_auc"] == pytest.approx(
        _brute_force_auc(scores, labels), abs=1e-12
    )


def test_auc_matches_brute_force_for_random_continuous_scores():
    rng = np.random.default_rng(7)
    scores = rng.normal(size=200)
    labels = rng.integers(0, 2, size=200)
    # Guarantee both classes.
    labels[0], labels[1] = 1, 0
    result = compute_eer(scores, labels)
    assert result["roc_auc"] == pytest.approx(
        _brute_force_auc(scores, labels), abs=1e-12
    )
    assert 0.0 <= result["eer"] <= 1.0


def test_eer_is_invariant_to_positive_score_scaling_and_offset():
    scores = np.array([0.9, 0.7, 0.5, 0.8, 0.6, 0.4])
    labels = np.array([1, 1, 1, 0, 0, 0])
    baseline = compute_eer(scores, labels)
    transformed = compute_eer(scores * 137.0 - 42.0, labels)

    assert transformed["eer"] == pytest.approx(baseline["eer"])
    assert transformed["roc_auc"] == pytest.approx(baseline["roc_auc"])


def test_eer_threshold_stays_inside_the_score_range():
    for scores in (
        np.array([1.0, 1.0, 1.0, 1.0]),
        np.array([0.9, 0.85, 0.3, 0.2]),
        np.array([0.1, 0.2, 0.8, 0.9]),
    ):
        labels = np.array([1, 1, 0, 0])
        result = compute_eer(scores, labels)
        assert float(scores.min()) <= result["threshold"] <= float(scores.max())


def test_eer_metrics_are_consistent_at_perfect_separation():
    scores = np.array([0.9, 0.85, 0.3, 0.2])
    labels = np.array([1, 1, 0, 0])
    result = compute_eer(scores, labels)
    far, frr = _far_frr(scores, labels, result["threshold"])
    assert far == pytest.approx(result["far_at_eer"])
    assert frr == pytest.approx(result["frr_at_eer"])


def test_far_frr_definition_at_a_known_threshold():
    scores = np.array([0.9, 0.6, 0.3, 0.8, 0.5, 0.1])
    labels = np.array([1, 1, 1, 0, 0, 0])
    far, frr = _far_frr(scores, labels, 0.6)
    assert far == pytest.approx(1.0 / 3.0)  # 0.8 accepted; 0.5, 0.1 rejected
    assert frr == pytest.approx(1.0 / 3.0)  # 0.3 rejected; 0.9, 0.6 accepted


# ---------------------------------------------------------------------------
# compute_eer: validation
# ---------------------------------------------------------------------------
def test_compute_eer_rejects_mismatched_lengths():
    with pytest.raises(ValueError, match="same length"):
        compute_eer([0.9, 0.1], [1])


def test_compute_eer_rejects_empty_scores():
    with pytest.raises(ValueError, match="must not be empty"):
        compute_eer([], [])


def test_compute_eer_rejects_non_one_dimensional_scores():
    with pytest.raises(ValueError, match="one-dimensional"):
        compute_eer([[0.9, 0.1]], [1, 0])


def test_compute_eer_rejects_non_finite_scores():
    with pytest.raises(ValueError, match="non-finite"):
        compute_eer([0.9, math.nan], [1, 0])
    with pytest.raises(ValueError, match="non-finite"):
        compute_eer([0.9, math.inf], [1, 0])


def test_compute_eer_rejects_non_binary_labels():
    with pytest.raises(ValueError, match=r"only 0 and 1"):
        compute_eer([0.9, 0.1], [1, 2])
    with pytest.raises(ValueError, match=r"only 0 and 1"):
        compute_eer([0.9, 0.1], [1, -1])


def test_compute_eer_rejects_single_class_labels():
    with pytest.raises(ValueError, match="at least one target"):
        compute_eer([0.9, 0.8], [1, 1])
    with pytest.raises(ValueError, match="at least one target"):
        compute_eer([0.1, 0.2], [0, 0])


# ---------------------------------------------------------------------------
# evaluate_owner_verification
# ---------------------------------------------------------------------------
def _orthonormal_setup():
    centroid = np.array([1.0, 0.0, 0.0])
    owners = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.98, 0.1, 0.0],
        ]
    )
    impostors = np.array(
        [
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [-1.0, 0.0, 0.0],
        ]
    )
    return centroid, owners, impostors


def test_owner_verification_perfect_separation_at_fixed_threshold():
    centroid, owners, impostors = _orthonormal_setup()
    result = evaluate_owner_verification(
        centroid, owners, impostors, threshold=0.65
    )

    assert set(result) == {
        "threshold",
        "owner_accept_rate",
        "impostor_reject_rate",
        "owner_cos_mean",
        "impostor_cos_mean",
        "eer",
    }
    assert result["threshold"] == pytest.approx(0.65)
    assert result["owner_accept_rate"] == pytest.approx(1.0)
    assert result["impostor_reject_rate"] == pytest.approx(1.0)
    assert result["eer"] == pytest.approx(0.0)
    assert result["owner_cos_mean"] > 0.9
    assert result["impostor_cos_mean"] == pytest.approx(-1.0 / 3.0)


def test_owner_verification_none_threshold_uses_eer_point():
    centroid, owners, impostors = _orthonormal_setup()
    result = evaluate_owner_verification(centroid, owners, impostors)
    assert result["eer"] == pytest.approx(0.0)
    # Highest impostor cosine is 0, so the EER threshold is just above it.
    assert 0.0 <= result["threshold"] < 0.9
    assert result["owner_accept_rate"] == pytest.approx(1.0)
    assert result["impostor_reject_rate"] == pytest.approx(1.0)


def test_owner_verification_rates_follow_the_threshold():
    centroid, owners, impostors = _orthonormal_setup()

    strict = evaluate_owner_verification(centroid, owners, impostors, 1.5)
    assert strict["owner_accept_rate"] == pytest.approx(0.0)
    assert strict["impostor_reject_rate"] == pytest.approx(1.0)

    permissive = evaluate_owner_verification(centroid, owners, impostors, -2.0)
    assert permissive["owner_accept_rate"] == pytest.approx(1.0)
    assert permissive["impostor_reject_rate"] == pytest.approx(0.0)


def test_owner_verification_eer_ignores_the_supplied_threshold():
    centroid, owners, impostors = _orthonormal_setup()
    low = evaluate_owner_verification(centroid, owners, impostors, -5.0)
    high = evaluate_owner_verification(centroid, owners, impostors, 5.0)
    assert low["eer"] == pytest.approx(high["eer"])


def test_owner_verification_normalises_centroid_and_embeddings():
    centroid = np.array([5.0, 0.0, 0.0])
    owners = np.array([[10.0, 0.0, 0.0]])
    impostors = np.array([[0.0, 2.0, 0.0]])
    result = evaluate_owner_verification(centroid, owners, impostors, 0.5)
    assert result["owner_cos_mean"] == pytest.approx(1.0)
    assert result["impostor_cos_mean"] == pytest.approx(0.0, abs=1e-12)
    assert result["owner_accept_rate"] == pytest.approx(1.0)
    assert result["impostor_reject_rate"] == pytest.approx(1.0)


def test_owner_verification_accepts_single_embeddings():
    result = evaluate_owner_verification(
        [1.0, 0.0], [1.0, 0.0], [0.0, 1.0], threshold=0.5
    )
    assert result["owner_accept_rate"] == pytest.approx(1.0)
    assert result["impostor_reject_rate"] == pytest.approx(1.0)


def test_owner_verification_rejects_dimension_mismatch():
    with pytest.raises(ValueError, match="embedding dimension"):
        evaluate_owner_verification(
            [1.0, 0.0], [[1.0, 0.0, 0.0]], [[0.0, 1.0]], threshold=0.5
        )
    with pytest.raises(ValueError, match="embedding dimension"):
        evaluate_owner_verification(
            [1.0, 0.0], [[1.0, 0.0]], [[0.0, 1.0, 0.0]], threshold=0.5
        )


def test_owner_verification_rejects_empty_embeddings():
    with pytest.raises(ValueError, match="must not be empty"):
        evaluate_owner_verification(
            [1.0, 0.0], np.empty((0, 2)), [[0.0, 1.0]], threshold=0.5
        )
    with pytest.raises(ValueError, match="must not be empty"):
        evaluate_owner_verification(
            [1.0, 0.0], [[1.0, 0.0]], np.empty((0, 2)), threshold=0.5
        )


def test_owner_verification_rejects_zero_vectors():
    with pytest.raises(ValueError, match="zero norm"):
        evaluate_owner_verification(
            [0.0, 0.0], [[1.0, 0.0]], [[0.0, 1.0]], threshold=0.5
        )
    with pytest.raises(ValueError, match="zero-norm"):
        evaluate_owner_verification(
            [1.0, 0.0], [[0.0, 0.0]], [[0.0, 1.0]], threshold=0.5
        )
    with pytest.raises(ValueError, match="zero-norm"):
        evaluate_owner_verification(
            [1.0, 0.0], [[1.0, 0.0]], [[0.0, 0.0]], threshold=0.5
        )


def test_owner_verification_rejects_non_finite_inputs():
    with pytest.raises(ValueError, match="non-finite"):
        evaluate_owner_verification(
            [math.nan, 0.0], [[1.0, 0.0]], [[0.0, 1.0]], threshold=0.5
        )
    with pytest.raises(ValueError, match="non-finite"):
        evaluate_owner_verification(
            [1.0, 0.0], [[math.inf, 0.0]], [[0.0, 1.0]], threshold=0.5
        )
    with pytest.raises(ValueError, match="finite"):
        evaluate_owner_verification(
            [1.0, 0.0], [[1.0, 0.0]], [[0.0, 1.0]], threshold=math.nan
        )


# ---------------------------------------------------------------------------
# compute_centroid
# ---------------------------------------------------------------------------
def test_compute_centroid_returns_unit_norm_float32():
    embeddings = np.array([[3.0, 0.0], [1.0, 0.0], [2.0, 0.0]])
    centroid = compute_centroid(embeddings)

    assert centroid.dtype == np.float32
    assert centroid.shape == (2,)
    assert np.linalg.norm(centroid) == pytest.approx(1.0)
    np.testing.assert_allclose(centroid, [1.0, 0.0], atol=1e-7)


def test_compute_centroid_is_scale_invariant():
    rng = np.random.default_rng(3)
    embeddings = rng.normal(size=(5, 8))
    baseline = compute_centroid(embeddings)
    scaled = compute_centroid(embeddings * 1000.0)
    np.testing.assert_allclose(baseline, scaled, atol=1e-6)


def test_compute_centroid_accepts_a_single_embedding():
    centroid = compute_centroid([3.0, 4.0])
    assert centroid.dtype == np.float32
    np.testing.assert_allclose(centroid, [0.6, 0.8], atol=1e-7)


def test_compute_centroid_does_not_modify_input():
    embeddings = np.array([[3.0, 0.0], [1.0, 0.0]])
    copy = embeddings.copy()
    compute_centroid(embeddings)
    np.testing.assert_array_equal(embeddings, copy)


def test_compute_centroid_rejects_empty_input():
    with pytest.raises(ValueError, match="must not be empty"):
        compute_centroid(np.empty((0, 4)))


def test_compute_centroid_rejects_zero_mean():
    with pytest.raises(ValueError, match="zero vector"):
        compute_centroid([[1.0, 0.0], [-1.0, 0.0]])


def test_compute_centroid_rejects_non_finite_input():
    with pytest.raises(ValueError, match="non-finite"):
        compute_centroid([[1.0, math.nan]])


def test_compute_centroid_rejects_non_matrix_input():
    with pytest.raises(ValueError, match="two-dimensional"):
        compute_centroid(np.zeros((2, 2, 2)))


# ---------------------------------------------------------------------------
# Voiceprint writers
# ---------------------------------------------------------------------------
def test_save_voiceprint_json_round_trip(tmp_path):
    centroid = np.array([0.6, 0.8], dtype=np.float32)
    target = tmp_path / "nested" / "voiceprint.json"
    path = save_voiceprint_json(
        target,
        "owner",
        centroid,
        0.65,
        {"num_clips": 5, "model": "runs/emb01/best_embedder.pt"},
    )
    assert path == str(target)
    assert target.is_file()

    payload = json.loads(target.read_text(encoding="utf-8"))
    assert payload["schema_version"] == 1
    assert payload["kind"] == "speaker_voiceprint"
    assert payload["speaker_id"] == "owner"
    assert payload["embedding_dim"] == 2
    assert payload["metric"] == "cosine"
    assert payload["threshold"] == pytest.approx(0.65)
    assert payload["centroid"] == pytest.approx([0.6, 0.8])
    assert payload["meta"] == {
        "num_clips": 5,
        "model": "runs/emb01/best_embedder.pt",
    }
    assert "created_utc" in payload


def test_save_voiceprint_json_handles_numpy_metadata(tmp_path):
    target = tmp_path / "voiceprint.json"
    save_voiceprint_json(
        target,
        "owner",
        [1.0, 0.0],
        0.5,
        {
            "num_clips": np.int64(3),
            "cosines": np.array([0.9, 0.8]),
        },
    )
    payload = json.loads(target.read_text(encoding="utf-8"))
    assert payload["meta"]["num_clips"] == 3
    assert payload["meta"]["cosines"] == pytest.approx([0.9, 0.8])


def test_save_voiceprint_json_rejects_bad_inputs(tmp_path):
    target = tmp_path / "voiceprint.json"
    with pytest.raises(ValueError, match="centroid must not be empty"):
        save_voiceprint_json(target, "owner", [], 0.5)
    with pytest.raises(ValueError, match="finite"):
        save_voiceprint_json(target, "owner", [1.0, 0.0], math.inf)
    with pytest.raises(ValueError, match="speaker_id"):
        save_voiceprint_json(target, "", [1.0, 0.0], 0.5)
    with pytest.raises(TypeError, match="meta must be a dict"):
        save_voiceprint_json(target, "owner", [1.0, 0.0], 0.5, meta=[])


def test_save_voiceprint_header_contents(tmp_path):
    centroid = np.array([1.0, -0.5, 0.25])
    target = tmp_path / "nested" / "owner_voiceprint.h"
    path = save_voiceprint_header(target, centroid, 0.65)

    assert path == str(target)
    text = target.read_text(encoding="utf-8")
    assert "#pragma once" in text
    assert "#ifndef OWNER_VOICEPRINT_H" in text
    assert "#define OWNER_VOICEPRINT_H" in text
    assert "#define OWNER_VOICEPRINT_DIM 3" in text
    assert "#define OWNER_VOICEPRINT_THRESHOLD 0.65f" in text
    assert "static const float OWNER_VOICEPRINT[OWNER_VOICEPRINT_DIM]" in text
    assert '"C"' in text
    assert "1.0f" in text
    assert "-0.5f" in text
    assert "0.25f" in text
    assert text.rstrip().endswith("#endif /* OWNER_VOICEPRINT_H */")
    assert text.endswith("\n")


def test_save_voiceprint_header_custom_symbol(tmp_path):
    target = tmp_path / "custom.h"
    save_voiceprint_header(target, [1.0, 0.0], 0.7, symbol="GUEST_VOICEPRINT")
    text = target.read_text(encoding="utf-8")
    assert "#ifndef GUEST_VOICEPRINT_H" in text
    assert "static const float GUEST_VOICEPRINT[GUEST_VOICEPRINT_DIM]" in text
    assert "GUEST_VOICEPRINT_THRESHOLD 0.7f" in text
    assert "OWNER_VOICEPRINT" not in text


def test_save_voiceprint_header_rejects_bad_symbols(tmp_path):
    target = tmp_path / "voiceprint.h"
    with pytest.raises(ValueError, match="valid C identifier"):
        save_voiceprint_header(target, [1.0], 0.5, symbol="1BAD")
    with pytest.raises(ValueError, match="valid C identifier"):
        save_voiceprint_header(target, [1.0], 0.5, symbol="BAD-SYMBOL")


def test_save_voiceprint_header_rejects_bad_values(tmp_path):
    target = tmp_path / "voiceprint.h"
    with pytest.raises(ValueError, match="must not be empty"):
        save_voiceprint_header(target, [], 0.5)
    with pytest.raises(ValueError, match="finite"):
        save_voiceprint_header(target, [1.0, 0.0], math.nan)
    with pytest.raises(ValueError, match="non-finite"):
        save_voiceprint_header(target, [1.0, math.nan], 0.5)


def test_header_and_json_use_the_same_centroid(tmp_path):
    centroid = compute_centroid([[3.0, 4.0], [3.0, 4.0]])
    json_path = tmp_path / "voiceprint.json"
    header_path = tmp_path / "voiceprint.h"
    save_voiceprint_json(json_path, "owner", centroid, 0.65)
    save_voiceprint_header(header_path, centroid, 0.65)

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    header = header_path.read_text(encoding="utf-8")
    expected = [f"{float(value):.9g}" for value in centroid]
    for literal in expected:
        assert literal in header
    assert payload["centroid"] == pytest.approx(centroid.tolist())

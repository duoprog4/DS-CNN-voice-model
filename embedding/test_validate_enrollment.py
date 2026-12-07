"""Tests for embedding/validate_enrollment.py (pure NumPy, no torch)."""

from __future__ import annotations

import struct

import numpy as np
import pytest

from embedding.validate_enrollment import (
    Voiceprint,
    VOICEPRINT_MAGIC,
    VOICEPRINT_HEADER_FMT,
    evaluate_cross_session_enrollment,
    evaluate_open_set_speakers,
    tar_at_far,
)

EMB_DIM = 64
_HEADER_SIZE = struct.calcsize(VOICEPRINT_HEADER_FMT)  # 12
_CRC_SIZE = 4


def _make_unit_vectors(n: int, dim: int = EMB_DIM, seed: int = 0) -> np.ndarray:
    """Deterministic L2-normalised random unit vectors."""
    rng = np.random.default_rng(seed)
    raw = rng.standard_normal((n, dim))
    norms = np.linalg.norm(raw, axis=1, keepdims=True)
    return (raw / norms).astype(np.float32)


def _make_cluster(center: np.ndarray, n: int, dim: int = EMB_DIM, spread: float = 0.05, seed: int = 1) -> np.ndarray:
    """n vectors clustered near a unit center."""
    rng = np.random.default_rng(seed)
    raw = center.astype(np.float64) + rng.standard_normal((n, dim)) * spread
    norms = np.linalg.norm(raw, axis=1, keepdims=True)
    return (raw / norms).astype(np.float32)


# ---------------------------------------------------------------------------
# Voiceprint binary roundtrip
# ---------------------------------------------------------------------------
def test_voiceprint_binary_roundtrip_and_crc():
    centroid = _make_unit_vectors(1, seed=42)[0]
    vp = Voiceprint(
        speaker_id="owner",
        centroid=centroid,
        threshold=0.65,
        num_clips=3,
    )
    blob = vp.to_bytes()
    assert len(blob) == _HEADER_SIZE + 4 * EMB_DIM + _CRC_SIZE == 272

    restored = Voiceprint.from_bytes(blob, speaker_id="owner")
    assert restored.speaker_id == "owner"
    assert np.allclose(restored.centroid, centroid, atol=1e-6)
    assert restored.threshold == pytest.approx(0.65)
    assert restored.num_clips == 3

    # Corrupted payload byte -> CRC mismatch -> ValueError.
    corrupted = bytearray(blob)
    corrupted[_HEADER_SIZE + 5] ^= 0xFF
    with pytest.raises(ValueError, match="CRC"):
        Voiceprint.from_bytes(bytes(corrupted))

    # Bad magic -> ValueError.
    bad_magic = bytearray(blob)
    struct.pack_into("<I", bad_magic, 0, 0xDEADBEEF)
    with pytest.raises(ValueError, match="magic"):
        Voiceprint.from_bytes(bytes(bad_magic))

    # Truncated buffer -> ValueError.
    with pytest.raises(ValueError, match="too short"):
        Voiceprint.from_bytes(blob[:10])


# ---------------------------------------------------------------------------
# tar_at_far
# ---------------------------------------------------------------------------
def test_tar_at_far_perfect_and_overlapping():
    # Perfect separation: all genuine > all impostor -> TAR=1.0 at FAR<=0.01.
    genuine = np.array([0.9, 0.85, 0.8, 0.75, 0.7], dtype=np.float64)
    impostor = np.array([0.3, 0.25, 0.2, 0.15, 0.1], dtype=np.float64)
    scores = np.concatenate((genuine, impostor))
    labels = np.concatenate((np.ones(5), np.zeros(5)))
    result = tar_at_far(scores, labels, max_far=0.01)
    assert result["tar"] == pytest.approx(1.0)
    assert result["far"] <= 0.01

    # Overlapping: some genuine below some impostor -> FAR exactly <= max_far.
    rng = np.random.default_rng(7)
    g = rng.uniform(0.5, 0.9, 100)
    i = rng.uniform(0.3, 0.7, 100)
    scores2 = np.concatenate((g, i))
    labels2 = np.concatenate((np.ones(100), np.zeros(100)))
    result2 = tar_at_far(scores2, labels2, max_far=0.01)
    assert result2["far"] <= 0.01
    assert 0.0 < result2["tar"] < 1.0


# ---------------------------------------------------------------------------
# Cross-session enrollment: well-separated clusters pass
# ---------------------------------------------------------------------------
def test_cross_session_enrollment_passes_on_well_separated_clusters():
    owner_center = _make_unit_vectors(1, seed=10)[0]
    impostor_center = _make_unit_vectors(1, seed=20)[0]
    same_phrase_center = _make_unit_vectors(1, seed=30)[0]

    owner_by_session = {
        "s1": _make_cluster(owner_center, 6, seed=11),
        "s2": _make_cluster(owner_center, 6, seed=12),
        "s3": _make_cluster(owner_center, 6, seed=13),
    }
    general_impostors = _make_cluster(impostor_center, 20, seed=21)
    same_phrase_impostors = _make_cluster(same_phrase_center, 20, seed=31)

    result = evaluate_cross_session_enrollment(
        owner_embeddings_by_session=owner_by_session,
        general_impostor_embeddings=general_impostors,
        same_phrase_impostor_embeddings=same_phrase_impostors,
        enroll_counts=(3, 5),
    )

    # Cross-session isolation: no fold scores the enrollment session as probe.
    for fold in result["folds"]:
        assert fold["n_genuine"] > 0  # genuine probes exist from other sessions

    # Margin > 0 for all folds (genuine min > all impostor max).
    for fold in result["folds"]:
        assert fold["margin"] > 0

    # Gate passes for both k=3 and k=5.
    assert result["gate"]["passed"] is True
    assert result["per_k"][3]["worst_eer"] <= 0.05
    assert result["per_k"][3]["worst_tar_at_1pct_far"] >= 0.95
    assert result["per_k"][5]["worst_eer"] <= 0.05
    assert result["per_k"][5]["worst_tar_at_1pct_far"] >= 0.95


# ---------------------------------------------------------------------------
# Cross-session enrollment: same-phrase impostor collision fails
# ---------------------------------------------------------------------------
def test_cross_session_enrollment_fails_when_same_phrase_impostor_collides():
    owner_center = _make_unit_vectors(1, seed=40)[0]
    impostor_center = _make_unit_vectors(1, seed=50)[0]
    # Same-phrase impostor clustered very close to owner center.
    same_phrase_center = owner_center.astype(np.float64) + 0.02 * _make_unit_vectors(1, seed=51)[0]
    same_phrase_center /= np.linalg.norm(same_phrase_center)

    owner_by_session = {
        "s1": _make_cluster(owner_center, 6, seed=41),
        "s2": _make_cluster(owner_center, 6, seed=42),
        "s3": _make_cluster(owner_center, 6, seed=43),
    }
    general_impostors = _make_cluster(impostor_center, 20, seed=52)
    same_phrase_impostors = _make_cluster(same_phrase_center, 20, spread=0.01, seed=53)

    result = evaluate_cross_session_enrollment(
        owner_embeddings_by_session=owner_by_session,
        general_impostor_embeddings=general_impostors,
        same_phrase_impostor_embeddings=same_phrase_impostors,
        enroll_counts=(3, 5),
    )

    # Gate fails because same-phrase impostors collide with owner.
    assert result["gate"]["passed"] is False
    # same_phrase_impostor_max surfaces the exact failure (high cosine).
    for fold in result["folds"]:
        assert fold["same_phrase_impostor_max"] is not None
        assert fold["same_phrase_impostor_max"] > 0.5


# ---------------------------------------------------------------------------
# Open-set speakers: disjoint enrollment, EER=0
# ---------------------------------------------------------------------------
def test_open_set_speakers_disjoint_enrollment_and_eer():
    # 6 well-separated synthetic speakers, each with 5 clips.
    rng = np.random.default_rng(100)
    centers = rng.standard_normal((6, EMB_DIM))
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    embeddings_by_speaker = {
        f"spk{i}": _make_cluster(centers[i], 5, seed=200 + i) for i in range(6)
    }

    result = evaluate_open_set_speakers(
        embeddings_by_speaker=embeddings_by_speaker,
        enroll_k=3,
    )

    assert result["n_speakers"] == 6
    assert result["eer"] == pytest.approx(0.0, abs=1e-6)
    assert result["passed"] is True
    assert result["n_genuine_trials"] == 6 * 2  # 2 held-out per speaker
    assert result["n_impostor_trials"] == 6 * 5 * 5  # each speaker scored against 5 others * 5 clips
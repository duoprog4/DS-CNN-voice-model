"""Open-set enrollment validation harness (pure NumPy + stdlib).

Reuses :func:`embedding.evaluate.compute_eer` and :func:`embedding.enroll.compute_centroid`.
No PyTorch or TensorFlow at import time.
"""

from __future__ import annotations

import struct
import zlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from embedding.enroll import compute_centroid
from embedding.evaluate import compute_eer

__all__ = [
    "Voiceprint",
    "VOICEPRINT_MAGIC",
    "VOICEPRINT_HEADER_FMT",
    "tar_at_far",
    "evaluate_cross_session_enrollment",
    "evaluate_open_set_speakers",
]

# ---------------------------------------------------------------------------
# Voiceprint binary record
# ---------------------------------------------------------------------------
VOICEPRINT_MAGIC = 0x56505431  # "VPT1"
VOICEPRINT_HEADER_FMT = "<IHHf"  # magic, emb_dim, num_clips, threshold
_HEADER_SIZE = struct.calcsize(VOICEPRINT_HEADER_FMT)  # 12 bytes
_CRC_SIZE = 4  # trailing CRC32


@dataclass(frozen=True)
class Voiceprint:
    """L2-normalised centroid with a frozen cosine acceptance threshold."""

    speaker_id: str
    centroid: np.ndarray  # 1-D float32, unit norm
    threshold: float
    num_clips: int

    def to_bytes(self) -> bytes:
        """Pack header + centroid + CRC32 into a flash-ready blob."""
        centroid = np.asarray(self.centroid, dtype=np.float32)
        header = struct.pack(
            VOICEPRINT_HEADER_FMT,
            VOICEPRINT_MAGIC,
            int(centroid.size),
            int(self.num_clips),
            float(self.threshold),
        )
        body = centroid.tobytes()
        crc = zlib.crc32(header + body) & 0xFFFFFFFF
        return header + body + struct.pack("<I", crc)

    @classmethod
    def from_bytes(cls, blob: bytes, speaker_id: str = "owner") -> Voiceprint:
        """Unpack and validate a blob; raise ValueError on any corruption."""
        if len(blob) < _HEADER_SIZE + _CRC_SIZE:
            raise ValueError(
                f"voiceprint blob too short: {len(blob)} bytes "
                f"(need >= {_HEADER_SIZE + _CRC_SIZE})"
            )
        magic, emb_dim, num_clips, threshold = struct.unpack(
            VOICEPRINT_HEADER_FMT, blob[:_HEADER_SIZE]
        )
        if magic != VOICEPRINT_MAGIC:
            raise ValueError(
                f"bad voiceprint magic: 0x{magic:08X} (expected 0x{VOICEPRINT_MAGIC:08X})"
            )
        expected_len = _HEADER_SIZE + 4 * emb_dim + _CRC_SIZE
        if len(blob) != expected_len:
            raise ValueError(
                f"voiceprint blob length mismatch: got {len(blob)}, expected {expected_len}"
            )
        body = blob[_HEADER_SIZE : _HEADER_SIZE + 4 * emb_dim]
        stored_crc = struct.unpack("<I", blob[_HEADER_SIZE + 4 * emb_dim :])[0]
        computed_crc = zlib.crc32(blob[: _HEADER_SIZE + 4 * emb_dim]) & 0xFFFFFFFF
        if stored_crc != computed_crc:
            raise ValueError(
                f"voiceprint CRC mismatch: stored 0x{stored_crc:08X}, computed 0x{computed_crc:08X}"
            )
        centroid = np.frombuffer(body, dtype="<f4").copy()
        if not np.all(np.isfinite(centroid)):
            raise ValueError("voiceprint centroid contains non-finite values")
        norm = float(np.linalg.norm(centroid))
        if not np.isfinite(norm) or norm <= 0:
            raise ValueError("voiceprint centroid has zero or non-finite norm")
        centroid = (centroid / norm).astype(np.float32)
        if not np.isfinite(threshold):
            raise ValueError("voiceprint threshold is non-finite")
        return cls(
            speaker_id=speaker_id,
            centroid=centroid,
            threshold=float(threshold),
            num_clips=int(num_clips),
        )


# ---------------------------------------------------------------------------
# TAR at FAR
# ---------------------------------------------------------------------------
def tar_at_far(
    scores: np.ndarray,
    labels: np.ndarray,
    max_far: float = 0.01,
) -> dict[str, float]:
    """Lowest threshold where FAR <= max_far (score >= threshold).

    Candidates are every distinct score plus ``np.nextafter(score, np.inf)``
    so that every operating step on the ROC curve is evaluated.
    """
    score_arr = np.asarray(scores, dtype=np.float64)
    label_arr = np.asarray(labels, dtype=np.float64)
    is_target = label_arr == 1.0
    n_target = int(np.count_nonzero(is_target))
    n_impostor = int(score_arr.size - n_target)
    if n_target == 0 or n_impostor == 0:
        raise ValueError(
            f"tar_at_far needs both target and impostor trials, got {n_target} and {n_impostor}"
        )

    unique = np.unique(score_arr)
    above = np.nextafter(unique, np.inf)
    candidates = np.unique(np.concatenate((unique, above)))
    candidates = candidates[np.isfinite(candidates)]

    impostor_sorted = np.sort(score_arr[~is_target])
    target_sorted = np.sort(score_arr[is_target])

    best: dict[str, float] | None = None
    for t in candidates:
        far = (n_impostor - np.searchsorted(impostor_sorted, t, side="left")) / n_impostor
        if far <= max_far:
            frr = np.searchsorted(target_sorted, t, side="left") / n_target
            tar = 1.0 - frr
            if best is None or tar > best["tar"]:
                best = {
                    "threshold": float(t),
                    "tar": float(tar),
                    "frr": float(frr),
                    "far": float(far),
                    "max_far": float(max_far),
                }
    if best is None:
        # No threshold achieves FAR <= max_far; return the lowest-FAR point.
        best = {
            "threshold": float(candidates[-1]),
            "tar": 0.0,
            "frr": 1.0,
            "far": float(
                (n_impostor - np.searchsorted(impostor_sorted, candidates[-1], side="left"))
                / n_impostor
            ),
            "max_far": float(max_far),
        }
    return best


# ---------------------------------------------------------------------------
# Cross-session enrollment evaluation
# ---------------------------------------------------------------------------
def _score_probes(probes: np.ndarray, centroid: np.ndarray) -> np.ndarray:
    """Cosine similarity of probes to a unit centroid (float64)."""
    return np.asarray(probes, dtype=np.float64) @ centroid.astype(np.float64)


def evaluate_cross_session_enrollment(
    owner_embeddings_by_session: Mapping[str, np.ndarray],
    general_impostor_embeddings: np.ndarray,
    same_phrase_impostor_embeddings: np.ndarray | None = None,
    enroll_counts: Sequence[int] = (3, 5),
    threshold: float | None = None,
    max_eer: float = 0.05,
    min_tar_at_1pct_far: float = 0.95,
) -> dict[str, Any]:
    """Strictly cross-session enrollment: never score the enrollment session as probe.

    For each k and each enrollment session with >= k clips, build the centroid
    from that session's first k clips, score genuine probes from ALL other
    sessions, and score all impostors.  Aggregates worst-case and mean across
    sessions and computes a pass/fail gate.
    """
    sessions = list(owner_embeddings_by_session.keys())
    general = np.asarray(general_impostor_embeddings, dtype=np.float64)
    same_phrase = (
        np.asarray(same_phrase_impostor_embeddings, dtype=np.float64)
        if same_phrase_impostor_embeddings is not None
        else None
    )

    per_k: dict[int, dict[str, Any]] = {}
    all_folds: list[dict[str, Any]] = []

    for k in enroll_counts:
        fold_results: list[dict[str, Any]] = []
        for sess in sessions:
            owner_embs = np.asarray(owner_embeddings_by_session[sess], dtype=np.float64)
            if owner_embs.shape[0] < k:
                continue
            centroid = compute_centroid(owner_embs[:k])

            # Genuine probes from ALL other sessions (strictly cross-session).
            probe_parts: list[np.ndarray] = []
            for other_sess in sessions:
                if other_sess == sess:
                    continue
                probe_parts.append(np.asarray(owner_embeddings_by_session[other_sess], dtype=np.float64))
            if not probe_parts:
                continue  # only one session -> no cross-session probes
            genuine_probes = np.concatenate(probe_parts, axis=0)

            genuine_scores = _score_probes(genuine_probes, centroid)
            general_scores = _score_probes(general, centroid)
            same_phrase_scores = (
                _score_probes(same_phrase, centroid) if same_phrase is not None else None
            )

            # EER on combined genuine + general impostors.
            combined_scores = np.concatenate((genuine_scores, general_scores))
            combined_labels = np.concatenate(
                (np.ones(genuine_scores.size), np.zeros(general_scores.size))
            )
            eer_result = compute_eer(combined_scores, combined_labels)

            # TAR at 1% FAR on combined impostors (general + same_phrase).
            if same_phrase_scores is not None:
                all_impostor_scores = np.concatenate((general_scores, same_phrase_scores))
            else:
                all_impostor_scores = general_scores
            tar_result = tar_at_far(
                np.concatenate((genuine_scores, all_impostor_scores)),
                np.concatenate(
                    (np.ones(genuine_scores.size), np.zeros(all_impostor_scores.size))
                ),
                max_far=0.01,
            )

            fold: dict[str, Any] = {
                "session": sess,
                "k": k,
                "eer": float(eer_result["eer"]),
                "roc_auc": float(eer_result["roc_auc"]),
                "tar_at_1pct_far": float(tar_result["tar"]),
                "same_phrase_impostor_max": (
                    float(np.max(same_phrase_scores)) if same_phrase_scores is not None else None
                ),
                "general_impostor_max": float(np.max(general_scores)),
                "genuine_min": float(np.min(genuine_scores)),
                "genuine_median": float(np.median(genuine_scores)),
                "margin": float(np.min(genuine_scores) - np.max(all_impostor_scores)),
                "n_genuine": int(genuine_scores.size),
                "n_impostor": int(all_impostor_scores.size),
            }

            if threshold is not None:
                fold["frozen_tar"] = float(np.mean(genuine_scores >= threshold))
                fold["frozen_far"] = float(np.mean(all_impostor_scores >= threshold))
                if same_phrase_scores is not None:
                    fold["frozen_same_phrase_far"] = float(
                        np.mean(same_phrase_scores >= threshold)
                    )

            fold_results.append(fold)
            all_folds.append(fold)

        if fold_results:
            per_k[k] = {
                "worst_eer": max(f["eer"] for f in fold_results),
                "mean_eer": float(np.mean([f["eer"] for f in fold_results])),
                "worst_tar_at_1pct_far": min(f["tar_at_1pct_far"] for f in fold_results),
                "mean_tar_at_1pct_far": float(np.mean([f["tar_at_1pct_far"] for f in fold_results])),
                "worst_margin": min(f["margin"] for f in fold_results),
                "mean_margin": float(np.mean([f["margin"] for f in fold_results])),
                "worst_same_phrase_impostor_max": (
                    max(f["same_phrase_impostor_max"] for f in fold_results)
                    if any(f["same_phrase_impostor_max"] is not None for f in fold_results)
                    else None
                ),
                "folds": fold_results,
            }

    gate_passed = bool(
        all_folds
        and all(f["eer"] <= max_eer and f["tar_at_1pct_far"] >= min_tar_at_1pct_far for f in all_folds)
    )

    return {
        "per_k": per_k,
        "gate": {
            "passed": gate_passed,
            "max_eer": float(max_eer),
            "min_tar_at_1pct_far": float(min_tar_at_1pct_far),
            "n_folds": len(all_folds),
        },
        "folds": all_folds,
    }


# ---------------------------------------------------------------------------
# Open-set speaker evaluation
# ---------------------------------------------------------------------------
def evaluate_open_set_speakers(
    embeddings_by_speaker: Mapping[str, np.ndarray],
    enroll_k: int = 3,
    max_eer: float = 0.05,
    min_tar_at_1pct_far: float = 0.95,
) -> dict[str, Any]:
    """Disjoint enrollment: enroll [:k], score [k:] as genuine, all others as impostors."""
    speakers = list(embeddings_by_speaker.keys())
    genuine_scores: list[np.ndarray] = []
    impostor_scores: list[np.ndarray] = []

    for speaker in speakers:
        embs = np.asarray(embeddings_by_speaker[speaker], dtype=np.float64)
        if embs.shape[0] <= enroll_k:
            continue  # need > enroll_k clips to have held-out genuine probes
        centroid = compute_centroid(embs[:enroll_k])
        genuine_scores.append(_score_probes(embs[enroll_k:], centroid))
        for other in speakers:
            if other == speaker:
                continue
            impostor_scores.append(_score_probes(np.asarray(embeddings_by_speaker[other], dtype=np.float64), centroid))

    if not genuine_scores or not impostor_scores:
        raise ValueError(
            f"open-set evaluation needs speakers with > enroll_k clips and at least 2 speakers"
        )

    all_genuine = np.concatenate(genuine_scores)
    all_impostor = np.concatenate(impostor_scores)
    combined = np.concatenate((all_genuine, all_impostor))
    labels = np.concatenate(
        (np.ones(all_genuine.size), np.zeros(all_impostor.size))
    )
    eer_result = compute_eer(combined, labels)
    tar_result = tar_at_far(combined, labels, max_far=0.01)

    passed = bool(
        eer_result["eer"] <= max_eer and tar_result["tar"] >= min_tar_at_1pct_far
    )

    return {
        "eer": float(eer_result["eer"]),
        "eer_threshold": float(eer_result["threshold"]),
        "roc_auc": float(eer_result["roc_auc"]),
        "tar_at_1pct_far": float(tar_result["tar"]),
        "n_speakers": len(speakers),
        "n_genuine_trials": int(all_genuine.size),
        "n_impostor_trials": int(all_impostor.size),
        "passed": passed,
    }
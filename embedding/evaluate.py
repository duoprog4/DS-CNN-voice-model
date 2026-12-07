"""Speaker-verification metrics (pure NumPy).

Two metrics are implemented:

* :func:`compute_eer` -- equal error rate, ROC AUC and the EER threshold from
  labelled trial scores.
* :func:`evaluate_owner_verification` -- an enrolment check: owner embeddings
  against an owner centroid versus impostor embeddings against the same
  centroid, with cosine similarity as the score.

Conventions
-----------
* A score is a *similarity*: larger means "more likely the same speaker".
* A trial is *accepted* when ``score >= threshold``.
* ``labels`` are ``1`` for target (same-speaker) trials and ``0`` for
  impostor (different-speaker) trials.
* FAR (false-accept rate) is the fraction of impostor trials at or above the
  threshold; FRR (false-reject rate) is the fraction of target trials below it.
* ROC AUC is tie-aware: it is the probability that a randomly drawn target
  trial scores higher than a randomly drawn impostor trial, with ties counting
  as half.

EER is the operating point where FAR equals FRR.  The score distributions are
discrete, so the crossing is found on the exact ROC step curve (every score and
the point just above it are evaluated) and linearly interpolated when no
operating point hits equality exactly.  ``far_at_eer`` and ``frr_at_eer`` are
therefore both equal to ``eer``.

Everything here depends only on NumPy, so it can be imported in a bare metric
environment and reused by the training script, the enrolment CLI and tests.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

__all__ = [
    "compute_eer",
    "evaluate_owner_verification",
]

#: Norms at or below this are treated as zero vectors (cosine undefined).
_MIN_NORM = 1e-12


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------
def _as_1d_float(values: object, name: str) -> np.ndarray:
    """Return a finite 1-D float64 copy of *values*."""
    try:
        arr = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be numeric") from exc
    if arr.ndim == 0:
        arr = arr.reshape(1)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional, got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError(f"{name} must not be empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values")
    return arr


def _as_labels(labels: object) -> np.ndarray:
    """Validate binary trial labels and return them as a float64 0/1 array."""
    try:
        arr = np.asarray(labels)
    except (TypeError, ValueError) as exc:
        raise ValueError("labels must be a sequence of 0/1 values") from exc
    if arr.ndim == 0:
        arr = arr.reshape(1)
    if arr.ndim != 1:
        raise ValueError(f"labels must be one-dimensional, got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError("labels must not be empty")
    if arr.dtype == np.bool_:
        return arr.astype(np.float64)
    try:
        numeric = arr.astype(np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("labels must contain only 0 and 1") from exc
    if not np.all(np.isfinite(numeric)):
        raise ValueError("labels contain non-finite values")
    if not np.all((numeric == 0.0) | (numeric == 1.0)):
        raise ValueError("labels must contain only 0 and 1")
    return numeric


def _as_embedding_matrix(values: object, name: str, dim: int) -> np.ndarray:
    """Return *values* as a finite ``(n, dim)`` float64 matrix."""
    try:
        arr = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be numeric") from exc
    if arr.ndim == 1:
        # A single embedding is a convenient special case.
        arr = arr.reshape(1, -1)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be two-dimensional, got shape {arr.shape}")
    if arr.shape[0] == 0:
        raise ValueError(f"{name} must not be empty")
    if arr.shape[1] != dim:
        raise ValueError(
            f"{name} has embedding dimension {arr.shape[1]}, expected {dim}"
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values")
    return arr


def _normalise_rows(matrix: np.ndarray, name: str) -> np.ndarray:
    """L2-normalise every row, rejecting zero vectors."""
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if np.any(norms <= _MIN_NORM):
        raise ValueError(f"{name} contains a zero-norm embedding")
    return matrix / norms


def _normalise_vector(vector: np.ndarray, name: str) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if norm <= _MIN_NORM:
        raise ValueError(f"{name} has zero norm")
    return vector / norm


# ---------------------------------------------------------------------------
# EER / ROC AUC
# ---------------------------------------------------------------------------
def _roc_auc(scores: np.ndarray, is_target: np.ndarray) -> float:
    """Tie-aware ROC AUC (Mann-Whitney U statistic)."""
    unique, inverse = np.unique(scores, return_inverse=True)
    counts = np.bincount(inverse, minlength=unique.size).astype(np.float64)
    cumulative = np.cumsum(counts)
    average_rank = cumulative - (counts - 1.0) / 2.0
    ranks = average_rank[inverse]

    n_pos = float(np.count_nonzero(is_target))
    n_neg = float(is_target.size - n_pos)
    rank_sum = float(ranks[is_target].sum())
    auc = (rank_sum - n_pos * (n_pos + 1.0) / 2.0) / (n_pos * n_neg)
    # Guard against round-off at the extremes.
    return float(np.clip(auc, 0.0, 1.0))


def _operating_thresholds(scores: np.ndarray) -> np.ndarray:
    """Every distinct acceptance threshold worth evaluating.

    For an acceptance rule ``score >= t`` the rates only change when ``t``
    crosses a score, either exactly on it or immediately above it.  Both sides
    of every score are therefore candidate thresholds.
    """
    unique = np.unique(scores)
    above = np.nextafter(unique, np.inf)
    candidates = np.unique(np.concatenate((unique, above)))
    candidates = candidates[np.isfinite(candidates)]
    if candidates.size == 0:  # pragma: no cover - scores are validated finite
        raise ValueError("scores contain no usable thresholds")
    return candidates


def compute_eer(
    scores: Sequence[float] | np.ndarray,
    labels: Sequence[float] | np.ndarray,
) -> dict[str, float]:
    """Compute the equal error rate and related verification statistics.

    Args:
        scores: One similarity score per trial (higher = same speaker).
        labels: ``1`` for target trials, ``0`` for impostor trials.  Booleans
            are accepted.

    Returns:
        ``{"eer", "threshold", "roc_auc", "far_at_eer", "frr_at_eer"}``.  All
        values are native floats.  ``far_at_eer`` and ``frr_at_eer`` both equal
        ``eer`` (the definition of the equal-error point); ``threshold`` is the
        interpolated acceptance threshold at that point.

    Raises:
        ValueError: If the inputs are empty, mismatched in length, not finite,
            not one-dimensional, contain labels other than 0/1, or contain only
            one class (EER is undefined without both targets and impostors).
    """
    score_arr = _as_1d_float(scores, "scores")
    label_arr = _as_labels(labels)
    if score_arr.size != label_arr.size:
        raise ValueError(
            "scores and labels must have the same length, "
            f"got {score_arr.size} and {label_arr.size}"
        )

    is_target = label_arr == 1.0
    n_target = int(np.count_nonzero(is_target))
    n_impostor = int(score_arr.size - n_target)
    if n_target == 0 or n_impostor == 0:
        raise ValueError(
            "EER requires at least one target (label 1) and one impostor "
            f"(label 0) trial, got {n_target} and {n_impostor}"
        )

    target_sorted = np.sort(score_arr[is_target])
    impostor_sorted = np.sort(score_arr[~is_target])
    thresholds = _operating_thresholds(score_arr)

    # FAR: impostor trials accepted (score >= t) / n_impostor.
    # FRR: target trials rejected (score < t) / n_target.
    far = (
        n_impostor - np.searchsorted(impostor_sorted, thresholds, side="left")
    ) / n_impostor
    frr = np.searchsorted(target_sorted, thresholds, side="left") / n_target

    # diff starts positive (FAR > FRR) and ends negative (FAR < FRR).
    diff = far - frr
    crossing = np.flatnonzero(diff <= 0.0)
    index = int(crossing[0]) if crossing.size else int(thresholds.size - 1)

    if index == 0:
        # Defensive: only reachable if a threshold accepts nothing while
        # rejecting targets, i.e. the minimum score differs between classes.
        eer = float((far[0] + frr[0]) / 2.0)
        threshold = float(thresholds[0])
    else:
        previous = index - 1
        before = float(diff[previous])
        after = float(diff[index])
        if after == 0.0:
            alpha = 1.0
        else:
            # before > 0 and after < 0 on a proper crossing.
            alpha = before / (before - after)
        alpha = float(np.clip(alpha, 0.0, 1.0))
        eer = float(far[previous] + alpha * (far[index] - far[previous]))
        low = float(thresholds[previous])
        high = float(thresholds[index])
        threshold = low + alpha * (high - low)

    eer = float(np.clip(eer, 0.0, 1.0))
    # Stay inside the observed score range: an interpolated crossing can land
    # on the float just above the maximum score when every trial ties.
    threshold = float(
        np.clip(threshold, float(score_arr.min()), float(score_arr.max()))
    )
    return {
        "eer": eer,
        "threshold": threshold,
        "roc_auc": _roc_auc(score_arr, is_target),
        "far_at_eer": eer,
        "frr_at_eer": eer,
    }


# ---------------------------------------------------------------------------
# Owner verification / enrolment check
# ---------------------------------------------------------------------------
def evaluate_owner_verification(
    owner_centroid: Sequence[float] | np.ndarray,
    owner_embs: Sequence[Sequence[float]] | np.ndarray,
    impostor_embs: Sequence[Sequence[float]] | np.ndarray,
    threshold: float | None = None,
) -> dict[str, float]:
    """Score owner clips and impostor clips against a single voiceprint.

    Cosine similarity to the (L2-normalised) owner centroid is the trial score.
    The owner is accepted when ``cosine >= threshold`` and an impostor is
    correctly rejected when ``cosine < threshold``.

    Args:
        owner_centroid: Enrolled centroid, shape ``(dim,)``.  It is normalised
            internally, so an already-normalised vector is unchanged.
        owner_embs: Owner embeddings, shape ``(n, dim)`` (a single
            ``(dim,)`` vector is also accepted).
        impostor_embs: Impostor embeddings, shape ``(m, dim)``.
        threshold: Operating threshold.  When ``None`` the EER threshold from
            these trials is used.

    Returns:
        ``{"threshold", "owner_accept_rate", "impostor_reject_rate",
        "owner_cos_mean", "impostor_cos_mean", "eer"}``.

    Raises:
        ValueError: If embeddings are empty/non-finite, dimensionally
            inconsistent, zero-norm, or the chosen threshold is not finite.
    """
    centroid = _as_1d_float(owner_centroid, "owner_centroid")
    dim = int(centroid.size)
    centroid = _normalise_vector(centroid, "owner_centroid")

    owner = _as_embedding_matrix(owner_embs, "owner_embs", dim)
    impostor = _as_embedding_matrix(impostor_embs, "impostor_embs", dim)
    owner = _normalise_rows(owner, "owner_embs")
    impostor = _normalise_rows(impostor, "impostor_embs")

    owner_scores = owner @ centroid
    impostor_scores = impostor @ centroid

    # EER is independent of any externally chosen threshold.
    combined = np.concatenate((owner_scores, impostor_scores))
    trial_labels = np.concatenate(
        (np.ones(owner_scores.size), np.zeros(impostor_scores.size))
    )
    eer = compute_eer(combined, trial_labels)

    if threshold is None:
        chosen = float(eer["threshold"])
    else:
        chosen = float(threshold)
    if not np.isfinite(chosen):
        raise ValueError(f"threshold must be finite, got {threshold!r}")

    return {
        "threshold": chosen,
        "owner_accept_rate": float(np.mean(owner_scores >= chosen)),
        "impostor_reject_rate": float(np.mean(impostor_scores < chosen)),
        "owner_cos_mean": float(np.mean(owner_scores)),
        "impostor_cos_mean": float(np.mean(impostor_scores)),
        "eer": float(eer["eer"]),
    }

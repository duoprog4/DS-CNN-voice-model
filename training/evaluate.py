"""Evaluation metrics for the "banana bread" key-phrase detector.

This module is deliberately dependency-light: everything here is pure NumPy so
the same metric code can run on the training host, in CI, or inside a small
post-processing script without importing PyTorch.

Conventions
-----------
* A window is *accepted* when ``score >= threshold``.
* ``score`` is a probability in ``[0, 1]`` (calibration is not required; the
  ordering is what matters).
* False accepts are counted per negative window and per negative *event* for
  the streaming simulation.
* Time is measured as the number of evaluation windows times the hop between
  them.  For the fixed 100 ms test grid, ``n_windows * 0.1 / 3600`` hours is
  the amount of audio represented.  Windows overlap but the hop, not the
  window length, is the correct unit for an event rate.

Typical use::

    window = compute_window_metrics(pos_scores, neg_by_bucket, neg_hours)
    probs = model(batch)                      # one probability per window
    triggers = simulate_stream_triggers(probs, window["threshold"])
    stream = evaluate_stream(pos_clip_probs, neg_clip_probs, window["threshold"])

See ``training-spec.md`` sections 4 and 4.1.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

__all__ = [
    "compute_window_metrics",
    "evaluate_stream",
    "simulate_stream_triggers",
]

#: Fixed evaluation hop used by the test grid (100 ms).
DEFAULT_HOP_S = 0.1


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------
def _as_score_array(scores: Any, name: str, *, allow_empty: bool = False) -> np.ndarray:
    """Return a finite, 1-D float64 array of scores."""
    arr = np.asarray(scores, dtype=np.float64)
    if arr.ndim == 0:
        arr = arr.reshape(1)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional, got shape {arr.shape}")
    if arr.size == 0 and not allow_empty:
        raise ValueError(f"{name} must contain at least one score")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values")
    return arr


def _normalise_hours(
    neg_hours: Mapping[str, float] | float,
    neg_counts: Mapping[str, int],
) -> tuple[dict[str, float], float]:
    """Normalise ``neg_hours`` to a per-bucket mapping plus the total.

    A mapping gives exact per-bucket durations.  A plain number is interpreted
    as the total negative-audio duration and is spread across buckets in
    proportion to their window counts (a reasonable default for fixed-duration
    evaluation windows).  Pass a mapping when buckets have different clip
    lengths.
    """
    buckets = list(neg_counts)
    counts = np.asarray([neg_counts[b] for b in buckets], dtype=np.float64)
    total_count = float(counts.sum())

    if isinstance(neg_hours, Mapping):
        hours: dict[str, float] = {}
        for bucket in buckets:
            if bucket not in neg_hours:
                raise ValueError(f"neg_hours is missing bucket {bucket!r}")
            value = float(neg_hours[bucket])
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(
                    f"neg_hours[{bucket!r}] must be finite and >= 0, got {value!r}"
                )
            hours[bucket] = value
        return hours, float(sum(hours.values()))

    if isinstance(neg_hours, bool) or not isinstance(neg_hours, (int, float, np.number)):
        raise TypeError("neg_hours must be a mapping or a number")
    total = float(neg_hours)
    if not math.isfinite(total) or total < 0.0:
        raise ValueError(f"neg_hours must be finite and >= 0, got {total!r}")

    if total_count == 0:
        return {b: 0.0 for b in buckets}, total
    # Allocate the total duration proportionally to the number of windows.
    return {b: total * (neg_counts[b] / total_count) for b in buckets}, total


def _rate(count: int, hours: float) -> float:
    """Events per hour, with sane behaviour for zero-length negatives."""
    if hours > 0.0:
        return float(count) / hours
    return 0.0 if count == 0 else math.inf


def _fa_rates(total_fa: np.ndarray, total_hours: float) -> np.ndarray:
    """Vectorised false-accept rate; ``inf`` when FA occur over zero audio."""
    if total_hours > 0.0:
        return total_fa.astype(np.float64) / total_hours
    return np.where(total_fa > 0, np.inf, 0.0)


def _accepted_counts(sorted_scores: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    """Number of scores accepted (``score >= t``) for every threshold."""
    return sorted_scores.size - np.searchsorted(sorted_scores, thresholds, side="left")


# ---------------------------------------------------------------------------
# Window-level metrics
# ---------------------------------------------------------------------------
def compute_window_metrics(
    pos_scores: Sequence[float] | np.ndarray,
    neg_scores_by_bucket: Mapping[str, Sequence[float] | np.ndarray],
    neg_hours: Mapping[str, float] | float,
    target_fa_per_hour: float = 1.0,
    *,
    threshold: float | None = None,
) -> dict[str, Any]:
    """Pick the best window threshold under a false-accept budget.

    Args:
        pos_scores: Scores for positive windows (owner saying the phrase).
        neg_scores_by_bucket: Scores for negative windows, grouped by bucket
            (``own_neg``, ``other_neg``, ``noise``, ``near_miss``, ...).
        neg_hours: Audio duration represented by each bucket, in hours.  A
            mapping gives exact durations; a single number is the total and is
            split across buckets in proportion to their window counts.
        target_fa_per_hour: Maximum tolerated false accepts per hour of
            negative audio.
        threshold: If given, evaluate at this fixed operating point instead of
            searching.  This is how a validation threshold is frozen for test.

    Returns:
        A dict with ``threshold``, ``recall``, ``fa_per_hour``,
        ``per_bucket_fa_counts`` and ``per_bucket_fa_rates`` (plus diagnostic
        fields such as ``total_fa`` and ``total_hours``).

    Selection rule: among thresholds satisfying the FA budget, maximise recall,
    then minimise false accepts, then prefer the highest threshold (maximum
    margin).  The search visits every score and one point above the maximum
    score, so the returned threshold reproduces the reported metrics exactly.
    """
    target = float(target_fa_per_hour)
    if math.isnan(target) or target < 0.0:
        raise ValueError(
            f"target_fa_per_hour must be >= 0, got {target_fa_per_hour!r}"
        )
    if not isinstance(neg_scores_by_bucket, Mapping):
        raise TypeError("neg_scores_by_bucket must be a mapping of bucket -> scores")

    pos = _as_score_array(pos_scores, "pos_scores")
    neg: dict[str, np.ndarray] = {}
    for bucket, scores in neg_scores_by_bucket.items():
        if not isinstance(bucket, str):
            raise TypeError(f"bucket names must be strings, got {bucket!r}")
        neg[bucket] = _as_score_array(scores, f"neg scores[{bucket!r}]", allow_empty=True)

    neg_counts = {bucket: int(scores.size) for bucket, scores in neg.items()}
    hours_by_bucket, total_hours = _normalise_hours(neg_hours, neg_counts)

    pos_sorted = np.sort(pos)
    neg_sorted = {bucket: np.sort(scores) for bucket, scores in neg.items()}
    buckets = list(neg)

    if threshold is not None:
        chosen = float(threshold)
        if not math.isfinite(chosen):
            raise ValueError(f"threshold must be finite, got {threshold!r}")
    else:
        candidates = [pos_sorted]
        candidates.extend(neg_sorted.values())
        unique = np.unique(np.concatenate(candidates))
        # A point above every score guarantees zero accepts, even for an
        # empty negative set.
        above = np.nextafter(unique[-1], np.inf)
        unique = np.concatenate([unique, [above]])

        pos_accepted = _accepted_counts(pos_sorted, unique)
        recall_grid = pos_accepted / pos_sorted.size
        if buckets:
            fa_grid = np.stack(
                [_accepted_counts(neg_sorted[b], unique) for b in buckets], axis=1
            )
        else:
            fa_grid = np.zeros((unique.size, 0), dtype=np.int64)
        total_fa_grid = fa_grid.sum(axis=1).astype(np.int64)
        fa_grid_rates = _fa_rates(total_fa_grid, total_hours)

        feasible = np.isfinite(fa_grid_rates) & (fa_grid_rates <= target)
        feasible_indices = np.flatnonzero(feasible)
        if feasible_indices.size == 0:  # pragma: no cover - above-max is feasible
            raise RuntimeError("no threshold satisfies the false-accept budget")
        # Primary: recall desc; secondary: FA count asc; tertiary: threshold desc.
        order = np.lexsort(
            (
                -unique[feasible_indices],
                total_fa_grid[feasible_indices],
                -recall_grid[feasible_indices],
            )
        )
        best = int(feasible_indices[order[0]])
        chosen = float(unique[best])

    pos_accepted = int(_accepted_counts(pos_sorted, np.array([chosen]))[0])
    per_bucket_counts: dict[str, int] = {}
    per_bucket_rates: dict[str, float] = {}
    for bucket in buckets:
        count = int(_accepted_counts(neg_sorted[bucket], np.array([chosen]))[0])
        per_bucket_counts[bucket] = count
        per_bucket_rates[bucket] = _rate(count, hours_by_bucket[bucket])

    total_fa = int(sum(per_bucket_counts.values()))
    fa_per_hour = _rate(total_fa, total_hours)
    recall = pos_accepted / pos_sorted.size

    return {
        "threshold": chosen,
        "recall": float(recall),
        "fa_per_hour": float(fa_per_hour),
        "per_bucket_fa_counts": per_bucket_counts,
        "per_bucket_fa_rates": per_bucket_rates,
        "target_fa_per_hour": target,
        "total_fa": total_fa,
        "total_hours": total_hours,
        "n_pos": int(pos_sorted.size),
        "n_neg": int(sum(neg_counts.values())),
        "feasible": bool(fa_per_hour <= target),
    }


# ---------------------------------------------------------------------------
# Streaming simulation
# ---------------------------------------------------------------------------
def simulate_stream_triggers(
    window_probs: Sequence[float] | np.ndarray,
    threshold: float,
    min_hits: int = 2,
    window_size: int = 3,
) -> list[int]:
    """Simulate the device trigger rule over consecutive window probabilities.

    The device requires ``min_hits`` windows above ``threshold`` inside the
    last ``window_size`` windows (2-of-3 by default).  Once that fires, the
    detector latches so a held phrase produces only one event.  It re-arms
    only after a window drops below threshold; the hit history is cleared so a
    stale pre-drop window cannot retrigger it.

    Args:
        window_probs: Probability per inference window, in time order.
        threshold: Acceptance threshold (``p >= threshold`` is a hit).
        min_hits: Hits required inside the window.
        window_size: Number of consecutive windows considered.

    Returns:
        Indices into ``window_probs`` where a trigger fires.
    """
    probs = _as_score_array(window_probs, "window_probs", allow_empty=True)
    chosen = float(threshold)
    if not math.isfinite(chosen):
        raise ValueError(f"threshold must be finite, got {threshold!r}")
    if isinstance(min_hits, bool) or not isinstance(min_hits, (int, np.integer)):
        raise TypeError("min_hits must be an integer")
    if isinstance(window_size, bool) or not isinstance(window_size, (int, np.integer)):
        raise TypeError("window_size must be an integer")
    min_hits = int(min_hits)
    window_size = int(window_size)
    if window_size < 1:
        raise ValueError("window_size must be >= 1")
    if not 1 <= min_hits <= window_size:
        raise ValueError("min_hits must satisfy 1 <= min_hits <= window_size")

    triggers: list[int] = []
    hits: list[bool] = []
    latched = False

    for index, prob in enumerate(probs):
        above = bool(prob >= chosen)
        if latched:
            if not above:
                # Re-arm, and forget pre-drop history.
                latched = False
                hits.clear()
            continue

        hits.append(above)
        if len(hits) > window_size:
            del hits[0]
        if sum(hits) >= min_hits:
            triggers.append(index)
            latched = True
            hits.clear()

    return triggers


# ---------------------------------------------------------------------------
# Stream-level metrics
# ---------------------------------------------------------------------------
def _as_clips(clips: Any, name: str) -> list[np.ndarray]:
    """Normalise a per-clip probability sequence into a list of 1-D arrays."""
    if isinstance(clips, np.ndarray):
        if clips.ndim == 0:
            raw_clips: list[Any] = [clips]
        elif clips.ndim == 1:
            # An empty 1-D array is an empty bucket, not one empty clip.
            raw_clips = [] if clips.size == 0 else [clips]
        elif clips.ndim == 2:
            raw_clips = list(clips)
        else:
            raise ValueError(f"{name} must be 1-D or 2-D, got shape {clips.shape}")
    else:
        if isinstance(clips, (str, bytes)):
            raise TypeError(f"{name} must be a sequence of clips")
        raw_clips = list(clips)

    out: list[np.ndarray] = []
    for i, clip in enumerate(raw_clips):
        arr = np.asarray(clip, dtype=np.float64)
        if arr.ndim == 0:
            arr = arr.reshape(1)
        if arr.ndim != 1:
            raise ValueError(f"{name}[{i}] must be one-dimensional")
        if arr.size == 0:
            raise ValueError(f"{name}[{i}] must contain at least one window")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{name}[{i}] contains non-finite values")
        out.append(arr)
    return out


def evaluate_stream(
    pos_clips_probs: Sequence[Sequence[float]] | np.ndarray,
    neg_clips_probs_by_bucket: Mapping[str, Sequence[Sequence[float]]],
    threshold: float,
    hop_s: float = DEFAULT_HOP_S,
    min_hits: int = 2,
    window_size: int = 3,
) -> dict[str, Any]:
    """Evaluate clip streams with the device's 2-of-3 trigger rule.

    Each clip is a sequence of window probabilities at ``hop_s`` spacing.  A
    positive clip is recalled if at least one trigger fires anywhere in it; a
    negative trigger is one false-accept *event*.  (Latching keeps a
    continuously-high negative clip to a single event.)

    Args:
        pos_clips_probs: One probability sequence per positive clip.
        neg_clips_probs_by_bucket: Mapping bucket -> list of probability
            sequences for negative clips.
        threshold: Frozen operating threshold.
        hop_s: Spacing between consecutive windows in seconds.
        min_hits: Hit requirement passed to :func:`simulate_stream_triggers`.
        window_size: Sliding-window size passed to the simulator.

    Returns:
        A dict with ``threshold``, ``recall``, ``fa_per_hour``,
        ``per_bucket_fa_counts`` and ``per_bucket_fa_rates`` (plus window,
        clip and diagnostic counts).
    """
    chosen = float(threshold)
    if not math.isfinite(chosen):
        raise ValueError(f"threshold must be finite, got {threshold!r}")
    hop = float(hop_s)
    if not math.isfinite(hop) or hop <= 0.0:
        raise ValueError(f"hop_s must be finite and > 0, got {hop_s!r}")
    if not isinstance(neg_clips_probs_by_bucket, Mapping):
        raise TypeError(
            "neg_clips_probs_by_bucket must be a mapping of bucket -> clips"
        )

    pos_clips = _as_clips(pos_clips_probs, "pos_clips_probs")
    if not pos_clips:
        raise ValueError("pos_clips_probs must contain at least one clip")

    neg_clips: dict[str, list[np.ndarray]] = {}
    for bucket, clips in neg_clips_probs_by_bucket.items():
        if not isinstance(bucket, str):
            raise TypeError(f"bucket names must be strings, got {bucket!r}")
        neg_clips[bucket] = _as_clips(clips, f"neg clips[{bucket!r}]")

    pos_detected = 0
    for clip in pos_clips:
        if simulate_stream_triggers(clip, chosen, min_hits, window_size):
            pos_detected += 1
    recall = pos_detected / len(pos_clips)

    per_bucket_counts: dict[str, int] = {}
    per_bucket_rates: dict[str, float] = {}
    per_bucket_windows: dict[str, int] = {}
    per_bucket_hours: dict[str, float] = {}
    per_bucket_false_clips: dict[str, int] = {}
    total_windows = 0
    total_fa = 0

    for bucket, clips in neg_clips.items():
        windows = sum(int(clip.size) for clip in clips)
        events = 0
        false_clips = 0
        for clip in clips:
            triggers = simulate_stream_triggers(clip, chosen, min_hits, window_size)
            events += len(triggers)
            false_clips += int(bool(triggers))
        hours = windows * hop / 3600.0
        per_bucket_windows[bucket] = windows
        per_bucket_hours[bucket] = hours
        per_bucket_counts[bucket] = events
        per_bucket_rates[bucket] = _rate(events, hours)
        per_bucket_false_clips[bucket] = false_clips
        total_windows += windows
        total_fa += events

    total_hours = total_windows * hop / 3600.0
    fa_per_hour = _rate(total_fa, total_hours)

    return {
        "threshold": chosen,
        "recall": float(recall),
        "fa_per_hour": float(fa_per_hour),
        "per_bucket_fa_counts": per_bucket_counts,
        "per_bucket_fa_rates": per_bucket_rates,
        "per_bucket_false_clips": per_bucket_false_clips,
        "per_bucket_windows": per_bucket_windows,
        "per_bucket_hours": per_bucket_hours,
        "n_pos_clips": len(pos_clips),
        "n_pos_detected": pos_detected,
        "n_neg_clips": sum(len(clips) for clips in neg_clips.values()),
        "total_windows": total_windows,
        "total_hours": total_hours,
        "total_fa": total_fa,
        "hop_s": hop,
        "min_hits": int(min_hits),
        "window_size": int(window_size),
    }

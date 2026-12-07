#!/usr/bin/env python3
"""Train the "banana bread" DS-CNN key-phrase detector.

This is the Stage 3 training entry point.  It uses the shared pipeline:

* :class:`training.model.DSCNN` for the classifier;
* :mod:`training.dataset` for the manifest, window sampling and balanced
  batches;
* :func:`training.features.extract_log_mel` for the fixed log-mel front end;
* :class:`training.augment.AugmentPipeline` for training-only augmentation;
* :mod:`training.evaluate` for the window and streaming acceptance metrics.

Validation/test negatives are scored on the fixed 100 ms window grid (spec 2.1);
positives are scored on their phrase-centred window.  The threshold is tuned on
validation at <= ``target_fa_per_hour``, then frozen and applied unchanged to
the test split.  The best checkpoint (by validation recall at the FA budget,
with ROC AUC and lower FA as tie-breakers) is written as ``best_model.pt``
together with ``metrics.json`` containing the manifest hash, hyperparameters,
per-bucket counts and both window- and stream-level metrics.

Usage::

    python -m training.train --data-root data/kws --out-dir runs/exp01 \\
        --epochs 40 --batch-size 32 --lr 1e-3 --pos-weight 4.0 \\
        --seed 42 --device auto
"""

from __future__ import annotations

import argparse
import json
import math
import random
import subprocess
import sys
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

if __package__ in (None, ""):  # allow `python training/train.py`
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from training.augment import AugmentPipeline
from training.dataset import (
    NEGATIVE_BUCKETS,
    POSITIVE_BUCKET,
    SPLITS,
    BalancedBatchSampler,
    KwsDataset,
    load_manifest,
    manifest_sha256,
    read_audio_float32,
)
from training.evaluate import (
    compute_window_metrics,
    evaluate_stream,
)
from training.features import (
    WINDOW_SAMPLES,
    extract_log_mel,
    extract_sliding_windows,
)
from training.model import DSCNN

#: Test/validation grid hop from training-spec.md section 2.1.
DEFAULT_HOP_S = 0.1
#: Acceptance gate from training-spec.md section 4.1.
ACCEPT_RECALL = 0.95
#: Silence inserted between clips when simulating a continuous stream.
# 1.2 s gap so a sliding stream window never straddles two adjacent negative
# clips (e.g. "banana" + "bread").
STREAM_GAP_S = 1.2
#: Minimum overlap for a stream window to count as covering a positive clip.
_MIN_CLIP_OVERLAP = WINDOW_SAMPLES // 2


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def _find_kws_root(data_root: str | Path) -> Path:
    """Return the directory that holds ``manifest.csv``."""
    root = Path(data_root)
    for candidate in (root, root / "data" / "kws", root / "kws"):
        if (candidate / "manifest.csv").is_file():
            return candidate
    raise FileNotFoundError(f"could not find manifest.csv under {root}")


def _resolve_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if (
        getattr(torch.backends, "mps", None) is not None
        and torch.backends.mps.is_available()
    ):
        return torch.device("mps")
    return torch.device("cpu")


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _worker_init_fn(worker_id: int) -> None:
    """Give each DataLoader worker a distinct numpy RNG stream."""
    info = torch.utils.data.get_worker_info()
    if info is not None and hasattr(info.dataset, "_rng"):
        info.dataset._rng = np.random.default_rng((int(info.seed), int(worker_id)))


def _collate_batch(
    batch: list[tuple[np.ndarray, float, dict[str, Any]]],
) -> tuple[torch.Tensor, torch.Tensor, list[dict[str, Any]]]:
    """Collate ``(mel, label, meta)`` without requiring identical meta keys."""
    features = torch.from_numpy(np.stack([item[0] for item in batch]))
    labels = torch.tensor([item[1] for item in batch], dtype=torch.float32)
    metas = [item[2] for item in batch]
    return features, labels, metas


def _git_commit(repo_root: Path) -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    commit = result.stdout.strip()
    return commit or None


def _bucket_counts(rows: Iterable[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in rows:
        label = str(row["label"])
        counts[label] = counts.get(label, 0) + 1
    return counts


def _split_rows(
    rows: Sequence[dict[str, Any]], split: str
) -> list[dict[str, Any]]:
    return [row for row in rows if str(row["split"]) == split]


def _json_default(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"not JSON serialisable: {type(value)!r}")


def _roc_auc(pos_scores: np.ndarray, neg_scores: np.ndarray) -> float:
    """Tie-aware ROC AUC, used only to break flat recall ties."""
    pos = np.asarray(pos_scores, dtype=np.float64).reshape(-1)
    neg = np.asarray(neg_scores, dtype=np.float64).reshape(-1)
    if pos.size == 0 or neg.size == 0:
        return 0.5
    scores = np.concatenate([pos, neg])
    unique, inverse = np.unique(scores, return_inverse=True)
    counts = np.bincount(inverse, minlength=unique.size).astype(np.float64)
    cumulative = np.cumsum(counts)
    average_rank = cumulative - (counts - 1.0) / 2.0
    ranks = average_rank[inverse]
    rank_sum = float(ranks[: pos.size].sum())
    return (rank_sum - pos.size * (pos.size + 1) / 2.0) / (
        pos.size * neg.size
    )


# ---------------------------------------------------------------------------
# Fixed-grid evaluation data
# ---------------------------------------------------------------------------
@dataclass
class _EvalData:
    """Cached window features and clip metadata for one split."""

    pos_rows: list[dict[str, Any]]
    neg_rows: dict[str, list[dict[str, Any]]]
    pos_windows: list[np.ndarray]
    neg_windows: dict[str, list[np.ndarray]]
    hop_samples: int
    hop_s: float

    def neg_hours(self) -> dict[str, float]:
        return {
            bucket: sum(len(w) for w in clips) * self.hop_s / 3600.0
            for bucket, clips in self.neg_windows.items()
        }


def _concat(arrays: list[np.ndarray]) -> np.ndarray:
    if not arrays:
        return np.empty(0, dtype=np.float64)
    return np.concatenate([np.asarray(a, dtype=np.float64).reshape(-1) for a in arrays])


def _clip_window_features(audio: np.ndarray, hop_samples: int) -> np.ndarray:
    """Extract fixed-grid window features for one negative clip.

    Cached as ``float16`` to keep validation memory reasonable; inference
    converts each batch back to ``float32``.  Feature values live in ``[0, 1]``
    so half precision is far more resolution than the model needs.
    """
    windows = extract_sliding_windows(audio, hop_samples=hop_samples)
    features = [extract_log_mel(window) for window in windows]
    if not features:  # pragma: no cover - extract_sliding_windows always yields one
        return np.empty((0, 120, 40), dtype=np.float16)
    return np.stack(features).astype(np.float16, copy=False)


def _center_window(audio: np.ndarray) -> np.ndarray:
    """Return the phrase-centred 1.2 s window used for positive scoring.

    Positives are trimmed so the phrase is centred (spec 1.2/2.1); unlike a
    negative clip, only that centre window is a valid positive example.  Using
    every window of a long positive clip would label surrounding silence as a
    positive.
    """
    x = np.asarray(audio, dtype=np.float32).reshape(-1)
    if x.size > WINDOW_SAMPLES:
        start = (x.size - WINDOW_SAMPLES) // 2
        return x[start : start + WINDOW_SAMPLES]
    if x.size == WINDOW_SAMPLES:
        return x
    left = (WINDOW_SAMPLES - x.size) // 2
    return np.pad(x, (left, WINDOW_SAMPLES - x.size - left))


def _positive_window_features(audio: np.ndarray, hop_samples: int = 1600) -> np.ndarray:
    """Score each positive clip on the fixed 100 ms grid.

    Pad both sides with 0.2 s of zeros so even 1.2 s clips slide across
    -200 ms .. +200 ms on the 100 ms grid, matching the positive
    +/-200 ms training shift.  Returns ``(N_win, 120, 40)`` float16.
    """
    x = np.asarray(audio, dtype=np.float32).reshape(-1)
    pad = round(0.2 * 16000)
    padded = np.concatenate(
        (np.zeros(pad, dtype=np.float32), x, np.zeros(pad, dtype=np.float32))
    )
    return _clip_window_features(padded, hop_samples)


def _build_eval_data(
    rows: Sequence[dict[str, Any]], hop_s: float
) -> _EvalData:
    hop_samples = round(hop_s * 16000)
    if hop_samples <= 0:
        raise ValueError("hop_s is too small")
    if abs(hop_samples / 16000.0 - hop_s) > 1e-9:
        raise ValueError("hop_s must be a whole number of samples at 16 kHz")

    pos_rows = [row for row in rows if str(row["label"]) == POSITIVE_BUCKET]
    neg_rows: dict[str, list[dict[str, Any]]] = {}
    for bucket in NEGATIVE_BUCKETS:
        bucket_rows = [row for row in rows if str(row["label"]) == bucket]
        if bucket_rows:
            neg_rows[bucket] = bucket_rows
    # Keep any unexpected non-positive bucket instead of silently dropping it.
    known = set(NEGATIVE_BUCKETS) | {POSITIVE_BUCKET}
    for row in rows:
        label = str(row["label"])
        if label not in known:
            neg_rows.setdefault(label, []).append(row)

    pos_windows: list[np.ndarray] = []
    for row in pos_rows:
        audio = read_audio_float32(row["path"])
        pos_windows.append(_positive_window_features(audio, hop_samples))

    neg_windows: dict[str, list[np.ndarray]] = {}
    for bucket, bucket_rows in neg_rows.items():
        features: list[np.ndarray] = []
        for row in bucket_rows:
            audio = read_audio_float32(row["path"])
            features.append(_clip_window_features(audio, hop_samples))
        neg_windows[bucket] = features

    return _EvalData(
        pos_rows=pos_rows,
        neg_rows=neg_rows,
        pos_windows=pos_windows,
        neg_windows=neg_windows,
        hop_samples=hop_samples,
        hop_s=hop_samples / 16000.0,
    )


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------
def _predict_features(
    model: nn.Module,
    features: np.ndarray,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    """Return sigmoid probabilities for ``features`` shaped ``(N, 120, 40)``."""
    if features.shape[0] == 0:
        return np.empty(0, dtype=np.float64)
    model.eval()
    outputs: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, features.shape[0], batch_size):
            chunk = np.ascontiguousarray(
                features[start : start + batch_size], dtype=np.float32
            )
            batch = torch.from_numpy(chunk).unsqueeze(1).to(device)
            logits = model(batch)
            probs = torch.sigmoid(logits).reshape(-1).float().cpu().numpy()
            outputs.append(probs.astype(np.float64, copy=False))
    return np.concatenate(outputs)


def _predict_clip_list(
    model: nn.Module,
    clips: list[np.ndarray],
    device: torch.device,
    batch_size: int,
) -> list[np.ndarray]:
    """Predict per-clip score arrays.

    Clips are predicted independently so a bucket with thousands of windows
    never has to be stacked into one large float array.
    """
    predictions: list[np.ndarray] = []
    for clip in clips:
        if clip.shape[0] == 0:
            predictions.append(np.empty(0, dtype=np.float64))
        else:
            predictions.append(_predict_features(model, clip, device, batch_size))
    return predictions


def _window_metrics(
    model: nn.Module,
    data: _EvalData,
    target_fa_per_hour: float,
    device: torch.device,
    batch_size: int,
    threshold: float | None = None,
) -> dict[str, Any]:
    """Window-level metrics on the fixed 100 ms grid."""
    pos_clip_scores = _predict_clip_list(model, data.pos_windows, device, batch_size)
    pos_scores = np.array(
        [float(s.max()) for s in pos_clip_scores if s.size > 0],
        dtype=np.float64,
    )
    neg_scores = {}
    for bucket, clips in data.neg_windows.items():
        neg_scores[bucket] = _concat(
            _predict_clip_list(model, clips, device, batch_size)
        )
    metrics = compute_window_metrics(
        pos_scores,
        neg_scores,
        data.neg_hours(),
        target_fa_per_hour=target_fa_per_hour,
        threshold=threshold,
    )
    metrics["auc"] = float(
        _roc_auc(pos_scores, _concat(list(neg_scores.values())))
    )
    per_bucket_auc = {
        bucket: float(_roc_auc(pos_scores, scores))
        for bucket, scores in neg_scores.items()
        if scores.size > 0
    }
    metrics["per_bucket_auc"] = per_bucket_auc
    metrics["min_bucket_auc"] = (
        float(min(per_bucket_auc.values())) if per_bucket_auc else 0.5
    )
    metrics["score_summary"] = {
        "pos_min": float(pos_scores.min()) if pos_scores.size else 0.0,
        "pos_median": float(np.median(pos_scores)) if pos_scores.size else 0.0,
        "pos_max": float(pos_scores.max()) if pos_scores.size else 0.0,
        "neg_max_by_bucket": {
            bucket: float(scores.max())
            for bucket, scores in neg_scores.items()
            if scores.size > 0
        },
    }
    return metrics


def _build_stream_audio(
    rows: Sequence[dict[str, Any]], gap_samples: int
) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Concatenate clips with silence gaps and return the sample spans."""
    pieces: list[np.ndarray] = []
    spans: list[tuple[int, int]] = []
    cursor = 0
    gap = np.zeros(gap_samples, dtype=np.float32)
    for row in rows:
        audio = read_audio_float32(row["path"]).astype(np.float32, copy=False)
        spans.append((cursor, cursor + int(audio.size)))
        pieces.append(audio)
        pieces.append(gap)
        cursor += int(audio.size) + gap_samples
    if not pieces:
        return np.empty(0, dtype=np.float32), spans
    return np.concatenate(pieces), spans


def _stream_probs(
    model: nn.Module,
    audio: np.ndarray,
    hop_samples: int,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    """Run the model over every 1.2 s window on a fixed grid."""
    if audio.size <= WINDOW_SAMPLES:
        starts = [0]
    else:
        starts = list(range(0, audio.size - WINDOW_SAMPLES + 1, hop_samples))
    if not starts:
        return np.empty(0, dtype=np.float64)

    probs = np.empty(len(starts), dtype=np.float64)
    for begin in range(0, len(starts), batch_size):
        chunk_starts = starts[begin : begin + batch_size]
        features = np.stack(
            [extract_log_mel(audio[start : start + WINDOW_SAMPLES]) for start in chunk_starts]
        ).astype(np.float32, copy=False)
        probs[begin : begin + len(chunk_starts)] = _predict_features(
            model, features, device, batch_size
        )
    return probs


def _clip_prob_slices(
    probs: np.ndarray,
    spans: list[tuple[int, int]],
    hop_samples: int,
) -> list[np.ndarray]:
    """Select stream probabilities belonging to each positive clip."""
    if probs.size == 0:
        return [np.empty(0, dtype=np.float64) for _ in spans]
    starts = np.arange(probs.size, dtype=np.int64) * hop_samples
    ends = starts + WINDOW_SAMPLES
    out: list[np.ndarray] = []
    for clip_start, clip_end in spans:
        if clip_end <= clip_start:
            centre = clip_start
            index = int(np.argmin(np.abs(starts + WINDOW_SAMPLES // 2 - centre)))
            out.append(np.array([probs[index]], dtype=np.float64))
            continue
        overlap = np.minimum(ends, clip_end) - np.maximum(starts, clip_start)
        indices = np.flatnonzero(overlap >= _MIN_CLIP_OVERLAP)
        if indices.size == 0:
            centre = (clip_start + clip_end) // 2
            index = int(np.argmin(np.abs(starts + WINDOW_SAMPLES // 2 - centre)))
            indices = np.array([index])
        out.append(probs[indices])
    return out


def _stream_metrics(
    model: nn.Module,
    data: _EvalData,
    threshold: float,
    device: torch.device,
    batch_size: int,
    gap_s: float = STREAM_GAP_S,
) -> dict[str, Any]:
    """Streaming metrics with the device's 2-of-3 latch/re-arm rule."""
    gap_samples = round(gap_s * 16000)

    pos_audio, spans = _build_stream_audio(data.pos_rows, gap_samples)
    pos_probs = _stream_probs(model, pos_audio, data.hop_samples, device, batch_size)
    pos_clips = _clip_prob_slices(pos_probs, spans, data.hop_samples)

    neg_clips: dict[str, list[np.ndarray]] = {}
    for bucket, rows in data.neg_rows.items():
        audio, _ = _build_stream_audio(rows, gap_samples)
        probs = _stream_probs(model, audio, data.hop_samples, device, batch_size)
        neg_clips[bucket] = [probs] if probs.size else []

    return evaluate_stream(
        pos_clips,
        neg_clips,
        threshold,
        hop_s=data.hop_s,
    )


# ---------------------------------------------------------------------------
# Metrics report
# ---------------------------------------------------------------------------
def _build_report(
    args: argparse.Namespace,
    kws_root: Path,
    manifest_hash: str,
    split_counts: dict[str, dict[str, int]],
    model: nn.Module,
    hyperparams: dict[str, Any],
    model_version: str,
    git_commit: str | None,
    best_epoch: int,
    epochs_run: int,
    best_threshold: float,
    history: list[dict[str, Any]],
    val_window: dict[str, Any],
    val_stream: dict[str, Any],
    test_window: dict[str, Any],
    test_stream: dict[str, Any],
    duration_s: float,
) -> dict[str, Any]:
    target = float(args.target_fa_per_hour)
    window_ok = (
        test_window["recall"] >= ACCEPT_RECALL
        and test_window["fa_per_hour"] <= target
    )
    stream_ok = (
        test_stream["recall"] >= ACCEPT_RECALL
        and test_stream["fa_per_hour"] <= target
    )
    return {
        "schema_version": 1,
        "model_version": model_version,
        "manifest_sha256": manifest_hash,
        "created_utc": datetime.now(timezone.utc).isoformat(  # noqa: UP017
            timespec="seconds"
        ),
        "git_commit": git_commit,
        "manifest": {
            "root": str(kws_root),
            "path": str(kws_root / "manifest.csv"),
            "sha256": manifest_hash,
            "verify_hash": bool(args.verify_hash),
        },
        "hyperparams": hyperparams,
        "training": {
            "device": str(args.device),
            "device_resolved": str(next(model.parameters()).device),
            "epochs_requested": args.epochs,
            "epochs_run": epochs_run,
            "best_epoch": best_epoch,
            "duration_s": round(duration_s, 2),
            "history": history,
        },
        "per_bucket_counts": split_counts,
        "threshold": float(best_threshold),
        "val": {
            "per_bucket_counts": split_counts.get("val", {}),
            "window": val_window,
            "stream": val_stream,
        },
        "test": {
            "per_bucket_counts": split_counts.get("test", {}),
            "window": test_window,
            "stream": test_stream,
        },
        "acceptance": {
            "target_recall": ACCEPT_RECALL,
            "target_fa_per_hour": target,
            "window_passed": bool(window_ok),
            "stream_passed": bool(stream_ok),
            "passed": bool(window_ok and stream_ok),
        },
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the DS-CNN banana-bread key-phrase detector.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--data-root", default="data/kws")
    parser.add_argument("--out-dir", default="runs/exp01")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--pos-weight", type=float, default=4.0)
    parser.add_argument(
        "--label-smoothing",
        type=float,
        default=0.05,
        help="binary label smoothing in [0, 0.5) to prevent logit saturation",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--target-fa-per-hour",
        type=float,
        default=1.0,
        help="false-accept budget used to tune and report the threshold",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=8,
        help="early-stop after this many epochs without val improvement",
    )
    parser.add_argument(
        "--min-epochs",
        type=int,
        default=15,
        help="minimum epochs to run before early stopping can trigger",
    )
    parser.add_argument(
        "--steps-per-epoch",
        type=int,
        default=0,
        help="training batches per epoch (0 = auto to cover negative pool)",
    )
    parser.add_argument(
        "--p-noise",
        type=float,
        default=0.4,
        help="probability of additive noise on non-noise training clips",
    )
    parser.add_argument(
        "--neg-ratio",
        type=float,
        default=6.0,
        help="desired negatives per positive in BalancedBatchSampler",
    )
    parser.add_argument(
        "--neg-shift-ms",
        type=float,
        default=300.0,
        help="random +/- shift in ms for training near_miss and short negative clips",
    )
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--hop-s", type=float, default=DEFAULT_HOP_S)
    parser.add_argument(
        "--num-workers", type=int, default=0, help="DataLoader workers"
    )
    parser.add_argument(
        "--no-verify-hash",
        dest="verify_hash",
        action="store_false",
        help="do not check manifest.csv against splits.json",
    )
    parser.set_defaults(verify_hash=True)
    args = parser.parse_args(argv)

    if args.epochs < 1:
        parser.error("--epochs must be >= 1")
    if args.batch_size < 2:
        parser.error("--batch-size must be >= 2")
    if args.lr <= 0:
        parser.error("--lr must be > 0")
    if args.pos_weight <= 0:
        parser.error("--pos-weight must be > 0")
    if not 0.0 <= args.label_smoothing < 0.5:
        parser.error("--label-smoothing must be in [0, 0.5)")
    if args.target_fa_per_hour < 0:
        parser.error("--target-fa-per-hour must be >= 0")
    if args.patience < 1:
        parser.error("--patience must be >= 1")
    if args.min_epochs < 0:
        parser.error("--min-epochs must be >= 0")
    if args.steps_per_epoch < 0:
        parser.error("--steps-per-epoch must be >= 0")
    if not 0.0 <= args.p_noise <= 1.0:
        parser.error("--p-noise must be in [0, 1]")
    if args.hop_s <= 0:
        parser.error("--hop-s must be > 0")
    if args.neg_shift_ms < 0:
        parser.error("--neg-shift-ms must be >= 0")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    _seed_everything(args.seed)

    kws_root = _find_kws_root(args.data_root)
    manifest_path = kws_root / "manifest.csv"
    manifest_hash = manifest_sha256(manifest_path)
    rows = load_manifest(kws_root, verify_hash=args.verify_hash)
    splits = {split: _split_rows(rows, split) for split in SPLITS}
    for split in ("train", "val", "test"):
        if not splits[split]:
            raise SystemExit(f"split {split!r} has no rows in {manifest_path}")
        counts = _bucket_counts(splits[split])
        if counts.get(POSITIVE_BUCKET, 0) == 0:
            raise SystemExit(f"split {split!r} has no positive clips")
        if all(count == 0 for bucket, count in counts.items() if bucket != POSITIVE_BUCKET):
            raise SystemExit(f"split {split!r} has no negative clips")

    split_counts = {split: _bucket_counts(splits[split]) for split in SPLITS}
    train_negatives = sum(
        count
        for bucket, count in split_counts["train"].items()
        if bucket != POSITIVE_BUCKET
    )

    device = _resolve_device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"manifest: {manifest_path}")
    print(f"manifest_sha256: {manifest_hash}")
    for split in SPLITS:
        detail = " ".join(
            f"{bucket}={count}"
            for bucket, count in sorted(split_counts[split].items())
        )
        print(f"  {split:<5} {detail}")
    print(f"device: {device}")
    print(f"out_dir: {out_dir}")

    # --- training data ---------------------------------------------------
    noise_paths = [
        row["path"] for row in splits["train"] if str(row["label"]) == "noise"
    ]
    # KwsDataset._sample_start already shifts positives by +/-200 ms and keeps
    # near_miss centered; disable AugmentPipeline's extra time_shift to avoid
    # double-shifting positives by up to +/-400 ms, and keep augmentation
    # moderate so the compact DS-CNN can still separate near-misses cleanly.
    augment = AugmentPipeline(
        enabled=True,
        sample_rate=16000,
        gain_db=(-10.0, 8.0),
        speed_range=(0.93, 1.07),
        pitch_range=(-1.5, 1.5),
        p_gain=0.6,
        p_speed=0.25,
        p_pitch=0.2,
        p_time_shift=0.0,
        p_spec=0.5,
        spec_max_freq_masks=1,
        spec_max_freq_width=6,
        spec_max_time_masks=1,
        spec_max_time_width=10,
    )
    train_dataset = KwsDataset(
        splits["train"],
        kws_root,
        split="train",
        feature_fn=extract_log_mel,
        augment=augment,
        noise_paths=noise_paths,
        seed=args.seed,
        p_noise=args.p_noise,
        neg_shift_ms=args.neg_shift_ms,
    )
    probe_sampler = BalancedBatchSampler(
        train_dataset.labels,
        batch_size=args.batch_size,
        neg_ratio=args.neg_ratio,
        seed=args.seed,
    )
    if args.steps_per_epoch > 0:
        steps_per_epoch = args.steps_per_epoch
    elif probe_sampler.neg_per_batch > 0 and probe_sampler.num_negatives > 0:
        steps_per_epoch = max(
            len(probe_sampler),
            math.ceil(probe_sampler.num_negatives / probe_sampler.neg_per_batch),
        )
    else:
        steps_per_epoch = len(probe_sampler)
    sampler = BalancedBatchSampler(
        train_dataset.labels,
        batch_size=args.batch_size,
        neg_ratio=args.neg_ratio,
        seed=args.seed,
        batches_per_epoch=steps_per_epoch,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        collate_fn=_collate_batch,
        worker_init_fn=_worker_init_fn if args.num_workers > 0 else None,
    )

    # --- fixed-grid validation data --------------------------------------
    print("extracting validation windows ...")
    val_data = _build_eval_data(splits["val"], args.hop_s)

    # --- model / optimiser ----------------------------------------------
    model = DSCNN().to(device)
    parameter_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    pos_weight = torch.tensor(float(args.pos_weight), device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.lr * 0.01
    )

    hyperparams = {
        **vars(args),
        "feature": {
            "sample_rate": 16000,
            "window_samples": WINDOW_SAMPLES,
            "n_mels": 40,
            "frames": 120,
            "hop_s": args.hop_s,
        },
        "model": {
            "name": "DSCNN",
            "parameters": int(parameter_count),
            "input_shape": [1, 120, 40],
        },
        "loss": {
            "name": "BCEWithLogitsLoss",
            "pos_weight": float(args.pos_weight),
            "label_smoothing": float(args.label_smoothing),
        },
        "optimizer": {
            "name": "AdamW",
            "lr": args.lr,
            "weight_decay": args.weight_decay,
        },
        "scheduler": {
            "name": "CosineAnnealingLR",
            "t_max": args.epochs,
            "eta_min": args.lr * 0.01,
        },
        "batch_sampler": {
            "name": "BalancedBatchSampler",
            "neg_ratio": args.neg_ratio,
            "batch_size": args.batch_size,
            "batches_per_epoch": int(steps_per_epoch),
        },
        "noise_pool_size": len(noise_paths),
        "train_negatives": int(train_negatives),
        "stream_gap_s": STREAM_GAP_S,
        "neg_shift_ms": float(args.neg_shift_ms),
    }

    print(
        f"model: {parameter_count} parameters | "
        f"train batches/epoch: {len(train_loader)} | "
        f"noise pool: {len(noise_paths)}"
    )

    # --- training loop ---------------------------------------------------
    history: list[dict[str, Any]] = []
    best_state: dict[str, torch.Tensor] | None = None
    best_threshold = 0.5
    best_epoch = 0
    best_key: tuple[float, float, float, float] | None = None
    epochs_without_improvement = 0
    min_epochs = min(args.min_epochs, args.epochs)
    started = datetime.now(timezone.utc)  # noqa: UP017
    model_version = (
        f"dscnn-{started.strftime('%Y%m%dT%H%M%SZ')}-seed{args.seed}"
    )

    for epoch in range(1, args.epochs + 1):
        train_dataset.set_epoch(epoch)
        sampler.set_epoch(epoch)
        model.train()
        running_loss = 0.0
        seen = 0

        for features, labels, _meta in train_loader:
            if not torch.is_tensor(features):  # pragma: no cover - defensive
                features = torch.as_tensor(features)
            features = features.float().to(device)
            targets = labels.float().reshape(-1, 1).to(device)
            if args.label_smoothing > 0.0:
                targets = (
                    targets * (1.0 - args.label_smoothing)
                    + 0.5 * args.label_smoothing
                )

            optimizer.zero_grad(set_to_none=True)
            logits = model(features)
            loss = criterion(logits, targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

            batch_size = int(features.shape[0])
            running_loss += float(loss.detach()) * batch_size
            seen += batch_size

        scheduler.step()
        train_loss = running_loss / max(seen, 1)

        val_window = _window_metrics(
            model,
            val_data,
            args.target_fa_per_hour,
            device,
            args.batch_size,
        )
        key = (
            float(val_window["recall"]),
            -float(val_window["fa_per_hour"]),
            float(val_window["min_bucket_auc"]),
            float(val_window["auc"]),
        )
        improved = best_key is None or key > best_key
        if improved:
            best_key = key
            best_epoch = epoch
            best_threshold = float(val_window["threshold"])
            best_state = {
                name: tensor.detach().cpu().clone()
                for name, tensor in model.state_dict().items()
            }
            epochs_without_improvement = 0
            checkpoint = {
                "state_dict": best_state,
                "threshold": best_threshold,
                "epoch": best_epoch,
                "manifest_sha256": manifest_hash,
                "hyperparams": hyperparams,
                "model_version": model_version,
                "feature_shape": [1, 120, 40],
            }
            torch.save(checkpoint, out_dir / "best_model.pt")
        else:
            epochs_without_improvement += 1

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 6),
                "lr": float(optimizer.param_groups[0]["lr"]),
                "val_recall": float(val_window["recall"]),
                "val_fa_per_hour": float(val_window["fa_per_hour"]),
                "val_threshold": float(val_window["threshold"]),
                "val_auc": float(val_window["auc"]),
                "val_min_bucket_auc": float(val_window["min_bucket_auc"]),
                "improved": bool(improved),
            }
        )
        print(
            f"epoch {epoch:3d}/{args.epochs} "
            f"loss={train_loss:.4f} "
            f"val_recall={val_window['recall']:.3f} "
            f"val_fa/h={val_window['fa_per_hour']:.2f} "
            f"auc={val_window['auc']:.3f} "
            f"min_auc={val_window['min_bucket_auc']:.3f} "
            f"thr={val_window['threshold']:.4f}"
            + (" *" if improved else "")
        )

        if epoch >= min_epochs and epochs_without_improvement >= args.patience:
            print(
                f"early stop at epoch {epoch}: no val improvement "
                f"for {args.patience} epochs (min_epochs={min_epochs})"
            )
            break

    if best_state is None:  # pragma: no cover - epochs >= 1 guarantees a fit
        raise RuntimeError("training produced no checkpoint")
    epochs_run = len(history)

    # --- freeze the validation threshold and evaluate --------------------
    model.load_state_dict(best_state)
    model.eval()
    frozen = float(best_threshold)
    print(f"\nbest epoch {best_epoch}, frozen threshold {frozen:.6f}")

    val_window = _window_metrics(
        model,
        val_data,
        args.target_fa_per_hour,
        device,
        args.batch_size,
        threshold=frozen,
    )
    print("evaluating validation stream ...")
    val_stream = _stream_metrics(
        model, val_data, frozen, device, args.batch_size
    )
    del val_data

    print("extracting test windows ...")
    test_data = _build_eval_data(splits["test"], args.hop_s)
    test_window = _window_metrics(
        model,
        test_data,
        args.target_fa_per_hour,
        device,
        args.batch_size,
        threshold=frozen,
    )
    print("evaluating test stream ...")
    test_stream = _stream_metrics(
        model, test_data, frozen, device, args.batch_size
    )

    duration_s = (
        datetime.now(timezone.utc) - started  # noqa: UP017
    ).total_seconds()
    report = _build_report(
        args=args,
        kws_root=kws_root,
        manifest_hash=manifest_hash,
        split_counts=split_counts,
        model=model,
        hyperparams=hyperparams,
        model_version=model_version,
        git_commit=_git_commit(Path(__file__).resolve().parents[1]),
        best_epoch=best_epoch,
        epochs_run=epochs_run,
        best_threshold=frozen,
        history=history,
        val_window=val_window,
        val_stream=val_stream,
        test_window=test_window,
        test_stream=test_stream,
        duration_s=duration_s,
    )
    report_path = out_dir / "metrics.json"
    report_path.write_text(
        json.dumps(report, indent=2, sort_keys=True, default=_json_default) + "\n",
        encoding="utf-8",
    )

    print("\ntest window: "
          f"recall={test_window['recall']:.3f} "
          f"fa/h={test_window['fa_per_hour']:.3f} "
          f"per_bucket_fa={test_window['per_bucket_fa_counts']}")
    print("test stream: "
          f"recall={test_stream['recall']:.3f} "
          f"fa/h={test_stream['fa_per_hour']:.3f} "
          f"per_bucket_fa={test_stream['per_bucket_fa_counts']}")
    print(
        "acceptance: "
        f"{'PASS' if report['acceptance']['passed'] else 'FAIL'} "
        f"(window={report['acceptance']['window_passed']}, "
        f"stream={report['acceptance']['stream_passed']})"
    )
    print(f"wrote {out_dir / 'best_model.pt'}")
    print(f"wrote {report_path}")
    return 0 if report["acceptance"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

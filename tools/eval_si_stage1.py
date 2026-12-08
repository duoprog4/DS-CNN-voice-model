"""Evaluate a quantized Stage-1 speaker-independent KWS ``.tflite`` model.

The model is broken down by owner vs unseen TTS voices: clips from the chosen
split are grouped into seven buckets (owner/tts positives and near-misses,
own/other negatives, noise) and scored against a probability threshold.

Usage
-----
    python tools/eval_si_stage1.py --tflite runs/kws_si/model_int8.tflite \
        --manifest data/kws_si/manifest.csv --split test --thr 0.85 \
        --out runs/kws_si/eval_si_stage1.json

Threshold resolution: ``--thr`` wins; otherwise ``val_int8_tuned_threshold``
then ``threshold`` from ``--metrics``; otherwise 0.85.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training.dataset import read_audio_float32
from training.export_tflite import TFLiteRunner
from training.features import WINDOW_SAMPLES, extract_log_mel

DEFAULT_THRESHOLD = 0.85
BUCKET_ORDER = (
    "owner_pos",
    "tts_pos",
    "owner_near_miss",
    "tts_near_miss",
    "own_neg",
    "other_neg",
    "noise",
)


def _center_window(audio: np.ndarray) -> np.ndarray:
    """Center-crop or center-zero-pad *audio* to ``WINDOW_SAMPLES`` float32."""
    x = np.asarray(audio, dtype=np.float32).reshape(-1)
    if x.size >= WINDOW_SAMPLES:
        off = (x.size - WINDOW_SAMPLES) // 2
        return x[off : off + WINDOW_SAMPLES]
    left = (WINDOW_SAMPLES - x.size) // 2
    return np.pad(x, (left, WINDOW_SAMPLES - x.size - left), mode="constant")


def _resolve_threshold(args: argparse.Namespace) -> float:
    if args.thr is not None:
        return float(args.thr)
    metrics_path = Path(args.metrics)
    if metrics_path.is_file():
        try:
            payload = json.loads(metrics_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            payload = {}
        for key in ("val_int8_tuned_threshold", "threshold"):
            value = payload.get(key)
            if value is not None:
                return float(value)
    return DEFAULT_THRESHOLD


def _bucket_of(label: str, session: str) -> str:
    is_tts = session.startswith("tts_")
    if label == "positive":
        return "tts_pos" if is_tts else "owner_pos"
    if label == "near_miss":
        return "tts_near_miss" if is_tts else "owner_near_miss"
    if label == "own_neg":
        return "own_neg"
    if label == "other_neg":
        return "other_neg"
    if label == "noise":
        return "noise"
    raise ValueError(f"unknown label {label!r} in manifest")


def _bucket_stats(probs: np.ndarray, threshold: float) -> dict:
    n = int(probs.size)
    if n == 0:
        return {
            "n": 0,
            "hits": 0,
            "rate": 0.0,
            "min_p": None,
            "mean_p": None,
            "max_p": None,
        }
    hits = int(np.count_nonzero(probs >= threshold))
    return {
        "n": n,
        "hits": hits,
        "rate": float(hits / n),
        "min_p": float(np.min(probs)),
        "mean_p": float(np.mean(probs)),
        "max_p": float(np.max(probs)),
    }


def _print_table(rows: dict[str, dict]) -> None:
    header = f"{'bucket':<18} {'n':>4} {'hits':>5} {'rate':>7} {'min_p':>8} {'mean_p':>8} {'max_p':>8}"
    print(header)
    print("-" * len(header))
    for bucket in BUCKET_ORDER:
        s = rows[bucket]
        fmt = lambda v: "-" if v is None else f"{v:.4f}"
        print(
            f"{bucket:<18} {s['n']:>4} {s['hits']:>5} {s['rate']:>7.4f} "
            f"{fmt(s['min_p']):>8} {fmt(s['mean_p']):>8} {fmt(s['max_p']):>8}"
        )


def _print_session_recall(rows: dict[str, dict]) -> None:
    if not rows:
        return
    print()
    print("per-session recall (positive clips)")
    header = f"{'session':<30} {'n':>4} {'hits':>5} {'rate':>7}"
    print(header)
    print("-" * len(header))
    for session, s in sorted(rows.items()):
        print(f"{session:<30} {s['n']:>4} {s['hits']:>5} {s['rate']:>7.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tflite", type=Path, default=Path("runs/kws_si/model_int8.tflite"))
    parser.add_argument("--manifest", type=Path, default=Path("data/kws_si/manifest.csv"))
    parser.add_argument("--metrics", type=Path, default=Path("runs/kws_si/export_metrics.json"))
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--thr", type=float, default=None)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    threshold = _resolve_threshold(args)
    runner = TFLiteRunner(Path(args.tflite))

    manifest_path = Path(args.manifest)
    manifest_root = manifest_path.parent
    rows: list[dict] = []
    skipped = 0
    with manifest_path.open("r", encoding="utf-8") as fh:
        header = fh.readline().strip().split(",")
        idx = {name: i for i, name in enumerate(header)}
        for line in fh:
            fields = line.strip().split(",")
            if len(fields) <= max(idx.values()):
                continue
            if fields[idx["split"]] != args.split:
                continue
            label = fields[idx["label"]]
            session = fields[idx["session"]]
            wav = manifest_root / fields[idx["file"]]
            try:
                audio = read_audio_float32(wav)
            except (OSError, ValueError):
                skipped += 1
                continue
            rows.append(
                {
                    "bucket": _bucket_of(label, session),
                    "session": session,
                    "features": extract_log_mel(_center_window(audio)),
                }
            )

    if not rows:
        raise SystemExit(f"no clips found for split {args.split!r} in {manifest_path}")

    feats = np.stack([r["features"] for r in rows]).astype(np.float32)
    probs = runner.predict_features(feats)

    bucket_probs: dict[str, list[float]] = {b: [] for b in BUCKET_ORDER}
    session_probs: dict[str, list[float]] = {}
    for row, p in zip(rows, probs):
        bucket_probs[row["bucket"]].append(float(p))
        if row["bucket"].endswith("_pos"):
            session_probs.setdefault(row["session"], []).append(float(p))

    bucket_rows = {
        b: _bucket_stats(np.asarray(bucket_probs[b], dtype=np.float64), threshold)
        for b in BUCKET_ORDER
    }
    session_rows = {
        s: _bucket_stats(np.asarray(ps, dtype=np.float64), threshold)
        for s, ps in session_probs.items()
    }

    print(f"split={args.split} threshold={threshold:.6f} clips={len(rows)} skipped={skipped}")
    print()
    _print_table(bucket_rows)
    _print_session_recall(session_rows)

    if args.out is not None:
        payload = {
            "split": args.split,
            "threshold": float(threshold),
            "tflite": str(args.tflite),
            "manifest": str(manifest_path),
            "num_clips": int(len(rows)),
            "skipped": int(skipped),
            "buckets": bucket_rows,
            "positive_sessions": session_rows,
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print()
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

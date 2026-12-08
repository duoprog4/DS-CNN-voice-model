#!/usr/bin/env python3
"""On-device 2-stage verification for XIAO ESP32-S3 KWS + SpeakerEmbedder firmware.

Uses the firmware's `'W'` serial hook (`'W'` -> `"READY"` -> 19200 float32
samples -> `"WTEST,<kws_prob>,<cos_sim>,<feat_us>,<kws_inf_us>,<emb_inf_us>"`)
to verify on real ESP32-S3 hardware:
  1. Probability parity: `|kws_host_int8 - kws_device| < 0.02`.
  2. Cosine parity: `|cos_host_int8 - cos_device| < 0.02`.
  3. Stage-1 recall on owner positives AND unseen TTS positives.
  4. Stage-2 separation: owner positives `cos >= vp_thr` vs unseen TTS positives `cos < vp_thr`.

Run with `.venv_export\\Scripts\\python.exe tools/verify_2stage_device.py --port COM4`.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import serial

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training.dataset import read_audio_float32
from training.features import WINDOW_SAMPLES, extract_log_mel
from training.export_tflite import TFLiteRunner
from embedding.export_tflite import EmbedderTFLiteRunner


def _center_window(audio: np.ndarray) -> np.ndarray:
    if audio.size >= WINDOW_SAMPLES:
        off = (audio.size - WINDOW_SAMPLES) // 2
        return audio[off : off + WINDOW_SAMPLES].astype(np.float32)
    left = (WINDOW_SAMPLES - audio.size) // 2
    right = WINDOW_SAMPLES - audio.size - left
    return np.pad(audio, (left, right), mode="constant").astype(np.float32)


def _load_voiceprint(path: Path) -> tuple[np.ndarray, float]:
    with path.open(encoding="utf-8") as f:
        vp = json.load(f)
    centroid = np.asarray(vp["centroid"], dtype=np.float32)
    thr = float(vp.get("threshold", 0.65))
    return centroid, thr


def _load_kws_thr(metrics_path: Path, default: float) -> float:
    if not metrics_path.exists():
        return default
    try:
        with metrics_path.open(encoding="utf-8") as f:
            m = json.load(f)
        for key in ("val_int8_tuned_threshold", "threshold", "kws_thr"):
            if key in m and m[key] is not None:
                return float(m[key])
        return default
    except (OSError, ValueError, TypeError):
        return default


def _query_device(ser: serial.Serial, audio: np.ndarray, timeout_s: float = 2.0) -> tuple[float, float, int, int, int]:
    payload = audio.astype("<f4").tobytes()
    assert len(payload) == WINDOW_SAMPLES * 4

    ser.reset_input_buffer()
    ser.write(b"W")
    ser.flush()

    t0 = time.monotonic()
    ready = False
    while time.monotonic() - t0 < timeout_s:
        line = ser.readline().decode("utf-8", errors="replace").strip()
        if line == "READY":
            ready = True
            break
    if not ready:
        raise TimeoutError("Timed out waiting for READY from device after sending 'W'")

    mv = memoryview(payload)
    for off in range(0, len(payload), 1024):
        ser.write(mv[off : off + 1024])
        ser.flush()
        ack = ser.read(1)
        if ack != b"K":
            raise RuntimeError(f"Missing block ACK at offset {off} (got {ack!r})")

    t1 = time.monotonic()
    while time.monotonic() - t1 < timeout_s:
        line = ser.readline().decode("utf-8", errors="replace").strip()
        if line.startswith("WTEST,"):
            parts = line.split(",")
            return float(parts[1]), float(parts[2]), int(parts[3]), int(parts[4]), int(parts[5])
        if line.startswith("WTEST aborted"):
            raise RuntimeError(f"Device reported error: {line}")
    raise TimeoutError("Timed out waiting for WTEST response from device")


def _select_clips(manifest_path: Path) -> list[tuple[str, Path]]:
    by_bucket: dict[str, list[Path]] = {}
    data_root = manifest_path.parent
    with manifest_path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["split"] == "test":
                by_bucket.setdefault(row["label"], []).append(data_root / row["file"])

    selected: list[tuple[str, Path]] = []
    # Owner positives: session_03_* only (held-out owner session)
    owner_pos = sorted([p for p in by_bucket.get("positive", []) if p.name.startswith("session_03_")])
    for p in owner_pos[:10]:
        selected.append(("owner_pos", p))
    # Unseen TTS positives
    tts_pos = sorted([p for p in by_bucket.get("positive", []) if p.name.startswith("tts_")])
    for p in tts_pos[:10]:
        selected.append(("tts_pos", p))
    # Negative buckets
    for bucket in ("near_miss", "own_neg", "other_neg", "noise"):
        for p in sorted(by_bucket.get(bucket, []))[:5]:
            selected.append((bucket, p))
    return selected


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify 2-stage KWS+Embedder firmware on live XIAO ESP32-S3.")
    ap.add_argument("--port", required=True, help="Serial port (e.g. COM4)")
    ap.add_argument("--manifest", type=Path, default=REPO_ROOT / "data" / "kws_si" / "manifest.csv")
    ap.add_argument("--kws-tflite", type=Path, default=REPO_ROOT / "runs" / "kws_si" / "model_int8.tflite")
    ap.add_argument("--emb-tflite", type=Path, default=REPO_ROOT / "runs" / "emb01" / "embedder_int8.tflite")
    ap.add_argument("--voiceprint", type=Path, default=REPO_ROOT / "runs" / "emb01" / "owner_voiceprint_int8.json")
    ap.add_argument("--metrics", type=Path, default=REPO_ROOT / "runs" / "kws_si" / "export_metrics.json")
    ap.add_argument("--kws-thr", type=float, default=0.85, help="Stage-1 recall threshold if metrics missing")
    ap.add_argument("--out", type=Path, default=None, help="Optional JSON report path")
    args = ap.parse_args()

    if not args.manifest.exists():
        print(f"Manifest not found: {args.manifest}")
        return 1
    if not args.kws_tflite.exists():
        print(f"KWS model not found: {args.kws_tflite}")
        return 1
    if not args.emb_tflite.exists():
        print(f"Embedder model not found: {args.emb_tflite}")
        return 1
    if not args.voiceprint.exists():
        print(f"Voiceprint not found: {args.voiceprint}")
        return 1

    kws_runner = TFLiteRunner(args.kws_tflite)
    emb_runner = EmbedderTFLiteRunner(args.emb_tflite)
    centroid, vp_thr = _load_voiceprint(args.voiceprint)
    kws_thr = _load_kws_thr(args.metrics, args.kws_thr)

    selected = _select_clips(args.manifest)
    if not selected:
        print("No test clips selected from manifest.")
        return 1

    results = []
    max_kws_diff = 0.0
    max_cos_diff = 0.0

    with serial.Serial(args.port, 115200, timeout=2.0) as ser:
        for bucket, path in selected:
            audio = _center_window(read_audio_float32(path))
            mel = extract_log_mel(audio)[None, :, :]

            # Host int8 predictions
            kws_host = float(kws_runner.predict_features(mel)[0])
            emb_host = emb_runner.embed_features(mel, normalize=True)[0]
            cos_host = float(np.dot(emb_host, centroid) / (np.linalg.norm(emb_host) * np.linalg.norm(centroid)))

            # Device query with 1 retry on transient USB hiccup
            kws_dev = cos_dev = feat_us = kws_inf_us = emb_inf_us = 0.0
            for attempt in range(2):
                try:
                    kws_dev, cos_dev, feat_us, kws_inf_us, emb_inf_us = _query_device(ser, audio)
                    break
                except (RuntimeError, TimeoutError):
                    if attempt == 1:
                        raise
                    time.sleep(0.5)
                    ser.reset_input_buffer()

            kws_diff = abs(kws_host - kws_dev)
            cos_diff = abs(cos_host - cos_dev)
            max_kws_diff = max(max_kws_diff, kws_diff)
            max_cos_diff = max(max_cos_diff, cos_diff)

            results.append(
                {
                    "bucket": bucket,
                    "clip": path.name,
                    "kws_host": kws_host,
                    "kws_dev": kws_dev,
                    "kws_diff": kws_diff,
                    "cos_host": cos_host,
                    "cos_dev": cos_dev,
                    "cos_diff": cos_diff,
                    "feat_ms": feat_us / 1000.0,
                    "kws_ms": kws_inf_us / 1000.0,
                    "emb_ms": emb_inf_us / 1000.0,
                }
            )
            print(
                f"{bucket:10s} {path.name:28s} "
                f"kws_host={kws_host:.4f} kws_dev={kws_dev:.4f} diff={kws_diff:.5f} "
                f"cos_host={cos_host:.4f} cos_dev={cos_dev:.4f} diff={cos_diff:.5f} "
                f"kws_ms={kws_inf_us/1000:.1f} emb_ms={emb_inf_us/1000:.1f}"
            )

    # Gate checks
    owner_pos = [r for r in results if r["bucket"] == "owner_pos"]
    tts_pos = [r for r in results if r["bucket"] == "tts_pos"]

    stage1_recall_owner = sum(1 for r in owner_pos if r["kws_dev"] >= kws_thr) / len(owner_pos) if owner_pos else 0.0
    stage1_recall_tts = sum(1 for r in tts_pos if r["kws_dev"] >= kws_thr) / len(tts_pos) if tts_pos else 0.0
    stage2_sep_owner = sum(1 for r in owner_pos if r["cos_dev"] >= vp_thr) / len(owner_pos) if owner_pos else 0.0
    stage2_sep_tts = sum(1 for r in tts_pos if r["cos_dev"] < vp_thr) / len(tts_pos) if tts_pos else 0.0

    parity_ok = max_kws_diff < 0.02 and max_cos_diff < 0.02

    summary = {
        "n_clips": len(results),
        "max_kws_diff": max_kws_diff,
        "max_cos_diff": max_cos_diff,
        "parity_ok": parity_ok,
        "kws_thr": kws_thr,
        "vp_thr": vp_thr,
        "stage1_recall_owner": stage1_recall_owner,
        "stage1_recall_tts": stage1_recall_tts,
        "stage2_sep_owner": stage2_sep_owner,
        "stage2_sep_tts": stage2_sep_tts,
        "clips": results,
    }

    print("\n=== 2-Stage On-Device Validation Summary ===")
    print(f"Clips tested:          {len(results)}")
    print(f"Max |kws_host - kws_dev|:  {max_kws_diff:.6f}  (< 0.02 -> {'PASS' if max_kws_diff < 0.02 else 'FAIL'})")
    print(f"Max |cos_host - cos_dev|:  {max_cos_diff:.6f}  (< 0.02 -> {'PASS' if max_cos_diff < 0.02 else 'FAIL'})")
    print(f"Stage-1 recall owner:      {stage1_recall_owner:.2f}  (thr={kws_thr})")
    print(f"Stage-1 recall TTS:        {stage1_recall_tts:.2f}  (thr={kws_thr})")
    print(f"Stage-2 sep owner:         {stage2_sep_owner:.2f}  (cos >= {vp_thr})")
    print(f"Stage-2 sep TTS:           {stage2_sep_tts:.2f}  (cos < {vp_thr})")

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return 0 if parity_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

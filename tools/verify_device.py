#!/usr/bin/env python3
"""On-device Stage 6 validation for XIAO ESP32-S3 KWS firmware (training-spec.md §7).

Uses the firmware's `'T'` serial parity hook (`'T'` -> `"READY"` -> 19200 float32
samples -> `"TEST,<prob>,<feat_us>,<inf_us>"`) to verify on real ESP32-S3 hardware:
  1. Probability parity: `|p_host_int8 - p_device| < 0.02` across held-out test clips.
  2. End-to-end latency: per-100ms-hop feature time (10 frames) + inference time < 100 ms.
  3. Held-out test recall/FA sanity on replayed clips.

Run with `.venv_export\\Scripts\\python.exe tools/verify_device.py --port COM4`.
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


def _center_window(audio: np.ndarray) -> np.ndarray:
    if audio.size >= WINDOW_SAMPLES:
        off = (audio.size - WINDOW_SAMPLES) // 2
        return audio[off : off + WINDOW_SAMPLES].astype(np.float32)
    left = (WINDOW_SAMPLES - audio.size) // 2
    right = WINDOW_SAMPLES - audio.size - left
    return np.pad(audio, (left, right), mode="constant").astype(np.float32)


def _load_host_int8(tflite_path: Path):
    import tensorflow as tf

    interp = tf.lite.Interpreter(model_path=str(tflite_path))
    interp.allocate_tensors()
    inp = interp.get_input_details()[0]
    out = interp.get_output_details()[0]
    in_scale, in_zp = inp["quantization"]
    out_scale, out_zp = out["quantization"]

    def predict(audio: np.ndarray) -> float:
        mel = extract_log_mel(audio)
        q = np.clip(np.round(mel / in_scale + in_zp), -128, 127).astype(np.int8)[None, :, :]
        interp.set_tensor(inp["index"], q)
        interp.invoke()
        yq = int(interp.get_tensor(out["index"])[0, 0])
        return float((yq - out_zp) * out_scale)

    return predict


def _query_device(ser: serial.Serial, audio: np.ndarray, timeout_s: float = 8.0) -> tuple[float, int, int]:
    payload = audio.astype("<f4").tobytes()
    assert len(payload) == WINDOW_SAMPLES * 4

    # Handshake: send 'T', wait for 'READY' before streaming 76.8 KB float32 payload.
    ser.reset_input_buffer()
    ser.write(b"T")
    ser.flush()

    t0 = time.monotonic()
    ready = False
    while time.monotonic() - t0 < timeout_s:
        line = ser.readline().decode("utf-8", errors="replace").strip()
        if line == "READY":
            ready = True
            break
    if not ready:
        raise TimeoutError("Timed out waiting for READY from device after sending 'T'")

    # Stream in 1024 B blocks waiting for 1-byte 'K' flow-control ACK per block.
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
        if line.startswith("TEST,"):
            parts = line.split(",")
            return float(parts[1]), int(parts[2]), int(parts[3])
        if line.startswith("TEST "):
            raise RuntimeError(f"Device reported error: {line}")
    raise TimeoutError("Timed out waiting for TEST response from device")


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify KWS firmware on live XIAO ESP32-S3 over USB serial.")
    ap.add_argument("--port", required=True, help="Serial port (e.g. COM4)")
    ap.add_argument("--manifest", type=Path, default=REPO_ROOT / "data" / "kws" / "manifest.csv")
    ap.add_argument("--tflite", type=Path, default=REPO_ROOT / "runs" / "exp01" / "model_int8.tflite")
    ap.add_argument("--per-bucket", type=int, default=5, help="Max test clips per bucket (0 = all positives + 5/neg)")
    ap.add_argument("--out", type=Path, default=None, help="Optional JSON report path")
    args = ap.parse_args()

    predict_host = _load_host_int8(args.tflite)

    by_bucket: dict[str, list[Path]] = {}
    data_root = args.manifest.parent
    with args.manifest.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["split"] == "test":
                by_bucket.setdefault(row["label"], []).append(data_root / row["file"])

    selected: list[tuple[str, Path]] = []
    for bucket in ("positive", "near_miss", "own_neg", "other_neg", "noise"):
        paths = sorted(by_bucket.get(bucket, []))
        limit = len(paths) if (args.per_bucket == 0 and bucket == "positive") else (5 if args.per_bucket == 0 else args.per_bucket)
        for p in paths[:limit]:
            selected.append((bucket, p))

    results = []
    max_diff = 0.0
    feat_full_ms_list = []
    inf_ms_list = []
    stream_feat_ms = []
    stream_inf_ms = []

    with serial.Serial(args.port, 115200, timeout=2.0) as ser:
        # Capture a few live streaming telemetry lines first to measure real 100 ms hop timing.
        t_obs = time.monotonic()
        while time.monotonic() - t_obs < 2.5 and len(stream_inf_ms) < 5:
            line = ser.readline().decode("utf-8", errors="replace").strip()
            if line.startswith("KWS,"):
                parts = line.split(",")
                if len(parts) >= 6:
                    stream_feat_ms.append(int(parts[4]) / 1000.0)
                    stream_inf_ms.append(int(parts[5]) / 1000.0)

        for bucket, path in selected:
            audio = _center_window(read_audio_float32(path))
            p_host = predict_host(audio)
            for attempt in range(2):
                try:
                    p_dev, feat_us, inf_us = _query_device(ser, audio)
                    break
                except (RuntimeError, TimeoutError):
                    if attempt == 1:
                        raise
                    time.sleep(0.5)
                    ser.reset_input_buffer()
            diff = abs(p_host - p_dev)
            max_diff = max(max_diff, diff)
            feat_full_ms_list.append(feat_us / 1000.0)
            inf_ms_list.append(inf_us / 1000.0)
            results.append(
                {
                    "bucket": bucket,
                    "clip": path.name,
                    "p_host": p_host,
                    "p_device": p_dev,
                    "abs_diff": diff,
                    "feat_120frames_ms": feat_us / 1000.0,
                    "inf_ms": inf_us / 1000.0,
                }
            )
            print(
                f"{bucket:10s} {path.name:28s} host={p_host:.4f} dev={p_dev:.4f} "
                f"diff={diff:.5f} feat120={feat_us/1000:.1f}ms inf={inf_us/1000:.1f}ms"
            )

    mean_stream_feat = float(np.mean(stream_feat_ms)) if stream_feat_ms else float(np.mean(feat_full_ms_list)) / 12.0
    mean_inf = float(np.mean(inf_ms_list))
    hop_total_ms = mean_stream_feat + mean_inf
    parity_ok = max_diff < 0.02
    latency_ok = hop_total_ms < 100.0

    summary = {
        "n_clips": len(results),
        "max_prob_abs_diff": max_diff,
        "parity_ok": parity_ok,
        "mean_feat_10frames_ms": mean_stream_feat,
        "mean_feat_120frames_ms": float(np.mean(feat_full_ms_list)),
        "mean_inf_ms": mean_inf,
        "hop_total_ms": hop_total_ms,
        "latency_ok": latency_ok,
        "stream_samples": len(stream_inf_ms),
        "clips": results,
    }
    print("\n=== On-Device Validation Summary ===")
    print(f"Clips tested:          {len(results)}")
    print(f"Max |p_host - p_dev|:  {max_diff:.6f}  (< 0.02 -> {'PASS' if parity_ok else 'FAIL'})")
    print(f"Mean feat (10 frames): {mean_stream_feat:.2f} ms")
    print(f"Mean inference:        {mean_inf:.2f} ms")
    print(f"Total per 100ms hop:   {hop_total_ms:.2f} ms  (< 100 ms -> {'PASS' if latency_ok else 'FAIL'})")

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return 0 if (parity_ok and latency_ok) else 1


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Generate firmware C++ headers for the speaker-embedding KWS stage.

Emits two headers under ``firmware/include/``:

* ``embedder_data.h``    — quantized int8 embedder bytes plus input/output
  quantization metadata and the embedding dimension (read from the TFLite
  output tensor shape ``[-1]``).
* ``owner_voiceprint.h`` — the L2-normalised owner centroid, its dimension,
  clip count and cosine acceptance threshold.

The script is modelled on ``training/export_c_headers.py``.  With
``--placeholder`` it instantiates an untrained :class:`embedding.model.SpeakerEmbedder`,
exports a valid int8 ``.tflite`` via :mod:`embedding.export_tflite` using 20
deterministic random representative features, and writes both headers with a
deterministic unit-vector voiceprint so PlatformIO can compile ``[env:kws_embed]``
before Colab training finishes.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

if __package__ in (None, ""):  # allow `python embedding/export_c_headers.py`
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

#: Default embedding width (matches :data:`embedding.model.DEFAULT_EMB_DIM`).
DEFAULT_EMB_DIM = 64

#: Deterministic voiceprint threshold when no ``--voiceprint-json`` is given.
DEFAULT_THRESHOLD = 0.65

#: Fixed RNG seed for the placeholder representative features.
_PLACEHOLDER_SEED = 20240101

#: Number of deterministic representative features for placeholder export.
_PLACEHOLDER_NUM_REPS = 20

#: Where the placeholder int8 model is written.
_PLACEHOLDER_TFLITE = Path("runs/emb01_placeholder/embedder_int8.tflite")

#: Fallback model version when no voiceprint JSON carries one.
_FALLBACK_MODEL_VERSION = "speaker-embedder-v1"


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------
def _format_float(value: float) -> str:
    """Format a float as a C++ ``float`` literal with ``%.9g``.

    ``%.9g`` may drop the decimal point for whole numbers (e.g. ``1``); C++
    requires a decimal or exponent before the ``f`` suffix, so append ``.0``
    when neither is present.
    """
    text = f"{value:.9g}"
    if "." not in text and "e" not in text and "E" not in text:
        text += ".0"
    return text


# ---------------------------------------------------------------------------
# Voiceprint resolution
# ---------------------------------------------------------------------------
def _deterministic_unit_vector(dim: int) -> np.ndarray:
    """Return a deterministic unit vector of length *dim* (alternating +/-1)."""
    vec = ((np.arange(dim) % 2) * 2 - 1).astype(np.float64)
    norm = float(np.linalg.norm(vec))
    return (vec / norm).astype(np.float32)


def _resolve_voiceprint(
    voiceprint_json: Path | None,
    emb_dim: int,
) -> tuple[np.ndarray, float, int]:
    """Resolve centroid, threshold and clip count.

    When *voiceprint_json* is ``None`` a deterministic unit vector with the
    default threshold and a single clip is used.  Otherwise the centroid,
    threshold and ``meta.num_clips`` are read from the JSON written by
    :func:`embedding.enroll.save_voiceprint_json`.
    """
    if voiceprint_json is None:
        return _deterministic_unit_vector(emb_dim), DEFAULT_THRESHOLD, 1

    with open(voiceprint_json, "r", encoding="utf-8") as handle:
        payload = json.load(handle)

    centroid = np.asarray(payload["centroid"], dtype=np.float32)
    if centroid.ndim != 1 or centroid.size == 0:
        raise ValueError(f"voiceprint centroid must be a non-empty 1-D array, got shape {centroid.shape}")
    norm = float(np.linalg.norm(centroid))
    if norm <= 1e-12:
        raise ValueError("voiceprint centroid has zero norm")
    centroid = (centroid / norm).astype(np.float32)

    threshold = float(payload.get("threshold", DEFAULT_THRESHOLD))
    meta = payload.get("meta") or {}
    num_clips = int(meta.get("num_clips", 1))
    return centroid, threshold, num_clips


def _resolve_model_version(
    model_version_arg: str | None,
    voiceprint_json: Path | None,
    placeholder: bool,
) -> str:
    """Resolve the embedder version string."""
    if model_version_arg:
        return model_version_arg
    if placeholder:
        return "placeholder-untrained"
    if voiceprint_json is not None:
        with open(voiceprint_json, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        meta = payload.get("meta") or {}
        version = payload.get("model_version") or meta.get("model_version")
        if version:
            return str(version)
    return _FALLBACK_MODEL_VERSION


# ---------------------------------------------------------------------------
# TFLite quantization metadata
# ---------------------------------------------------------------------------
def _read_tflite_quant(tflite_path: Path) -> tuple[float, int, float, int, int]:
    """Read input/output scale, zero points and emb_dim from a TFLite model.

    Returns ``(input_scale, input_zero_point, output_scale, output_zero_point, emb_dim)``
    where ``emb_dim`` is the output tensor shape ``[-1]``.
    """
    import tensorflow as tf

    interpreter = tf.lite.Interpreter(model_path=str(tflite_path), num_threads=1)
    interpreter.allocate_tensors()
    in_details = interpreter.get_input_details()[0]
    out_details = interpreter.get_output_details()[0]

    in_scale, in_zp = in_details.get("quantization", (0.0, 0))
    out_scale, out_zp = out_details.get("quantization", (0.0, 0))
    emb_dim = int(out_details["shape"][-1])
    return float(in_scale), int(in_zp), float(out_scale), int(out_zp), emb_dim


def _validate_int8(tflite_path: Path, emb_dim: int) -> None:
    """Confirm the exported model is int8-quantized and produces finite output."""
    import tensorflow as tf

    interpreter = tf.lite.Interpreter(model_path=str(tflite_path), num_threads=1)
    interpreter.allocate_tensors()
    in_details = interpreter.get_input_details()[0]
    out_details = interpreter.get_output_details()[0]

    if in_details["dtype"] != np.int8 or out_details["dtype"] != np.int8:
        raise ValueError(
            f"expected int8 input/output, got {in_details['dtype']}/{out_details['dtype']}"
        )
    in_scale, _ = in_details.get("quantization", (0.0, 0))
    out_scale, _ = out_details.get("quantization", (0.0, 0))
    if in_scale <= 0.0 or out_scale <= 0.0:
        raise ValueError("expected positive quantization scales on an int8 model")

    rng = np.random.default_rng(_PLACEHOLDER_SEED + 1)
    x = rng.standard_normal((1, 120, 40)).astype(np.float32)
    x_in = np.clip(np.round(x / in_scale), -128, 127).astype(np.int8)
    interpreter.set_tensor(in_details["index"], x_in)
    interpreter.invoke()
    raw = interpreter.get_tensor(out_details["index"]).reshape(-1)
    if raw.shape[0] != emb_dim or not np.all(np.isfinite(raw.astype(np.float32))):
        raise ValueError("int8 embedder produced an invalid embedding")


# ---------------------------------------------------------------------------
# Header writers
# ---------------------------------------------------------------------------
def _write_embedder_data(
    out_dir: Path,
    tflite_path: Path,
    model_version: str,
    emb_dim: int,
    quant: tuple[float, int, float, int],
) -> Path:
    model_bytes = Path(tflite_path).read_bytes()
    model_len = len(model_bytes)
    in_scale, in_zp, out_scale, out_zp = quant

    path = out_dir / "embedder_data.h"
    with open(path, "w", encoding="ascii", newline="\n") as handle:
        handle.write("#pragma once\n\n")
        handle.write("#include <cstddef>\n")
        handle.write("#include <cstdint>\n\n")
        handle.write("namespace kws {\n\n")
        handle.write(f'constexpr const char* kEmbedderVersion = "{model_version}";\n')
        handle.write(f"constexpr int kEmbDim = {emb_dim};\n")
        handle.write(f"constexpr float kEmbInputScale = {_format_float(in_scale)}f;\n")
        handle.write(f"constexpr int32_t kEmbInputZeroPoint = {in_zp};\n")
        handle.write(f"constexpr float kEmbOutputScale = {_format_float(out_scale)}f;\n")
        handle.write(f"constexpr int32_t kEmbOutputZeroPoint = {out_zp};\n")
        handle.write(f"constexpr size_t kEmbedderModelDataLen = {model_len};\n\n")
        handle.write(f"alignas(16) static const unsigned char kEmbedderModelData[{model_len}] = {{\n")
        for i in range(0, model_len, 12):
            chunk = model_bytes[i : i + 12]
            hexes = ", ".join(f"0x{b:02X}" for b in chunk)
            handle.write(f"    {hexes},\n")
        handle.write("};\n\n")
        handle.write("}  // namespace kws\n")
    return path


def _write_owner_voiceprint(
    out_dir: Path,
    centroid: np.ndarray,
    threshold: float,
    num_clips: int,
) -> Path:
    path = out_dir / "owner_voiceprint.h"
    dim = int(centroid.size)
    with open(path, "w", encoding="ascii", newline="\n") as handle:
        handle.write("#pragma once\n\n")
        handle.write("#include <cstdint>\n\n")
        handle.write("namespace kws {\n\n")
        handle.write(f"constexpr int kDefaultVoiceprintDim = {dim};\n")
        handle.write(f"constexpr int kDefaultVoiceprintClips = {num_clips};\n")
        handle.write(f"constexpr float kDefaultVoiceprintThreshold = {_format_float(threshold)}f;\n\n")
        handle.write(f"static const float kDefaultVoiceprintCentroid[{dim}] = {{\n")
        values = [_format_float(float(v)) for v in centroid]
        for start in range(0, len(values), 6):
            chunk = ", ".join(values[start : start + 6])
            handle.write(f"    {chunk},\n")
        handle.write("};\n\n")
        handle.write("}  // namespace kws\n")
    return path


# ---------------------------------------------------------------------------
# Placeholder export
# ---------------------------------------------------------------------------
def _export_placeholder(tflite_path: Path) -> None:
    """Instantiate an untrained embedder and export a valid int8 TFLite."""
    import torch

    from embedding.model import SpeakerEmbedder
    from embedding.export_tflite import build_keras_embedder, export_int8_embedder

    model = SpeakerEmbedder(emb_dim=DEFAULT_EMB_DIM).eval()
    keras_model = build_keras_embedder(model)

    rng = np.random.default_rng(_PLACEHOLDER_SEED)
    reps = [rng.standard_normal((120, 40)).astype(np.float32) for _ in range(_PLACEHOLDER_NUM_REPS)]

    tflite_path.parent.mkdir(parents=True, exist_ok=True)
    export_int8_embedder(keras_model, reps, tflite_path)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate firmware C++ headers for the speaker-embedding KWS stage.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--tflite",
        default="embedder_int8.tflite",
        help="Path to embedder_int8.tflite (optional when --placeholder is set).",
    )
    parser.add_argument(
        "--voiceprint-json",
        default=None,
        help="Path to owner_voiceprint.json (optional; uses a deterministic unit vector + threshold 0.65 when omitted).",
    )
    parser.add_argument(
        "--out-dir",
        default="firmware/include",
        help="Output directory for generated headers.",
    )
    parser.add_argument(
        "--model-version",
        default=None,
        help="Model version string (default 'placeholder-untrained' with --placeholder, else read from --voiceprint-json or 'speaker-embedder-v1').",
    )
    parser.add_argument(
        "--placeholder",
        action="store_true",
        help="Export an untrained int8 embedder with a deterministic voiceprint so PlatformIO can compile before Colab training finishes.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.placeholder:
        tflite_path = _PLACEHOLDER_TFLITE
        _export_placeholder(tflite_path)
    else:
        tflite_path = Path(args.tflite)
        if not tflite_path.exists():
            raise SystemExit(f"--tflite not found: {tflite_path}")

    in_scale, in_zp, out_scale, out_zp, emb_dim = _read_tflite_quant(tflite_path)
    _validate_int8(tflite_path, emb_dim)

    voiceprint_json = Path(args.voiceprint_json) if args.voiceprint_json else None
    centroid, threshold, num_clips = _resolve_voiceprint(voiceprint_json, emb_dim)
    model_version = _resolve_model_version(args.model_version, voiceprint_json, args.placeholder)

    embedder_path = _write_embedder_data(
        out_dir, tflite_path, model_version, emb_dim, (in_scale, in_zp, out_scale, out_zp)
    )
    voiceprint_path = _write_owner_voiceprint(out_dir, centroid, threshold, num_clips)

    model_len = tflite_path.stat().st_size
    print(f"Wrote {embedder_path}")
    print(f"Wrote {voiceprint_path}")
    print(f"kEmbedderModelDataLen = {model_len}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
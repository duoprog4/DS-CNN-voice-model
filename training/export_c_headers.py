#!/usr/bin/env python3
"""Generate firmware C++ headers from verified Stage 4 artifacts.

Emits three headers under ``firmware/include/``:

* ``mel_filterbank.h`` — mel filterbank lookup table (via
  ``training.features.save_filterbank_table``).
* ``dsp_config.h``      — sample rate, STFT geometry, log-mel bounds, and
  the exact biquad coefficients for the causal high-pass filter.
* ``model_data.h``      — quantized TFLite model bytes plus trigger/quant
  metadata sourced from ``export_metrics.json`` (and optionally
  ``metrics.json`` for version/manifest provenance).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from training.features import save_filterbank_table
from tools.segment_utterances import _hp2_biquad_coeffs


def _format_float(value: float) -> str:
    """Format a float for a C++ ``float`` literal with ``%.9g``.

    ``%.9g`` may drop the decimal point for whole numbers (e.g. ``1``);
    C++ requires a decimal or exponent before the ``f`` suffix, so we
    append ``.0`` when neither is present.
    """
    text = f"{value:.9g}"
    if "." not in text and "e" not in text and "E" not in text:
        text += ".0"
    return text


def _write_mel_filterbank(out_dir: Path) -> Path:
    path = out_dir / "mel_filterbank.h"
    save_filterbank_table(path)
    return path


def _write_dsp_config(out_dir: Path, highpass_hz: float, gain: float) -> Path:
    b0, b1, b2, a1, a2 = _hp2_biquad_coeffs(highpass_hz, 16000)
    path = out_dir / "dsp_config.h"
    with open(path, "w", encoding="ascii", newline="\n") as handle:
        handle.write("#pragma once\n\n")
        handle.write("#include <cstdint>\n\n")
        handle.write("namespace kws {\n\n")
        handle.write("constexpr int kSampleRate = 16000;\n")
        handle.write("constexpr int kWindowSamples = 19200;\n")
        handle.write("constexpr int kWinLength = 400;\n")
        handle.write("constexpr int kHopLength = 160;\n")
        handle.write("constexpr int kNumFrames = 120;\n")
        handle.write("constexpr int kNumMels = 40;\n")
        handle.write("constexpr int kNumFftBins = 201;\n")
        handle.write("constexpr float kDbFloor = -100.0f;\n")
        handle.write("constexpr float kDbCeil = 0.0f;\n")
        handle.write("constexpr float kAmin = 1e-10f;\n")
        handle.write(f"constexpr float kHpfCutoffHz = {_format_float(highpass_hz)}f;\n")
        handle.write(f"constexpr float kPdmGain = {_format_float(gain)}f;\n")
        handle.write(f"constexpr float kHpfB0 = {_format_float(b0)}f;\n")
        handle.write(f"constexpr float kHpfB1 = {_format_float(b1)}f;\n")
        handle.write(f"constexpr float kHpfB2 = {_format_float(b2)}f;\n")
        handle.write(f"constexpr float kHpfA1 = {_format_float(a1)}f;\n")
        handle.write(f"constexpr float kHpfA2 = {_format_float(a2)}f;\n")
        handle.write("\n}  // namespace kws\n")
    return path


def _write_model_data(
    out_dir: Path,
    tflite_path: Path,
    export_metrics: dict,
    train_metrics: dict | None,
) -> Path:
    model_bytes = Path(tflite_path).read_bytes()
    model_len = len(model_bytes)

    quant = export_metrics.get("int8_quant", {})
    threshold = export_metrics.get(
        "val_int8_tuned_threshold", export_metrics.get("threshold", 0.0)
    )
    input_scale = float(quant.get("input_scale", 0.0))
    input_zero_point = int(quant.get("input_zero_point", 0))
    output_scale = float(quant.get("output_scale", 0.0))
    output_zero_point = int(quant.get("output_zero_point", 0))

    model_version = ""
    manifest_sha256 = ""
    if train_metrics:
        model_version = str(train_metrics.get("model_version", ""))
        manifest_sha256 = str(train_metrics.get("manifest_sha256", ""))

    path = out_dir / "model_data.h"
    with open(path, "w", encoding="ascii", newline="\n") as handle:
        handle.write("#pragma once\n\n")
        handle.write("#include <cstddef>\n")
        handle.write("#include <cstdint>\n\n")
        handle.write("namespace kws {\n\n")
        handle.write(f'constexpr const char* kModelVersion = "{model_version}";\n')
        handle.write(f'constexpr const char* kManifestSha256 = "{manifest_sha256}";\n')
        handle.write(f"constexpr float kTriggerThreshold = {_format_float(threshold)}f;\n")
        handle.write("constexpr int kTriggerMinHits = 2;\n")
        handle.write("constexpr int kTriggerWindowSize = 3;\n")
        handle.write(f"constexpr float kInputScale = {_format_float(input_scale)}f;\n")
        handle.write(f"constexpr int32_t kInputZeroPoint = {input_zero_point};\n")
        handle.write(f"constexpr float kOutputScale = {_format_float(output_scale)}f;\n")
        handle.write(f"constexpr int32_t kOutputZeroPoint = {output_zero_point};\n")
        handle.write(f"constexpr size_t kModelDataLen = {model_len};\n\n")
        handle.write(f"alignas(16) static const unsigned char kModelData[{model_len}] = {{\n")
        for i in range(0, model_len, 12):
            chunk = model_bytes[i : i + 12]
            hexes = ", ".join(f"0x{b:02X}" for b in chunk)
            handle.write(f"    {hexes},\n")
        handle.write("};\n\n")
        handle.write("}  // namespace kws\n")
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate firmware C++ headers from Stage 4 artifacts."
    )
    parser.add_argument(
        "--tflite",
        default="runs/exp01/model_int8.tflite",
        help="Path to the quantized TFLite model (default: runs/exp01/model_int8.tflite).",
    )
    parser.add_argument(
        "--export-metrics",
        default="runs/exp01/export_metrics.json",
        help="Path to export metrics JSON (default: runs/exp01/export_metrics.json).",
    )
    parser.add_argument(
        "--train-metrics",
        default="runs/exp01/metrics.json",
        help="Path to training metrics JSON (default: runs/exp01/metrics.json).",
    )
    parser.add_argument(
        "--out-dir",
        default="firmware/include",
        help="Output directory for generated headers (default: firmware/include).",
    )
    parser.add_argument(
        "--highpass-hz",
        type=float,
        default=120.0,
        help="High-pass cutoff frequency in Hz (default: 120.0).",
    )
    parser.add_argument(
        "--gain",
        type=float,
        default=4.0,
        help="Fixed linear gain applied after the high-pass filter (default: 4.0).",
    )
    args = parser.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    mel_path = _write_mel_filterbank(out_dir)
    dsp_path = _write_dsp_config(out_dir, args.highpass_hz, args.gain)

    export_metrics_path = Path(args.export_metrics)
    with open(export_metrics_path, "r", encoding="utf-8") as handle:
        export_metrics = json.load(handle)

    train_metrics = None
    train_metrics_path = Path(args.train_metrics)
    if train_metrics_path.exists():
        with open(train_metrics_path, "r", encoding="utf-8") as handle:
            train_metrics = json.load(handle)

    model_path = _write_model_data(out_dir, Path(args.tflite), export_metrics, train_metrics)

    print(f"Wrote {mel_path}")
    print(f"Wrote {dsp_path}")
    print(f"Wrote {model_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
"""Export the trained DSCNN to TFLite (fp32 + int8) and verify parity.

Pure NumPy/PyTorch helpers (``fold_conv_bn``, layout converters,
``permute_fc1_nchw_to_nhwc``) are importable without TensorFlow installed.
TensorFlow/Keras is imported lazily inside the builder and export functions.

The evaluation helpers reuse the fixed-grid window and stream machinery from
``training.train`` and ``training.evaluate`` so the exported models are scored
exactly like the PyTorch checkpoint.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch

if __package__ in (None, ""):  # allow `python training/export_tflite.py`
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from training.dataset import (
    NEGATIVE_BUCKETS,
    POSITIVE_BUCKET,
    load_manifest,
    read_audio_float32,
)
from training.evaluate import compute_window_metrics, evaluate_stream
from training.features import WINDOW_SAMPLES, extract_log_mel
from training.model import DSCNN
from training.train import (
    STREAM_GAP_S,
    _build_eval_data,
    _build_stream_audio,
    _center_window,
    _clip_prob_slices,
    _predict_features,
    _roc_auc,
)

#: Buckets used to stratify the int8 representative dataset.
REP_BUCKETS = ("positive", "near_miss", "own_neg", "other_neg", "noise")

#: Quantization acceptance gate (spec section 4.1).
INT8_MAX_BYTES = 100 * 1024
FP32_PARITY_TOL = 1e-4


# ---------------------------------------------------------------------------
# Pure NumPy helpers (no TensorFlow required)
# ---------------------------------------------------------------------------
def fold_conv_bn(
    conv_weight: np.ndarray,
    gamma: np.ndarray,
    beta: np.ndarray,
    running_mean: np.ndarray,
    running_var: np.ndarray,
    eps: float = 1e-5,
) -> tuple[np.ndarray, np.ndarray]:
    """Fold a BatchNorm layer into the preceding Conv2D weight and bias."""
    scale = gamma.astype(np.float64) / np.sqrt(
        running_var.astype(np.float64) + eps
    )
    w = (conv_weight.astype(np.float64) * scale[:, None, None, None]).astype(
        np.float32
    )
    b = (beta.astype(np.float64) - running_mean.astype(np.float64) * scale).astype(
        np.float32
    )
    return w, b


def nchw_to_nhwc_conv(w: np.ndarray) -> np.ndarray:
    """``[C_out, C_in, kH, kW] -> [kH, kW, C_in, C_out]`` for a regular Conv2D."""
    return np.transpose(w, (2, 3, 1, 0)).astype(np.float32)


def nchw_to_nhwc_depthwise(w: np.ndarray) -> np.ndarray:
    """``[C_in, 1, kH, kW] -> [kH, kW, C_in, 1]`` for a depthwise Conv2D."""
    return np.transpose(w, (2, 3, 0, 1)).astype(np.float32)


def permute_fc1_nchw_to_nhwc(
    w: np.ndarray, channels: int = 64, temporal_slots: int = 4
) -> np.ndarray:
    """Reorder the fc1 weight from PyTorch ``(C, T)`` to Keras ``(T, C)``.

    PyTorch ``Linear(channels * temporal_slots, out_dim)`` stores its weight as
    ``(out_dim, channels * temporal_slots)`` in ``(C, T)`` order, while a Keras
    ``Flatten()`` over an NHWC tensor produces ``(T, C)`` order.
    """
    out_dim = w.shape[0]
    return (
        np.transpose(w.reshape(out_dim, channels, temporal_slots), (2, 1, 0))
        .reshape(temporal_slots * channels, out_dim)
        .astype(np.float32)
    )


# ---------------------------------------------------------------------------
# TensorFlow / Keras builder (lazy import)
# ---------------------------------------------------------------------------
def build_keras_dscnn(pt_model: DSCNN) -> Any:
    """Build a Keras graph mirroring ``pt_model`` and load folded weights."""
    import tensorflow as tf

    inp = tf.keras.Input(shape=(120, 40), batch_size=1, dtype="float32", name="log_mel")
    x = tf.keras.layers.Reshape((120, 40, 1), name="add_channel")(inp)

    # Stem: Conv2D(16, 3x3) + BN + ReLU + MaxPool 2x2.
    stem_conv = tf.keras.layers.Conv2D(
        16, (3, 3), padding="same", activation="relu", use_bias=True, name="stem_conv"
    )
    x = stem_conv(x)
    stem_pool = tf.keras.layers.MaxPooling2D(
        (2, 2), strides=(2, 2), padding="valid", name="stem_pool"
    )
    x = stem_pool(x)

    # Depthwise-separable blocks: 32, 48, 64 channels.
    block_layers: dict[str, list[Any]] = {}
    for i, out_ch in enumerate((32, 48, 64)):
        dw = tf.keras.layers.DepthwiseConv2D(
            (3, 3), padding="same", activation="relu", use_bias=True, name=f"block{i}_dw"
        )
        pw = tf.keras.layers.Conv2D(
            out_ch, (1, 1), padding="valid", activation="relu", use_bias=True, name=f"block{i}_pw"
        )
        pool = tf.keras.layers.MaxPooling2D(
            (2, 2), strides=(2, 2), padding="valid", name=f"block{i}_pool"
        )
        x = dw(x)
        x = pw(x)
        x = pool(x)
        block_layers[f"block{i}"] = [dw, pw, pool]

    # Temporal pool: AvgPool (3, 2) stride (2, 2) padding same -> 4 slots.
    temporal_pool = tf.keras.layers.AveragePooling2D(
        pool_size=(3, 2), strides=(2, 2), padding="same", name="temporal_pool"
    )
    x = temporal_pool(x)

    # Head: Flatten -> Dense(64, relu) -> Dense(1, sigmoid).
    flatten = tf.keras.layers.Flatten(name="flatten")
    fc1 = tf.keras.layers.Dense(64, activation="relu", name="fc1")
    prob = tf.keras.layers.Dense(1, activation="sigmoid", name="prob")
    x = flatten(x)
    x = fc1(x)
    x = prob(x)

    keras_model = tf.keras.Model(inputs=inp, outputs=x, name="dscnn")

    # Fold stem BN into stem conv.
    stem_conv.set_weights(
        [
            nchw_to_nhwc_conv(
                fold_conv_bn(
                    pt_model.stem.conv.weight.detach().numpy(),
                    pt_model.stem.bn.weight.detach().numpy(),
                    pt_model.stem.bn.bias.detach().numpy(),
                    pt_model.stem.bn.running_mean.detach().numpy(),
                    pt_model.stem.bn.running_var.detach().numpy(),
                )[0]
            ),
            fold_conv_bn(
                pt_model.stem.conv.weight.detach().numpy(),
                pt_model.stem.bn.weight.detach().numpy(),
                pt_model.stem.bn.bias.detach().numpy(),
                pt_model.stem.bn.running_mean.detach().numpy(),
                pt_model.stem.bn.running_var.detach().numpy(),
            )[1],
        ]
    )

    # Fold BN into each depthwise/pointwise block.
    for i in range(len(pt_model.blocks)):
        block = pt_model.blocks[i]
        dw_w, dw_b = fold_conv_bn(
            block.depthwise.weight.detach().numpy(),
            block.bn1.weight.detach().numpy(),
            block.bn1.bias.detach().numpy(),
            block.bn1.running_mean.detach().numpy(),
            block.bn1.running_var.detach().numpy(),
        )
        pw_w, pw_b = fold_conv_bn(
            block.pointwise.weight.detach().numpy(),
            block.bn2.weight.detach().numpy(),
            block.bn2.bias.detach().numpy(),
            block.bn2.running_mean.detach().numpy(),
            block.bn2.running_var.detach().numpy(),
        )
        block_layers[f"block{i}"][0].set_weights(
            [nchw_to_nhwc_depthwise(dw_w), dw_b]
        )
        block_layers[f"block{i}"][1].set_weights(
            [nchw_to_nhwc_conv(pw_w), pw_b]
        )

    # Classifier head: fc1 (permuted), fc2 (transposed).
    fc1.set_weights(
        [
            permute_fc1_nchw_to_nhwc(
                pt_model.classifier[1].weight.detach().numpy(),
                channels=pt_model.channels[-1],
                temporal_slots=4,
            ),
            pt_model.classifier[1].bias.detach().numpy().astype(np.float32),
        ]
    )
    fc2_w = pt_model.classifier[4].weight.detach().numpy()
    fc2_b = pt_model.classifier[4].bias.detach().numpy()
    prob.set_weights([fc2_w.T.astype(np.float32), fc2_b.astype(np.float32)])

    return keras_model


# ---------------------------------------------------------------------------
# Representative dataset for int8 quantization
# ---------------------------------------------------------------------------
def _random_crop(audio: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Random 1.2 s crop, or the centre window when the clip is short."""
    x = np.asarray(audio, dtype=np.float32).reshape(-1)
    if x.size > WINDOW_SAMPLES:
        start = int(rng.integers(0, x.size - WINDOW_SAMPLES + 1))
        return x[start : start + WINDOW_SAMPLES]
    return _center_window(x)


def build_representative_features(
    train_rows: Sequence[dict[str, Any]],
    rep_count: int = 300,
    seed: int = 42,
) -> list[np.ndarray]:
    """Stratified representative features across the five buckets."""
    rng = np.random.default_rng(seed)
    quotas = {bucket: rep_count // len(REP_BUCKETS) for bucket in REP_BUCKETS}
    remainder = rep_count - sum(quotas.values())

    # Distribute the remainder to the buckets with the most training rows.
    bucket_rows = {
        bucket: [r for r in train_rows if str(r["label"]) == bucket]
        for bucket in REP_BUCKETS
    }
    if remainder > 0:
        for bucket in sorted(REP_BUCKETS, key=lambda b: -len(bucket_rows[b]))[:remainder]:
            quotas[bucket] += 1

    features: list[np.ndarray] = []
    for bucket in REP_BUCKETS:
        rows = bucket_rows[bucket]
        if not rows:
            continue
        take = min(quotas[bucket], len(rows))
        chosen = rng.choice(len(rows), size=take, replace=False)
        for idx in chosen:
            audio = read_audio_float32(rows[int(idx)]["path"])
            if bucket in (POSITIVE_BUCKET, "near_miss"):
                win = _center_window(audio)
            else:
                win = _random_crop(audio, rng)
            features.append(extract_log_mel(win)[np.newaxis, ...].astype(np.float32))
    return features


# ---------------------------------------------------------------------------
# TFLite export helpers (lazy import)
# ---------------------------------------------------------------------------
def export_fp32_tflite(keras_model: Any, out_path: Path) -> bytes:
    """Convert the Keras model to a plain fp32 TFLite file."""
    import tensorflow as tf

    converter = tf.lite.TFLiteConverter.from_keras_model(keras_model)
    tflite_bytes = converter.convert()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(tflite_bytes)
    return tflite_bytes


def export_int8_tflite(
    keras_model: Any, rep_features: list[np.ndarray], out_path: Path
) -> bytes:
    """Full int8 quantization with a representative dataset."""
    import tensorflow as tf

    converter = tf.lite.TFLiteConverter.from_keras_model(keras_model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = lambda: ([arr] for arr in rep_features)
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    # TFLite Micro (ESP_TF / Chirale) only supports per-tensor int8 FULLY_CONNECTED;
    # TF 2.16+ defaults to per-channel dense quantization, silently corrupting fc1 on MCU.
    converter._experimental_disable_per_channel_quantization_for_dense_layers = True
    tflite_bytes = converter.convert()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(tflite_bytes)
    return tflite_bytes


# ---------------------------------------------------------------------------
# TFLite inference runner
# ---------------------------------------------------------------------------
class TFLiteRunner:
    """Run a TFLite interpreter over ``(N, 120, 40)`` float32 features."""

    def __init__(self, tflite_path: str | Path, num_threads: int = 4) -> None:
        import tensorflow as tf

        self.interpreter = tf.lite.Interpreter(
            model_path=str(tflite_path), num_threads=num_threads
        )
        self.interpreter.allocate_tensors()
        self.input_details = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()
        self.input_dtype = self.input_details[0]["dtype"]
        self.output_dtype = self.output_details[0]["dtype"]
        self.input_scale = float(self.input_details[0].get("quantization", (0.0, 0))[0])
        self.input_zero_point = int(self.input_details[0].get("quantization", (0.0, 0))[1])
        self.output_scale = float(self.output_details[0].get("quantization", (0.0, 0))[0])
        self.output_zero_point = int(self.output_details[0].get("quantization", (0.0, 0))[1])

    def predict_features(self, features: np.ndarray) -> np.ndarray:
        """Return sigmoid probabilities for ``features`` shaped ``(N, 120, 40)``."""
        features = np.asarray(features, dtype=np.float32)
        probs = np.empty(features.shape[0], dtype=np.float64)
        for i in range(features.shape[0]):
            x = features[i].reshape(1, 120, 40).astype(np.float32)
            if self.input_dtype == np.int8:
                x_in = np.clip(
                    np.round(x / self.input_scale + self.input_zero_point), -128, 127
                ).astype(np.int8)
            else:
                x_in = x
            self.interpreter.set_tensor(self.input_details[0]["index"], x_in)
            self.interpreter.invoke()
            out = self.interpreter.get_tensor(self.output_details[0]["index"])
            if self.output_dtype == np.int8:
                prob = (float(out.reshape(-1)[0]) - self.output_zero_point) * self.output_scale
            else:
                prob = float(out.reshape(-1)[0])
            probs[i] = prob
        return probs


# ---------------------------------------------------------------------------
# Evaluation helpers (reuse train.py / evaluate.py machinery)
# ---------------------------------------------------------------------------
def _extract_stream_features(
    eval_data: Any,
) -> tuple[np.ndarray, list[tuple[int, int]], dict[str, np.ndarray]]:
    """Extract fixed-grid stream features once per split so runners share them."""
    gap_samples = round(STREAM_GAP_S * 16000)
    hop_samples = eval_data.hop_samples

    def _to_feats(audio: np.ndarray) -> np.ndarray:
        if audio.size <= WINDOW_SAMPLES:
            starts = [0]
        else:
            starts = list(range(0, audio.size - WINDOW_SAMPLES + 1, hop_samples))
        if not starts:
            return np.empty((0, 120, 40), dtype=np.float16)
        return np.stack(
            [extract_log_mel(audio[s : s + WINDOW_SAMPLES]) for s in starts]
        ).astype(np.float16, copy=False)

    pos_audio, pos_spans = _build_stream_audio(eval_data.pos_rows, gap_samples)
    pos_feats = _to_feats(pos_audio)
    neg_feats: dict[str, np.ndarray] = {}
    for bucket, rows in eval_data.neg_rows.items():
        audio, _ = _build_stream_audio(rows, gap_samples)
        neg_feats[bucket] = _to_feats(audio)
    return pos_feats, pos_spans, neg_feats


def _score_window_data(
    predict_fn: Callable[[np.ndarray], np.ndarray],
    eval_data: Any,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Run ``predict_fn`` once over every window in ``eval_data``."""
    pos_scores = np.array(
        [
            float(predict_fn(clip.astype(np.float32, copy=False)).max())
            for clip in eval_data.pos_windows
            if clip.shape[0]
        ],
        dtype=np.float64,
    )
    neg_scores: dict[str, np.ndarray] = {}
    for bucket, clips in eval_data.neg_windows.items():
        non_empty = [c for c in clips if c.shape[0]]
        if non_empty:
            stacked = np.concatenate(non_empty, axis=0).astype(np.float32, copy=False)
            neg_scores[bucket] = predict_fn(stacked)
        else:
            neg_scores[bucket] = np.empty(0, dtype=np.float64)
    return pos_scores, neg_scores


def _window_metrics_from_scores(
    pos_scores: np.ndarray,
    neg_scores: dict[str, np.ndarray],
    eval_data: Any,
    target_fa: float,
    threshold: float | None = None,
) -> dict[str, Any]:
    metrics = compute_window_metrics(
        pos_scores,
        neg_scores,
        eval_data.neg_hours(),
        target_fa_per_hour=target_fa,
        threshold=threshold,
    )
    metrics["auc"] = float(_roc_auc(pos_scores, np.concatenate(list(neg_scores.values()))))
    return metrics


def _score_stream_data(
    predict_fn: Callable[[np.ndarray], np.ndarray],
    stream_feats: tuple[np.ndarray, list[tuple[int, int]], dict[str, np.ndarray]],
    hop_samples: int,
) -> tuple[list[np.ndarray], dict[str, list[np.ndarray]]]:
    pos_feats, pos_spans, neg_feats = stream_feats
    pos_probs = (
        predict_fn(pos_feats.astype(np.float32, copy=False))
        if pos_feats.shape[0]
        else np.empty(0, dtype=np.float64)
    )
    pos_clips = _clip_prob_slices(pos_probs, pos_spans, hop_samples)
    neg_clips: dict[str, list[np.ndarray]] = {}
    for bucket, feats in neg_feats.items():
        probs = (
            predict_fn(feats.astype(np.float32, copy=False))
            if feats.shape[0]
            else np.empty(0, dtype=np.float64)
        )
        neg_clips[bucket] = [probs] if probs.size else []
    return pos_clips, neg_clips


def eval_runner_window(
    predict_fn: Callable[[np.ndarray], np.ndarray],
    eval_data: Any,
    target_fa: float,
    threshold: float | None = None,
) -> dict[str, Any]:
    """Window metrics for a runner on the fixed 100 ms grid."""
    pos_scores, neg_scores = _score_window_data(predict_fn, eval_data)
    return _window_metrics_from_scores(pos_scores, neg_scores, eval_data, target_fa, threshold)


def eval_runner_stream(
    predict_fn: Callable[[np.ndarray], np.ndarray],
    eval_data: Any,
    threshold: float,
) -> dict[str, Any]:
    """Stream metrics for a runner with the device 2-of-3 latch rule."""
    stream_feats = _extract_stream_features(eval_data)
    pos_clips, neg_clips = _score_stream_data(predict_fn, stream_feats, eval_data.hop_samples)
    return evaluate_stream(pos_clips, neg_clips, threshold, hop_s=eval_data.hop_s)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export DSCNN to TFLite and verify parity.")
    parser.add_argument("--checkpoint", default="runs/exp01/best_model.pt")
    parser.add_argument("--data-root", default="data/kws")
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--rep-samples", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--target-fa-per-hour", type=float, default=1.0)
    parser.add_argument("--max-recall-drop", type=float, default=0.02)
    parser.add_argument("--hop-s", type=float, default=0.1)
    args = parser.parse_args(argv)

    ckpt_path = Path(args.checkpoint)
    out_dir = Path(args.out_dir) if args.out_dir else ckpt_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load checkpoint and PyTorch model.
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = DSCNN()
    state_dict = ckpt.get("state_dict") or ckpt["model_state_dict"]
    model.load_state_dict(state_dict)
    model.eval()
    threshold = float(ckpt["threshold"])
    device = torch.device("cpu")

    def pt_predict(features: np.ndarray) -> np.ndarray:
        return _predict_features(model, features, device, batch_size=64)

    # Build evaluation data once per split.
    rows = load_manifest(args.data_root)
    train_rows = [r for r in rows if str(r["split"]) == "train"]
    val_rows = [r for r in rows if str(r["split"]) == "val"]
    test_rows = [r for r in rows if str(r["split"]) == "test"]
    val_data = _build_eval_data(val_rows, args.hop_s)
    test_data = _build_eval_data(test_rows, args.hop_s)

    # Representative dataset + exports.
    rep_features = build_representative_features(train_rows, args.rep_samples, args.seed)
    keras_model = build_keras_dscnn(model)
    fp32_path = out_dir / "model_fp32.tflite"
    int8_path = out_dir / "model_int8.tflite"
    fp32_bytes = export_fp32_tflite(keras_model, fp32_path)
    int8_bytes = export_int8_tflite(keras_model, rep_features, int8_path)

    fp32_runner = TFLiteRunner(fp32_path)
    int8_runner = TFLiteRunner(int8_path)

    # Parity on val positives + first 200 val negative windows.
    parity_pos = np.concatenate(
        [w.reshape(-1, 120, 40) for w in val_data.pos_windows if w.shape[0]]
    ).astype(np.float32)
    parity_neg = np.concatenate(
        [
            w.reshape(-1, 120, 40)
            for bucket in val_data.neg_windows.values()
            for w in bucket
            if w.shape[0]
        ]
    )[:200].astype(np.float32)
    parity_feats = np.concatenate([parity_pos, parity_neg], axis=0)
    fp32_probs = fp32_runner.predict_features(parity_feats)
    int8_probs = int8_runner.predict_features(parity_feats)
    pt_parity_probs = pt_predict(parity_feats)
    fp32_max_abs_diff = float(np.abs(fp32_probs - pt_parity_probs).max())
    int8_max_abs_diff = float(np.abs(int8_probs - fp32_probs).max())
    int8_mean_abs_diff = float(np.abs(int8_probs - fp32_probs).mean())

    # Evaluate PyTorch, fp32, int8 on val and test (extract stream features ONCE per split!).
    print("extracting stream features ...", flush=True)
    val_stream_feats = _extract_stream_features(val_data)
    test_stream_feats = _extract_stream_features(test_data)

    print("scoring PyTorch float32 ...", flush=True)
    pt_val_w_scores = _score_window_data(pt_predict, val_data)
    pt_val_s_scores = _score_stream_data(pt_predict, val_stream_feats, val_data.hop_samples)
    pt_test_w_scores = _score_window_data(pt_predict, test_data)
    pt_test_s_scores = _score_stream_data(pt_predict, test_stream_feats, test_data.hop_samples)

    pt_val_window = _window_metrics_from_scores(*pt_val_w_scores, val_data, args.target_fa_per_hour, threshold)
    pt_val_stream = evaluate_stream(*pt_val_s_scores, threshold, hop_s=val_data.hop_s)
    pt_test_window = _window_metrics_from_scores(*pt_test_w_scores, test_data, args.target_fa_per_hour, threshold)
    pt_test_stream = evaluate_stream(*pt_test_s_scores, threshold, hop_s=test_data.hop_s)

    print("scoring TFLite float32 ...", flush=True)
    fp32_val_w_scores = _score_window_data(fp32_runner.predict_features, val_data)
    fp32_val_s_scores = _score_stream_data(fp32_runner.predict_features, val_stream_feats, val_data.hop_samples)
    fp32_test_w_scores = _score_window_data(fp32_runner.predict_features, test_data)
    fp32_test_s_scores = _score_stream_data(fp32_runner.predict_features, test_stream_feats, test_data.hop_samples)

    fp32_val_window = _window_metrics_from_scores(*fp32_val_w_scores, val_data, args.target_fa_per_hour, threshold)
    fp32_val_stream = evaluate_stream(*fp32_val_s_scores, threshold, hop_s=val_data.hop_s)
    fp32_test_window = _window_metrics_from_scores(*fp32_test_w_scores, test_data, args.target_fa_per_hour, threshold)
    fp32_test_stream = evaluate_stream(*fp32_test_s_scores, threshold, hop_s=test_data.hop_s)

    print("scoring TFLite int8 ...", flush=True)
    int8_val_w_scores = _score_window_data(int8_runner.predict_features, val_data)
    int8_val_s_scores = _score_stream_data(int8_runner.predict_features, val_stream_feats, val_data.hop_samples)
    int8_test_w_scores = _score_window_data(int8_runner.predict_features, test_data)
    int8_test_s_scores = _score_stream_data(int8_runner.predict_features, test_stream_feats, test_data.hop_samples)

    int8_val_window = _window_metrics_from_scores(*int8_val_w_scores, val_data, args.target_fa_per_hour, threshold)
    int8_val_stream = evaluate_stream(*int8_val_s_scores, threshold, hop_s=val_data.hop_s)
    int8_test_window = _window_metrics_from_scores(*int8_test_w_scores, test_data, args.target_fa_per_hour, threshold)
    int8_test_stream = evaluate_stream(*int8_test_s_scores, threshold, hop_s=test_data.hop_s)

    # Diagnostic: int8 at an int8-tuned validation threshold (reuses cached scores!).
    int8_val_tuned_window = _window_metrics_from_scores(
        *int8_val_w_scores, val_data, args.target_fa_per_hour, threshold=None
    )
    val_int8_tuned_threshold = float(int8_val_tuned_window["threshold"])
    int8_val_tuned_stream = evaluate_stream(*int8_val_s_scores, val_int8_tuned_threshold, hop_s=val_data.hop_s)
    int8_test_tuned_window = _window_metrics_from_scores(
        *int8_test_w_scores, test_data, args.target_fa_per_hour, val_int8_tuned_threshold
    )
    int8_test_tuned_stream = evaluate_stream(*int8_test_s_scores, val_int8_tuned_threshold, hop_s=test_data.hop_s)

    # Quantization gate.
    size_ok = len(int8_bytes) < INT8_MAX_BYTES
    fp32_parity_ok = fp32_max_abs_diff < FP32_PARITY_TOL
    window_recall_drop = pt_test_window["recall"] - int8_test_window["recall"]
    stream_recall_drop = pt_test_stream["recall"] - int8_test_stream["recall"]
    window_ok = (
        window_recall_drop <= args.max_recall_drop
        and int8_test_window["fa_per_hour"] <= args.target_fa_per_hour
        and int8_test_window["per_bucket_fa_counts"].get("near_miss", 0) == 0
    )
    stream_ok = (
        stream_recall_drop <= args.max_recall_drop
        and int8_test_stream["fa_per_hour"] <= args.target_fa_per_hour
        and int8_test_stream["per_bucket_fa_counts"].get("near_miss", 0) == 0
    )
    passed = size_ok and fp32_parity_ok and window_ok and stream_ok

    metrics = {
        "checkpoint": str(ckpt_path),
        "threshold": threshold,
        "val_int8_tuned_threshold": val_int8_tuned_threshold,
        "rep_samples": len(rep_features),
        "fp32_bytes": len(fp32_bytes),
        "int8_bytes": len(int8_bytes),
        "int8_quant": {
            "input_dtype": str(int8_runner.input_dtype),
            "input_scale": int8_runner.input_scale,
            "input_zero_point": int8_runner.input_zero_point,
            "output_dtype": str(int8_runner.output_dtype),
            "output_scale": int8_runner.output_scale,
            "output_zero_point": int8_runner.output_zero_point,
        },
        "parity": {
            "fp32_max_abs_diff": fp32_max_abs_diff,
            "int8_max_abs_diff": int8_max_abs_diff,
            "int8_mean_abs_diff": int8_mean_abs_diff,
        },
        "pt_val_window": pt_val_window,
        "pt_val_stream": pt_val_stream,
        "pt_test_window": pt_test_window,
        "pt_test_stream": pt_test_stream,
        "fp32_val_window": fp32_val_window,
        "fp32_val_stream": fp32_val_stream,
        "fp32_test_window": fp32_test_window,
        "fp32_test_stream": fp32_test_stream,
        "int8_val_window": int8_val_window,
        "int8_val_stream": int8_val_stream,
        "int8_test_window": int8_test_window,
        "int8_test_stream": int8_test_stream,
        "int8_val_tuned_window": int8_val_tuned_window,
        "int8_val_tuned_stream": int8_val_tuned_stream,
        "int8_test_tuned_window": int8_test_tuned_window,
        "int8_test_tuned_stream": int8_test_tuned_stream,
        "gate": {
            "size_ok": size_ok,
            "fp32_parity_ok": fp32_parity_ok,
            "window_recall_drop": window_recall_drop,
            "stream_recall_drop": stream_recall_drop,
            "window_ok": window_ok,
            "stream_ok": stream_ok,
            "passed": passed,
        },
    }
    metrics_path = out_dir / "export_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2, default=str))

    # Clean summary.
    print(f"checkpoint      : {ckpt_path}")
    print(f"threshold       : {threshold:.6f}")
    print(f"fp32 TFLite     : {fp32_path} ({len(fp32_bytes) / 1024:.1f} KiB)")
    print(f"int8 TFLite     : {int8_path} ({len(int8_bytes) / 1024:.1f} KiB)")
    print(f"parity fp32 max : {fp32_max_abs_diff:.2e}")
    print(f"parity int8 max : {int8_max_abs_diff:.2e}  mean {int8_mean_abs_diff:.2e}")
    print()
    for split, pt_w, pt_s, i8_w, i8_s in (
        ("val", pt_val_window, pt_val_stream, int8_val_window, int8_val_stream),
        ("test", pt_test_window, pt_test_stream, int8_test_window, int8_test_stream),
    ):
        print(f"  [{split}] window  pt recall {pt_w['recall']:.4f} fa/h {pt_w['fa_per_hour']:.3f}"
              f" | int8 recall {i8_w['recall']:.4f} fa/h {i8_w['fa_per_hour']:.3f}")
        print(f"  [{split}] stream  pt recall {pt_s['recall']:.4f} fa/h {pt_s['fa_per_hour']:.3f}"
              f" | int8 recall {i8_s['recall']:.4f} fa/h {i8_s['fa_per_hour']:.3f}")
    print()
    print(f"  int8 val tuned @ {val_int8_tuned_threshold:.6f}: "
          f"val_w={int8_val_tuned_window['recall']:.4f} val_s={int8_val_tuned_stream['recall']:.4f} | "
          f"test_w={int8_test_tuned_window['recall']:.4f} (fa/h={int8_test_tuned_window['fa_per_hour']:.3f}) "
          f"test_s={int8_test_tuned_stream['recall']:.4f} (fa/h={int8_test_tuned_stream['fa_per_hour']:.3f})")
    print()
    print(f"gate: size_ok={size_ok} fp32_parity_ok={fp32_parity_ok} "
          f"window_ok={window_ok} stream_ok={stream_ok} -> {'PASS' if passed else 'FAIL'}")
    print(f"metrics written : {metrics_path}")

    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
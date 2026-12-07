"""Export the trained speaker embedder to TFLite (fp32 + int8) and verify parity.

Pure NumPy/PyTorch helpers (``fold_linear_bn`` and the BN-folding/layout
converters imported from ``training.export_tflite``) are importable without
TensorFlow installed. TensorFlow/Keras is imported lazily inside the builder
and export functions.

The exported model is the **pre-L2 linear embedding** ``(1, emb_dim)`` matching
``pt_model.forward_raw(x)``; L2 normalization is performed in float32 on the
host/MCU after int8 dequantization. The graph uses only pure TFLite Micro
built-in ops (no ``SQRT``, ``REDUCE_MEAN``, ``TRANSPOSE``) so it runs on the
ESP32-S3 without a delegate.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

if __package__ in (None, ""):  # allow `python embedding/export_tflite.py`
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Reuse the BN-folding and layout converters from the training exporter.
from training.export_tflite import (
    fold_conv_bn,
    nchw_to_nhwc_conv,
    nchw_to_nhwc_depthwise,
)

from embedding.model import (
    CHANNELS,
    INPUT_SHAPE,
    POOLED_DIM,
    SpeakerEmbedder,
)

#: Quantization acceptance gate for the int8 embedder (spec section 4.1).
INT8_MAX_BYTES = 60 * 1024
FP32_PARITY_TOL = 1e-4


# ---------------------------------------------------------------------------
# Pure NumPy helpers (no TensorFlow required)
# ---------------------------------------------------------------------------
def fold_linear_bn(
    linear_w: np.ndarray,
    bn_weight: np.ndarray,
    bn_bias: np.ndarray,
    bn_mean: np.ndarray,
    bn_var: np.ndarray,
    eps: float = 1e-5,
) -> tuple[np.ndarray, np.ndarray]:
    """Fold a ``BatchNorm1d`` into the preceding bias-free ``Linear``.

    PyTorch ``nn.Linear(in_features, out_features, bias=False)`` stores its
    weight as ``(out_features, in_features)``; a Keras ``Dense(out_features)``
    expects ``(in_features, out_features)``. The folded weight is transposed
    and the folded bias is ``beta - mean * scale``.
    """
    gamma = np.asarray(bn_weight, dtype=np.float64)
    beta = np.asarray(bn_bias, dtype=np.float64)
    mean = np.asarray(bn_mean, dtype=np.float64)
    var = np.asarray(bn_var, dtype=np.float64)
    w = np.asarray(linear_w, dtype=np.float64)

    scale = gamma / np.sqrt(var + eps)
    w_folded = w * scale[:, None]            # (out_features, in_features)
    b_folded = beta - mean * scale           # (out_features,)
    return (
        w_folded.T.astype(np.float32),       # (in_features, out_features)
        b_folded.astype(np.float32),         # (out_features,)
    )


# ---------------------------------------------------------------------------
# TensorFlow / Keras builder (lazy import)
# ---------------------------------------------------------------------------
def build_keras_embedder(pt_model: SpeakerEmbedder) -> Any:
    """Build a Keras graph mirroring ``pt_model`` and load folded weights.

    The graph produces the pre-L2 linear embedding ``(1, emb_dim)`` matching
    ``pt_model.forward_raw(x)``. Spatial feature map after the four blocks is
    ``(1, 7, 2, 96)``; dual avg/max pooling over H, W yields ``(1, 192)``
    (avg channels first, then max channels — same order as PyTorch
    ``avg_max_pooling``).
    """
    import tensorflow as tf

    inp = tf.keras.Input(
        shape=(INPUT_SHAPE[1], INPUT_SHAPE[2]), batch_size=1, dtype="float32", name="log_mel"
    )
    x = tf.keras.layers.Reshape((INPUT_SHAPE[1], INPUT_SHAPE[2], 1), name="add_channel")(inp)

    # Stem: Conv2D(24, 3x3) + BN + ReLU + MaxPool 2x2.
    stem_conv = tf.keras.layers.Conv2D(
        CHANNELS[0], (3, 3), padding="same", activation="relu", use_bias=True, name="stem_conv"
    )
    x = stem_conv(x)
    stem_pool = tf.keras.layers.MaxPooling2D(
        (2, 2), strides=(2, 2), padding="valid", name="stem_pool"
    )
    x = stem_pool(x)

    # Depthwise-separable blocks: 24->48, 48->64, 64->96.
    block_layers: dict[str, list[Any]] = {}
    for i, out_ch in enumerate(CHANNELS[1:]):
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

    # Dual pooling over the (7, 2) spatial map -> (1, 192). Pure int8 TFLM
    # built-ins: AveragePooling2D + MaxPooling2D + Concatenate (no SQRT, no
    # REDUCE_MEAN, no TRANSPOSE). The spatial map after four 2x2 pools is
    # (120//16, 40//16) = (7, 2); pooling over the full map matches PyTorch
    # adaptive_avg/max_pool2d(x, 1).
    spatial_h = INPUT_SHAPE[1] // 16
    spatial_w = INPUT_SHAPE[2] // 16
    avg_pool = tf.keras.layers.AveragePooling2D(
        pool_size=(spatial_h, spatial_w), strides=(1, 1), padding="valid", name="avg_pool"
    )
    max_pool = tf.keras.layers.MaxPooling2D(
        pool_size=(spatial_h, spatial_w), strides=(1, 1), padding="valid", name="max_pool"
    )
    avg = tf.keras.layers.Reshape((CHANNELS[-1],), name="avg_flat")(avg_pool(x))
    mx = tf.keras.layers.Reshape((CHANNELS[-1],), name="max_flat")(max_pool(x))
    pooled = tf.keras.layers.Concatenate(axis=-1, name="pooled")([avg, mx])

    # Head: Dense(emb_dim, linear) with folded BN -> pre-L2 embedding.
    head = tf.keras.layers.Dense(
        pt_model.emb_dim, activation=None, name="embedding_raw"
    )
    x = head(pooled)

    keras_model = tf.keras.Model(inputs=inp, outputs=x, name="speaker_embedder")

    # Fold stem BN into stem conv.
    stem_w, stem_b = fold_conv_bn(
        pt_model.blocks[0].conv.weight.detach().numpy(),
        pt_model.blocks[0].bn.weight.detach().numpy(),
        pt_model.blocks[0].bn.bias.detach().numpy(),
        pt_model.blocks[0].bn.running_mean.detach().numpy(),
        pt_model.blocks[0].bn.running_var.detach().numpy(),
    )
    stem_conv.set_weights([nchw_to_nhwc_conv(stem_w), stem_b])

    # Fold BN into each depthwise/pointwise block.
    for i in range(1, len(pt_model.blocks)):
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
        block_layers[f"block{i - 1}"][0].set_weights([nchw_to_nhwc_depthwise(dw_w), dw_b])
        block_layers[f"block{i - 1}"][1].set_weights([nchw_to_nhwc_conv(pw_w), pw_b])

    # Head: fold BatchNorm1d into the bias-free Linear.
    head_w, head_b = fold_linear_bn(
        pt_model.fc.weight.detach().numpy(),
        pt_model.bn.weight.detach().numpy(),
        pt_model.bn.bias.detach().numpy(),
        pt_model.bn.running_mean.detach().numpy(),
        pt_model.bn.running_var.detach().numpy(),
    )
    head.set_weights([head_w, head_b])

    return keras_model


# ---------------------------------------------------------------------------
# TFLite export helpers (lazy import)
# ---------------------------------------------------------------------------
def export_fp32_embedder(keras_model: Any, out_path: Path) -> bytes:
    """Convert the Keras embedder to a plain fp32 TFLite file."""
    import tensorflow as tf

    converter = tf.lite.TFLiteConverter.from_keras_model(keras_model)
    tflite_bytes = converter.convert()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(tflite_bytes)
    return tflite_bytes


def export_int8_embedder(
    keras_model: Any, rep_features: list[np.ndarray], out_path: Path
) -> bytes:
    """Full int8 quantization with a representative dataset.

    Per-channel dense quantization is disabled (v1 Bug #15): TFLite Micro only
    supports per-tensor int8 ``FULLY_CONNECTED``, and TF 2.16+ defaults to
    per-channel dense quantization which silently corrupts the head on the MCU.
    """
    import tensorflow as tf

    converter = tf.lite.TFLiteConverter.from_keras_model(keras_model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = lambda: ([arr] for arr in rep_features)
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    converter._experimental_disable_per_channel_quantization_for_dense_layers = True
    tflite_bytes = converter.convert()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(tflite_bytes)
    return tflite_bytes


# ---------------------------------------------------------------------------
# TFLite inference runner
# ---------------------------------------------------------------------------
class EmbedderTFLiteRunner:
    """Run a TFLite embedder over ``(N, 120, 40)`` float32 features.

    Returns L2-normalised ``(N, emb_dim)`` float32 embeddings by default; the
    int8 output is dequantised to float32 before normalisation.
    """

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
        self.emb_dim = int(self.output_details[0]["shape"][-1])

    def embed_features(
        self, features: np.ndarray, normalize: bool = True
    ) -> np.ndarray:
        """Return ``(N, emb_dim)`` float32 embeddings for ``(N, 120, 40)`` features."""
        features = np.asarray(features, dtype=np.float32)
        if features.ndim != 3 or features.shape[1:] != INPUT_SHAPE[1:]:
            raise ValueError(
                f"expected features shaped (N, {INPUT_SHAPE[1]}, {INPUT_SHAPE[2]}), "
                f"got {tuple(features.shape)}"
            )
        out = np.empty((features.shape[0], self.emb_dim), dtype=np.float32)
        for i in range(features.shape[0]):
            x = features[i].reshape(1, INPUT_SHAPE[1], INPUT_SHAPE[2]).astype(np.float32)
            if self.input_dtype == np.int8:
                x_in = np.clip(
                    np.round(x / self.input_scale + self.input_zero_point), -128, 127
                ).astype(np.int8)
            else:
                x_in = x
            self.interpreter.set_tensor(self.input_details[0]["index"], x_in)
            self.interpreter.invoke()
            raw = self.interpreter.get_tensor(self.output_details[0]["index"])
            if self.output_dtype == np.int8:
                v = (raw.reshape(-1).astype(np.float32) - self.output_zero_point) * self.output_scale
            else:
                v = raw.reshape(-1).astype(np.float32)
            if normalize:
                norm = float(np.linalg.norm(v))
                v = v / max(norm, 1e-12)
            out[i] = v
        return out
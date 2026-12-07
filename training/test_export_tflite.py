"""Tests for the TFLite export pipeline (training/export_tflite.py).

Pure-NumPy/PyTorch parity checks run without TensorFlow; the Keras builder and
TFLite export tests are guarded by ``pytest.importorskip("tensorflow")``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

if __package__ in (None, ""):  # allow `pytest training/test_export_tflite.py`
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from training.export_tflite import (
    TFLiteRunner,
    build_keras_dscnn,
    export_fp32_tflite,
    export_int8_tflite,
    fold_conv_bn,
    nchw_to_nhwc_conv,
    nchw_to_nhwc_depthwise,
    permute_fc1_nchw_to_nhwc,
)
from training.model import DSCNN


# ---------------------------------------------------------------------------
# Test 1: fold_conv_bn matches PyTorch BN(conv(x))
# ---------------------------------------------------------------------------
def test_fold_conv_bn_matches_pytorch() -> None:
    torch.manual_seed(0)
    conv = torch.nn.Conv2d(3, 5, 3, padding=1, bias=False)
    bn = torch.nn.BatchNorm2d(5)
    # Non-trivial running stats and affine params.
    with torch.no_grad():
        bn.running_mean.copy_(torch.randn(5))
        bn.running_var.copy_(torch.rand(5) + 0.5)
        bn.weight.copy_(torch.randn(5))
        bn.bias.copy_(torch.randn(5))
    bn.eval()

    x = torch.randn(2, 3, 8, 8)
    expected = bn(conv(x))

    folded_w, folded_b = fold_conv_bn(
        conv.weight.detach().numpy(),
        bn.weight.detach().numpy(),
        bn.bias.detach().numpy(),
        bn.running_mean.detach().numpy(),
        bn.running_var.detach().numpy(),
    )
    folded_w_t = torch.from_numpy(folded_w)
    folded_b_t = torch.from_numpy(folded_b)
    actual = torch.nn.functional.conv2d(x, folded_w_t, folded_b_t, padding=1)

    assert torch.allclose(actual, expected, atol=1e-5)


# ---------------------------------------------------------------------------
# Test 2: fc1 permutation matches PyTorch flatten + Linear
# ---------------------------------------------------------------------------
def test_nchw_to_nhwc_fc1_permutation_matches_pytorch() -> None:
    torch.manual_seed(1)
    x = torch.randn(2, 64, 4, 1)
    fc1 = torch.nn.Linear(256, 64)
    expected = fc1(x.flatten(1))

    x_nhwc = x.permute(0, 2, 3, 1)  # (2, 4, 1, 64) -> NHWC
    w_perm = permute_fc1_nchw_to_nhwc(fc1.weight.detach().numpy(), channels=64, temporal_slots=4)
    actual = x_nhwc.reshape(2, 256) @ torch.from_numpy(w_perm) + fc1.bias

    assert torch.allclose(actual, expected, atol=1e-5)


# ---------------------------------------------------------------------------
# Test 3: Keras builder matches PyTorch (fp32, one sample at a time)
# ---------------------------------------------------------------------------
def test_keras_dscnn_matches_pytorch_fp32() -> None:
    tf = pytest.importorskip("tensorflow")
    torch.manual_seed(2)
    pt_model = DSCNN().eval()
    keras_model = build_keras_dscnn(pt_model)

    x = torch.randn(4, 1, 120, 40, dtype=torch.float32)
    pt_probs = pt_model.predict_proba(x).detach().numpy()

    keras_probs = np.empty((4, 1), dtype=np.float32)
    for i in range(4):
        sample = x[i].numpy()  # (1, 120, 40)
        keras_probs[i] = keras_model.predict(sample, verbose=0).reshape(-1)

    max_abs_diff = float(np.abs(keras_probs - pt_probs).max())
    assert max_abs_diff < 1e-5


# ---------------------------------------------------------------------------
# Test 4: fp32 + int8 TFLite export, shapes, dtypes, size, parity
# ---------------------------------------------------------------------------
def test_export_fp32_and_int8_tflite(tmp_path: Path) -> None:
    tf = pytest.importorskip("tensorflow")
    torch.manual_seed(3)
    pt_model = DSCNN().eval()
    keras_model = build_keras_dscnn(pt_model)

    rng = np.random.default_rng(42)
    rep_features = [
        rng.random((1, 120, 40), dtype=np.float32) for _ in range(20)
    ]

    fp32_path = tmp_path / "model_fp32.tflite"
    int8_path = tmp_path / "model_int8.tflite"
    fp32_bytes = export_fp32_tflite(keras_model, fp32_path)
    int8_bytes = export_int8_tflite(keras_model, rep_features, int8_path)

    fp32_runner = TFLiteRunner(fp32_path)
    int8_runner = TFLiteRunner(int8_path)

    # Fixed input shape.
    assert tuple(fp32_runner.input_details[0]["shape"]) == (1, 120, 40)
    assert tuple(int8_runner.input_details[0]["shape"]) == (1, 120, 40)

    # int8 input & output dtypes.
    assert int8_runner.input_dtype == np.int8
    assert int8_runner.output_dtype == np.int8

    # Size gate.
    assert len(int8_bytes) < 100 * 1024

    # fp32 vs PyTorch parity on random inputs.
    test_feats = rng.random((4, 120, 40), dtype=np.float32)
    pt_probs = pt_model.predict_proba(
        torch.from_numpy(test_feats).unsqueeze(1)
    ).detach().numpy().reshape(-1)
    fp32_probs = fp32_runner.predict_features(test_feats)
    assert float(np.abs(fp32_probs - pt_probs).max()) < 1e-4

    # int8 probabilities finite and in [0, 1].
    int8_probs = int8_runner.predict_features(test_feats)
    assert np.all(np.isfinite(int8_probs))
    assert np.all(int8_probs >= 0.0)
    assert np.all(int8_probs <= 1.0)

    # TFLite Micro compatibility: FULLY_CONNECTED weights must be per-tensor (uniform scale).
    tensors = {t["index"]: t for t in int8_runner.interpreter.get_tensor_details()}
    for op in int8_runner.interpreter._get_ops_details():
        if op["op_name"] == "FULLY_CONNECTED":
            w_tensor = tensors[int(op["inputs"][1])]
            scales = w_tensor["quantization_parameters"]["scales"]
            assert len(scales) >= 1 and np.allclose(scales, scales[0]), (
                f"Non-uniform per-channel FC weights break TFLite Micro: {w_tensor['name']}"
            )
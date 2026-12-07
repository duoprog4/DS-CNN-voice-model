"""Tests for embedding/export_tflite.py (PyTorch -> Keras -> fp32/int8 TFLite)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from embedding.export_tflite import (
    INT8_MAX_BYTES,
    EmbedderTFLiteRunner,
    build_keras_embedder,
    export_fp32_embedder,
    export_int8_embedder,
    fold_linear_bn,
)
from embedding.model import SpeakerEmbedder

ALLOWED_TFLM_OPS = frozenset(
    {
        "RESHAPE",
        "CONV_2D",
        "DEPTHWISE_CONV_2D",
        "MAX_POOL_2D",
        "AVERAGE_POOL_2D",
        "CONCATENATION",
        "FULLY_CONNECTED",
    }
)


def test_fold_linear_bn_matches_pytorch() -> None:
    torch.manual_seed(0)
    fc = torch.nn.Linear(192, 64, bias=False)
    bn = torch.nn.BatchNorm1d(64)
    with torch.no_grad():
        bn.running_mean.copy_(torch.randn(64))
        bn.running_var.copy_(torch.rand(64) + 0.5)
        bn.weight.copy_(torch.randn(64))
        bn.bias.copy_(torch.randn(64))
    bn.eval()

    x = torch.randn(4, 192)
    expected = bn(fc(x)).detach().numpy()
    w_k, b_k = fold_linear_bn(
        fc.weight.detach().numpy(),
        bn.weight.detach().numpy(),
        bn.bias.detach().numpy(),
        bn.running_mean.detach().numpy(),
        bn.running_var.detach().numpy(),
    )
    actual = x.numpy() @ w_k + b_k
    assert np.allclose(actual, expected, atol=1e-5)


def test_keras_embedder_matches_pytorch_raw_and_normalized() -> None:
    pytest.importorskip("tensorflow")
    torch.manual_seed(1)
    pt_model = SpeakerEmbedder(emb_dim=64).eval()
    # Populate non-trivial BN stats so folding is exercised thoroughly.
    with torch.no_grad():
        for m in pt_model.modules():
            if isinstance(m, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d)):
                m.running_mean.copy_(torch.randn_like(m.running_mean) * 0.2)
                m.running_var.copy_(torch.rand_like(m.running_var) + 0.5)
                m.weight.copy_(torch.randn_like(m.weight) * 0.3 + 1.0)
                m.bias.copy_(torch.randn_like(m.bias) * 0.1)

    keras_model = build_keras_embedder(pt_model)
    x = torch.rand(4, 1, 120, 40, dtype=torch.float32)
    pt_raw = pt_model.forward_raw(x).detach().numpy()
    pt_norm = pt_model(x).detach().numpy()

    keras_raw = np.vstack(
        [keras_model.predict(x[i].numpy(), verbose=0) for i in range(4)]
    )
    assert float(np.abs(keras_raw - pt_raw).max()) < 1e-5

    keras_norm = keras_raw / np.maximum(
        np.linalg.norm(keras_raw, axis=1, keepdims=True), 1e-12
    )
    cos = np.sum(keras_norm * pt_norm, axis=1)
    assert float(cos.min()) >= 0.999999


def test_export_fp32_and_int8_embedder(tmp_path: Path) -> None:
    pytest.importorskip("tensorflow")
    torch.manual_seed(2)
    pt_model = SpeakerEmbedder(emb_dim=64).eval()
    keras_model = build_keras_embedder(pt_model)

    rng = np.random.default_rng(42)
    rep_features = [rng.random((1, 120, 40), dtype=np.float32) for _ in range(25)]

    fp32_path = tmp_path / "embedder_fp32.tflite"
    int8_path = tmp_path / "embedder_int8.tflite"
    export_fp32_embedder(keras_model, fp32_path)
    int8_bytes = export_int8_embedder(keras_model, rep_features, int8_path)

    fp32_runner = EmbedderTFLiteRunner(fp32_path)
    int8_runner = EmbedderTFLiteRunner(int8_path)

    assert tuple(fp32_runner.input_details[0]["shape"]) == (1, 120, 40)
    assert tuple(int8_runner.input_details[0]["shape"]) == (1, 120, 40)
    assert tuple(int8_runner.output_details[0]["shape"]) == (1, 64)
    assert int8_runner.input_dtype == np.int8
    assert int8_runner.output_dtype == np.int8
    assert len(int8_bytes) < INT8_MAX_BYTES

    # Verify ONLY the 7 pure TFLite Micro built-in ops (zero SQRT/TRANSPOSE).
    ops = [
        op["op_name"]
        for op in int8_runner.interpreter._get_ops_details()
        if op["op_name"] != "DELEGATE"
    ]
    assert set(ops).issubset(ALLOWED_TFLM_OPS), f"Unexpected ops: {set(ops) - ALLOWED_TFLM_OPS}"

    # TFLite Micro compatibility: FULLY_CONNECTED weights must be per-tensor (uniform scale).
    tensors = {t["index"]: t for t in int8_runner.interpreter.get_tensor_details()}
    for op in int8_runner.interpreter._get_ops_details():
        if op["op_name"] == "FULLY_CONNECTED":
            w_tensor = tensors[int(op["inputs"][1])]
            scales = w_tensor["quantization_parameters"]["scales"]
            assert len(scales) >= 1 and np.allclose(scales, scales[0]), (
                f"Non-uniform per-channel FC weights break TFLite Micro: {w_tensor['name']}"
            )

    test_feats = rng.random((4, 120, 40), dtype=np.float32)
    pt_emb = pt_model(torch.from_numpy(test_feats).unsqueeze(1)).detach().numpy()
    fp32_emb = fp32_runner.embed_features(test_feats, normalize=True)
    int8_emb = int8_runner.embed_features(test_feats, normalize=True)

    assert float(np.abs(fp32_emb - pt_emb).max()) < 1e-4
    assert float(np.sum(fp32_emb * pt_emb, axis=1).min()) >= 0.999999

    assert np.all(np.isfinite(int8_emb))
    norms = np.linalg.norm(int8_emb, axis=1)
    assert np.all(np.abs(norms - 1.0) < 1e-5)
    cos_int8 = np.sum(int8_emb * pt_emb, axis=1)
    assert float(cos_int8.min()) >= 0.95

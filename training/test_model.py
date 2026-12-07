#!/usr/bin/env python3
"""Tests for training/model.py (DS-CNN binary key-phrase classifier).

Run from the repo root::

    python -m pytest training/test_model.py

PyTorch is optional at collection time: if it is not installed the module is
skipped, so ``python -m py_compile training/model.py`` still checks syntax.
"""

import os
import sys

import pytest

torch = pytest.importorskip(
    "torch", reason="PyTorch is not installed (pip install torch)"
)
nn = torch.nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from training.model import (
    CHANNELS,
    DSCNN,
    HEAD_DIM,
    INPUT_SHAPE,
    TEMPORAL_SLOTS,
    ConvStemBlock,
    DepthwiseSeparableBlock,
    count_parameters,
)


def _batch(size=2):
    """Random float32 batch shaped (B, 1, 120, 40)."""
    return torch.randn(size, *INPUT_SHAPE, dtype=torch.float32)


def test_block_shape_halves_spatial_dims():
    block = DepthwiseSeparableBlock(1, 16)
    out = block(torch.randn(2, 1, 120, 40))
    assert out.shape == (2, 16, 60, 20)


def test_block_is_depthwise_then_pointwise():
    block = DepthwiseSeparableBlock(12, 24)
    assert isinstance(block.depthwise, nn.Conv2d)
    assert block.depthwise.groups == 12
    assert block.depthwise.kernel_size == (3, 3)
    assert block.depthwise.padding == (1, 1)
    assert block.depthwise.bias is None

    assert isinstance(block.pointwise, nn.Conv2d)
    assert block.pointwise.kernel_size == (1, 1)
    assert block.pointwise.groups == 1
    assert block.pointwise.bias is None


def test_block_has_two_bn_relu_stages_and_maxpool():
    block = DepthwiseSeparableBlock(3, 8)
    assert isinstance(block.bn1, nn.BatchNorm2d)
    assert block.bn1.num_features == 3
    assert isinstance(block.bn2, nn.BatchNorm2d)
    assert block.bn2.num_features == 8
    assert isinstance(block.relu1, nn.ReLU)
    assert isinstance(block.relu2, nn.ReLU)
    assert isinstance(block.pool, nn.MaxPool2d)
    assert block.pool.kernel_size == 2
    assert block.pool.stride == 2


def test_model_returns_logits_with_expected_shape_and_dtype():
    model = DSCNN().eval()
    logits = model(_batch(3))
    assert logits.shape == (3, 1)
    assert logits.dtype == torch.float32
    assert torch.isfinite(logits).all()


def test_model_channel_progression_and_head():
    model = DSCNN()
    assert isinstance(model.stem, ConvStemBlock)
    assert model.stem.conv.in_channels == 1
    assert model.stem.conv.out_channels == CHANNELS[0]
    assert len(model.blocks) == 3
    assert [b.depthwise.in_channels for b in model.blocks] == [16, 32, 48]
    assert [b.pointwise.out_channels for b in model.blocks] == list(CHANNELS[1:])

    assert isinstance(model.pool, nn.AvgPool2d)
    assert model.pool.kernel_size == (3, 2)
    assert model.pool.stride == (2, 2)
    assert model.pool.padding == (1, 0)
    assert model.pool.count_include_pad is False

    linears = [m for m in model.modules() if isinstance(m, nn.Linear)]
    assert [(m.in_features, m.out_features) for m in linears] == [
        (CHANNELS[-1] * TEMPORAL_SLOTS, HEAD_DIM),
        (HEAD_DIM, 1),
    ]

    dropouts = [m for m in model.modules() if isinstance(m, nn.Dropout)]
    assert len(dropouts) == 1
    assert dropouts[0].p == pytest.approx(0.2)

    # No conv in the network should carry a bias (1 stem + 3x2 depthwise/pointwise).
    convs = [m for m in model.modules() if isinstance(m, nn.Conv2d)]
    assert len(convs) == 7
    assert all(c.bias is None for c in convs)


def test_parameter_budget_and_known_size():
    model = DSCNN()
    total = count_parameters(model)
    assert total == sum(p.numel() for p in model.parameters())
    assert total == 23_153  # ConvStem(1->16) + 3x DS + temporal AvgPool(4x1) head
    assert total < 100_000
    assert total <= 100 * 1024  # int8 payload stays inside the 100 KB budget


def test_predict_proba_is_sigmoid_of_logits():
    model = DSCNN().eval()
    x = _batch(4)
    logits = model(x)
    proba = model.predict_proba(x)
    assert proba.shape == (4, 1)
    assert torch.all(proba >= 0.0)
    assert torch.all(proba <= 1.0)
    assert torch.allclose(proba, torch.sigmoid(logits))
    assert not proba.requires_grad


def test_eval_mode_is_deterministic():
    model = DSCNN().eval()
    x = _batch(2)
    first = model(x)
    second = model(x)
    assert torch.equal(first, second)


def test_backward_reaches_every_trainable_parameter():
    model = DSCNN()
    model.train()
    logits = model(_batch(4))
    targets = torch.tensor([[1.0], [0.0], [1.0], [0.0]])
    loss = nn.functional.binary_cross_entropy_with_logits(logits, targets)
    loss.backward()

    params = list(model.parameters())
    assert params
    assert all(p.grad is not None for p in params)
    assert all(torch.isfinite(p.grad).all() for p in params)


def test_accepts_variable_batch_sizes():
    model = DSCNN().eval()
    assert model(_batch(1)).shape == (1, 1)
    assert model(_batch(7)).shape == (7, 1)


def test_rejects_wrong_input_rank_or_channels():
    model = DSCNN().eval()
    with pytest.raises(ValueError, match="expected input shaped"):
        model(torch.randn(120, 40))
    with pytest.raises(ValueError, match="expected input shaped"):
        model(torch.randn(1, 2, 120, 40))


def test_rejects_invalid_dropout():
    with pytest.raises(ValueError):
        DSCNN(dropout=1.0)
    with pytest.raises(ValueError):
        DSCNN(dropout=-0.1)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

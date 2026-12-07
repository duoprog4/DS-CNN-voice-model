#!/usr/bin/env python3
"""Tests for embedding/model.py (speaker embedder and ArcFace head).

Run from the repo root::

    python -m pytest embedding/test_model.py

PyTorch is optional at collection time: if it is not installed the module is
skipped, so ``python -m py_compile embedding/model.py`` still checks syntax.
"""

import math
import os
import sys

import pytest

torch = pytest.importorskip(
    "torch", reason="PyTorch is not installed (pip install torch)"
)
nn = torch.nn
F = torch.nn.functional

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from embedding.model import (
    CHANNELS,
    DEFAULT_EMB_DIM,
    INPUT_SHAPE,
    POOLED_DIM,
    ArcFaceHead,
    ConvStemBlock,
    DepthwiseSeparableBlock,
    SpeakerEmbedder,
    cosine_similarity,
    count_parameters,
)

#: Exact parameter counts for the two supported embedding widths.
PARAMS_64 = 24_960
PARAMS_128 = 37_376


def _batch(size=2, seed=0):
    """Random float32 batch shaped (B, 1, 120, 40)."""
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(
        size, *INPUT_SHAPE, dtype=torch.float32, generator=generator
    )


def _labels(size=4, num_classes=5):
    """Deterministic int64 class labels."""
    return torch.arange(size, dtype=torch.long) % num_classes


# ---------------------------------------------------------------------------
# DepthwiseSeparableBlock
# ---------------------------------------------------------------------------


def test_block_shape_halves_spatial_dims():
    block = DepthwiseSeparableBlock(24, 48)
    out = block(torch.randn(2, 24, 120, 40))
    assert out.shape == (2, 48, 60, 20)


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

    assert block.depthwise.in_channels == 12
    assert block.pointwise.out_channels == 24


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


def test_block_rejects_invalid_channels():
    with pytest.raises(ValueError):
        DepthwiseSeparableBlock(0, 8)
    with pytest.raises(ValueError):
        DepthwiseSeparableBlock(8, 0)


# ---------------------------------------------------------------------------
# SpeakerEmbedder: structure
# ---------------------------------------------------------------------------


def test_embedder_channel_progression():
    model = SpeakerEmbedder()
    assert len(model.blocks) == 4
    assert isinstance(model.blocks[0], ConvStemBlock)
    assert model.blocks[0].conv.in_channels == 1
    assert model.blocks[0].conv.out_channels == 24
    assert isinstance(model.blocks[1], DepthwiseSeparableBlock)
    assert isinstance(model.blocks[2], DepthwiseSeparableBlock)
    assert isinstance(model.blocks[3], DepthwiseSeparableBlock)
    assert [b.depthwise.in_channels for b in model.blocks[1:]] == [24, 48, 64]
    assert [b.pointwise.out_channels for b in model.blocks[1:]] == [48, 64, 96]
    assert CHANNELS == (24, 48, 64, 96)


def test_embedder_has_statistics_pooling_head():
    model = SpeakerEmbedder()
    assert model.pooled_dim == POOLED_DIM == 192
    assert isinstance(model.fc, nn.Linear)
    assert model.fc.in_features == POOLED_DIM
    assert model.fc.out_features == DEFAULT_EMB_DIM
    assert model.fc.bias is None
    assert isinstance(model.bn, nn.BatchNorm1d)
    assert model.bn.num_features == DEFAULT_EMB_DIM


def test_embedder_convolutions_are_bias_free():
    model = SpeakerEmbedder()
    convs = [m for m in model.modules() if isinstance(m, nn.Conv2d)]
    assert len(convs) == 7  # 1 stem conv + 3 blocks x 2 convs
    assert all(c.bias is None for c in convs)


# ---------------------------------------------------------------------------
# SpeakerEmbedder: behaviour
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("emb_dim", [64, 128])
def test_embedding_shape_and_dtype(emb_dim):
    model = SpeakerEmbedder(emb_dim=emb_dim).eval()
    embeddings = model(_batch(3))
    assert embeddings.shape == (3, emb_dim)
    assert embeddings.dtype == torch.float32
    assert torch.isfinite(embeddings).all()


@pytest.mark.parametrize("emb_dim", [64, 128])
def test_embeddings_are_unit_l2_norm(emb_dim):
    model = SpeakerEmbedder(emb_dim=emb_dim).eval()
    embeddings = model(_batch(8))
    norms = embeddings.norm(p=2, dim=1)
    assert torch.allclose(norms, torch.ones(8), atol=1e-5)


def test_train_mode_also_returns_unit_norm():
    model = SpeakerEmbedder().train()
    embeddings = model(_batch(4))
    norms = embeddings.norm(p=2, dim=1)
    assert torch.allclose(norms, torch.ones(4), atol=1e-5)


def test_embedder_accepts_variable_batch_sizes():
    model = SpeakerEmbedder().eval()
    assert model(_batch(1)).shape == (1, DEFAULT_EMB_DIM)
    assert model(_batch(7)).shape == (7, DEFAULT_EMB_DIM)


def test_embedder_is_deterministic_in_eval_mode():
    model = SpeakerEmbedder().eval()
    x = _batch(2)
    assert torch.equal(model(x), model(x))


def test_different_inputs_give_different_embeddings():
    model = SpeakerEmbedder().eval()
    first = model(_batch(1, seed=1))
    second = model(_batch(1, seed=2))
    assert not torch.allclose(first, second, atol=1e-4)


def test_avg_max_pooling_concatenates_avg_and_max():
    model = SpeakerEmbedder().eval()
    x = _batch(2)
    captured = {}

    def save_blocks(module, inputs, output):
        captured["blocks"] = output.detach()

    def save_fc_input(module, inputs, output):
        captured["fc_input"] = inputs[0].detach()

    handles = [
        model.blocks[-1].register_forward_hook(save_blocks),
        model.fc.register_forward_hook(save_fc_input),
    ]
    try:
        model(x)
    finally:
        for handle in handles:
            handle.remove()

    block_out = captured["blocks"]
    pooled = captured["fc_input"]
    assert block_out.shape == (2, 96, 7, 2)
    assert pooled.shape == (2, POOLED_DIM)

    avg = F.adaptive_avg_pool2d(block_out, 1).flatten(1)
    mx = F.adaptive_max_pool2d(block_out, 1).flatten(1)
    expected = torch.cat((avg, mx), dim=1)
    assert torch.allclose(pooled, expected, atol=1e-6)


def test_avg_max_pooling_known_values_with_negatives_and_constants():
    # A tensor with negative values: avg and max must differ.
    x = torch.tensor([[[[-3.0, 1.0], [2.0, -1.0]]]])  # (1, 1, 2, 2)
    pooled = SpeakerEmbedder.avg_max_pooling(x)
    assert pooled.shape == (1, 2)
    assert torch.allclose(pooled[0, 0], torch.tensor([-0.25]))  # avg of [-3,1,2,-1]
    assert torch.allclose(pooled[0, 1], torch.tensor([2.0]))   # max

    # A constant tensor: avg == max.
    c = torch.tensor([[[[4.0, 4.0], [4.0, 4.0]]]])
    pooled_c = SpeakerEmbedder.avg_max_pooling(c)
    assert torch.allclose(pooled_c[0, 0], torch.tensor([4.0]))
    assert torch.allclose(pooled_c[0, 1], torch.tensor([4.0]))


def test_avg_max_pooling_rejects_non_4d_input():
    with pytest.raises(ValueError):
        SpeakerEmbedder.avg_max_pooling(torch.randn(2, 192))


def test_forward_raw_normalises_to_forward():
    model = SpeakerEmbedder(emb_dim=64).eval()
    x = _batch(3)
    raw = model.forward_raw(x)
    assert raw.shape == (3, DEFAULT_EMB_DIM)
    assert torch.isfinite(raw).all()
    normed = F.normalize(raw, p=2, dim=1, eps=1e-12)
    assert torch.allclose(normed, model(x), atol=1e-6)
    # raw is NOT unit-norm (it is the pre-normalisation tensor)
    norms = raw.norm(p=2, dim=1)
    assert not torch.allclose(norms, torch.ones(3), atol=1e-2)


def test_embedder_rejects_wrong_input_rank_or_channels():
    model = SpeakerEmbedder().eval()
    with pytest.raises(ValueError, match="expected input shaped"):
        model(torch.randn(120, 40))
    with pytest.raises(ValueError, match="expected input shaped"):
        model(torch.randn(1, 2, 120, 40))
    with pytest.raises(ValueError, match="expected input shaped"):
        model(torch.randn(1, 1, 1, 120, 40))


@pytest.mark.parametrize("emb_dim", [0, -8])
def test_embedder_rejects_non_positive_emb_dim(emb_dim):
    with pytest.raises(ValueError):
        SpeakerEmbedder(emb_dim=emb_dim)


@pytest.mark.parametrize("emb_dim", [64.0, "64", True])
def test_embedder_rejects_non_integer_emb_dim(emb_dim):
    with pytest.raises(TypeError):
        SpeakerEmbedder(emb_dim=emb_dim)


# ---------------------------------------------------------------------------
# Parameter budget
# ---------------------------------------------------------------------------


def test_parameter_budget_default_embedding():
    model = SpeakerEmbedder()
    total = count_parameters(model)
    assert total == sum(p.numel() for p in model.parameters())
    assert total == PARAMS_64  # locks the architecture
    assert total < 100_000
    assert total <= 100 * 1024  # int8 payload stays inside the 100 KB budget


def test_parameter_budget_128d_embedding():
    model = SpeakerEmbedder(emb_dim=128)
    total = count_parameters(model)
    assert total == PARAMS_128
    assert total < 100_000


def test_count_parameters_ignores_frozen_parameters():
    model = SpeakerEmbedder()
    total = count_parameters(model)
    model.fc.weight.requires_grad_(False)
    assert count_parameters(model) == total - model.fc.weight.numel()


# ---------------------------------------------------------------------------
# ArcFaceHead
# ---------------------------------------------------------------------------


def test_arcface_head_state():
    head = ArcFaceHead(emb_dim=32, num_classes=7, scale=30.0, margin=0.25)
    assert head.weight.shape == (7, 32)
    assert head.weight.requires_grad
    assert head.scale == pytest.approx(30.0)
    assert head.margin == pytest.approx(0.25)
    assert "num_classes=7" in repr(head)


def test_arcface_output_shape_and_bounds():
    head = ArcFaceHead(emb_dim=16, num_classes=5, scale=30.0, margin=0.25)
    embeddings = torch.randn(4, 16)
    logits = head(embeddings, _labels(4))
    assert logits.shape == (4, 5)
    assert logits.dtype == torch.float32
    assert torch.isfinite(logits).all()
    assert torch.all(logits.abs() <= head.scale)


def test_arcface_zero_margin_matches_cosine_similarity():
    torch.manual_seed(0)
    head = ArcFaceHead(emb_dim=16, num_classes=5, scale=1.0, margin=0.0)
    embeddings = torch.randn(4, 16)
    labels = _labels(4)

    logits = head(embeddings, labels)
    expected = F.linear(
        F.normalize(embeddings, p=2, dim=1),
        F.normalize(head.weight, p=2, dim=1),
    )
    assert torch.allclose(logits, expected, atol=1e-5)


def test_arcface_applies_margin_to_target_class_only():
    torch.manual_seed(0)
    head = ArcFaceHead(emb_dim=16, num_classes=5, scale=30.0, margin=0.25)
    embeddings = torch.randn(4, 16)
    labels = _labels(4)

    logits = head(embeddings, labels)

    cosine = F.linear(
        F.normalize(embeddings, p=2, dim=1),
        F.normalize(head.weight, p=2, dim=1),
    ).clamp(-1.0 + 1e-7, 1.0 - 1e-7)
    index = labels.view(-1, 1)
    theta = torch.acos(cosine.gather(1, index))
    expected = cosine.clone()
    expected.scatter_(1, index, torch.cos(theta + head.margin))
    expected *= head.scale

    assert torch.allclose(logits, expected, atol=1e-4)
    # The margin strictly lowers the target logit for every example here.
    assert torch.all(logits.gather(1, index) < cosine.gather(1, index) * head.scale)


def test_arcface_scale_multiplies_logits():
    torch.manual_seed(0)
    head = ArcFaceHead(emb_dim=16, num_classes=5, scale=1.0, margin=0.25)
    embeddings = torch.randn(3, 16)
    labels = _labels(3)
    unscaled = head(embeddings, labels)
    head.scale = 30.0
    scaled = head(embeddings, labels)
    assert torch.allclose(scaled, 30.0 * unscaled, atol=1e-4)


def test_arcface_gradient_flows_to_embeddings_and_weights():
    torch.manual_seed(0)
    head = ArcFaceHead(emb_dim=32, num_classes=4)
    embeddings = torch.randn(6, 32, requires_grad=True)
    labels = _labels(6, num_classes=4)

    loss = F.cross_entropy(head(embeddings, labels), labels)
    loss.backward()

    assert embeddings.grad is not None
    assert torch.isfinite(embeddings.grad).all()
    assert torch.count_nonzero(embeddings.grad) > 0

    assert head.weight.grad is not None
    assert torch.isfinite(head.weight.grad).all()
    assert torch.count_nonzero(head.weight.grad) > 0


def test_embedder_and_arcface_train_end_to_end():
    model = SpeakerEmbedder().train()
    head = ArcFaceHead(DEFAULT_EMB_DIM, num_classes=3)
    labels = torch.tensor([0, 1, 2], dtype=torch.long)

    embeddings = model(_batch(3))
    assert embeddings.shape == (3, DEFAULT_EMB_DIM)
    loss = F.cross_entropy(head(embeddings, labels), labels)
    loss.backward()

    params = list(model.parameters()) + list(head.parameters())
    assert all(p.grad is not None for p in params)
    assert all(torch.isfinite(p.grad).all() for p in params)


def test_arcface_rejects_invalid_hyperparameters():
    with pytest.raises(ValueError):
        ArcFaceHead(emb_dim=0, num_classes=5)
    with pytest.raises(ValueError):
        ArcFaceHead(emb_dim=16, num_classes=0)
    with pytest.raises(ValueError):
        ArcFaceHead(emb_dim=16, num_classes=5, scale=0.0)
    with pytest.raises(ValueError):
        ArcFaceHead(emb_dim=16, num_classes=5, margin=-0.1)
    with pytest.raises(ValueError):
        ArcFaceHead(emb_dim=16, num_classes=5, margin=math.pi)


def test_arcface_rejects_bad_inputs_and_labels():
    head = ArcFaceHead(emb_dim=16, num_classes=5)
    embeddings = torch.randn(4, 16)

    with pytest.raises(ValueError, match="expected embeddings shaped"):
        head(torch.randn(16), torch.tensor([0]))
    with pytest.raises(ValueError, match="expected embeddings with 16 features"):
        head(torch.randn(4, 8), _labels(4))
    with pytest.raises(ValueError, match="expected labels shaped"):
        head(embeddings, _labels(4).view(2, 2))
    with pytest.raises(ValueError, match="expected 4 labels"):
        head(embeddings, _labels(3))
    with pytest.raises(ValueError, match="labels must be int64"):
        head(embeddings, _labels(4).float())
    with pytest.raises(ValueError, match="labels must be in"):
        head(embeddings, torch.tensor([0, 1, 2, 5]))
    with pytest.raises(ValueError, match="labels must be in"):
        head(embeddings, torch.tensor([-1, 1, 2, 3]))


# ---------------------------------------------------------------------------
# cosine_similarity
# ---------------------------------------------------------------------------


def test_cosine_similarity_known_values():
    a = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    b = torch.tensor([[2.0, 0.0], [3.0, 0.0], [1.0, -1.0]])
    sim = cosine_similarity(a, b)
    assert sim.shape == (3,)
    assert torch.allclose(sim, torch.tensor([1.0, 0.0, 0.0]), atol=1e-6)


def test_cosine_similarity_of_identical_and_opposite_vectors():
    a = torch.randn(5, 12)
    assert torch.allclose(cosine_similarity(a, a), torch.ones(5), atol=1e-6)
    assert torch.allclose(cosine_similarity(a, -a), -torch.ones(5), atol=1e-6)


def test_cosine_similarity_matches_manual_formula():
    torch.manual_seed(0)
    a = torch.randn(6, 10)
    b = torch.randn(6, 10)
    expected = (a * b).sum(dim=1) / (a.norm(dim=1) * b.norm(dim=1))
    assert torch.allclose(cosine_similarity(a, b), expected, atol=1e-6)


def test_cosine_similarity_is_symmetric_and_bounded():
    torch.manual_seed(0)
    a = torch.randn(8, 4) * 10.0
    b = torch.randn(8, 4) * 0.5
    forward = cosine_similarity(a, b)
    backward = cosine_similarity(b, a)
    assert torch.allclose(forward, backward, atol=1e-6)
    assert torch.all(forward >= -1.0 - 1e-6)
    assert torch.all(forward <= 1.0 + 1e-6)


def test_cosine_similarity_zero_vector_is_zero_not_nan():
    a = torch.tensor([[0.0, 0.0], [1.0, 0.0]])
    b = torch.tensor([[1.0, 0.0], [0.0, 0.0]])
    sim = cosine_similarity(a, b)
    assert torch.isfinite(sim).all()
    assert torch.allclose(sim, torch.zeros(2))


def test_cosine_similarity_embeddings_of_same_input_is_one():
    model = SpeakerEmbedder().eval()
    x = _batch(2)
    sim = cosine_similarity(model(x), model(x))
    assert torch.allclose(sim, torch.ones(2), atol=1e-5)


def test_cosine_similarity_rejects_bad_shapes():
    with pytest.raises(ValueError, match="expected 2-D"):
        cosine_similarity(torch.randn(4), torch.randn(4))
    with pytest.raises(ValueError, match="shape mismatch"):
        cosine_similarity(torch.randn(4, 2), torch.randn(4, 3))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

"""Speaker-embedding network and ArcFace training head for the ESP32-S3.

Architecture (the embedding branch of the speaker-verification pipeline)::

    input [B, 1, 120, 40] float32
      -> 4 x DepthwiseSeparableBlock(1->24->48->64->96)
      -> statistics pooling (mean || std over H, W)      -> [B, 192]
      -> Linear(192, emb_dim, bias=False)
      -> BatchNorm1d(emb_dim)
      -> L2 normalise along dim=1
      -> embedding [B, emb_dim]

:class:`ArcFaceHead` wraps the embeddings with an additive angular margin
softmax during training. It is not part of the exported embedding model: at
inference only :class:`SpeakerEmbedder` runs, and verification compares two
embeddings with :func:`cosine_similarity`.

With the default ``emb_dim=64`` the embedder has 24,779 trainable parameters
(~24 KB int8), and with ``emb_dim=128`` it has 37,195, both comfortably inside
the < 100k parameter deployment budget.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

#: Feature tensor shape expected by :class:`SpeakerEmbedder`, excluding batch.
INPUT_SHAPE: tuple[int, int, int] = (1, 120, 40)

#: Output channels of the four depthwise-separable blocks.
CHANNELS: tuple[int, int, int, int] = (24, 48, 64, 96)

#: Width of the statistics-pooled embedding: mean (96) concatenated with
#: standard deviation (96).
POOLED_DIM = CHANNELS[-1] * 2

#: Default embedding size. The model also accepts 128 via ``emb_dim``.
DEFAULT_EMB_DIM = 64

#: Additive angular margin applied by :class:`ArcFaceHead` in radians.
DEFAULT_MARGIN = 0.25

#: Logit scale applied by :class:`ArcFaceHead`.
DEFAULT_SCALE = 30.0

#: Clamp bound used before ``acos`` to keep the gradient finite at +/-1.
_COS_EPS = 1e-7


class DepthwiseSeparableBlock(nn.Module):
    """3x3 depthwise conv -> BN -> ReLU -> 1x1 pointwise conv -> BN -> ReLU -> 2x2 pool.

    The depthwise convolution mixes no channels (``groups=in_channels``); the
    pointwise convolution performs the channel projection. Both convolutions
    are bias-free because the following batch norm supplies the offset.
    """

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        if in_channels <= 0 or out_channels <= 0:
            raise ValueError("channel counts must be positive")

        self.depthwise = nn.Conv2d(
            in_channels,
            in_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            groups=in_channels,
            bias=False,
        )
        self.bn1 = nn.BatchNorm2d(in_channels)
        self.relu1 = nn.ReLU(inplace=True)

        self.pointwise = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=1,
            stride=1,
            padding=0,
            bias=False,
        )
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu2 = nn.ReLU(inplace=True)

        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu1(self.bn1(self.depthwise(x)))
        x = self.relu2(self.bn2(self.pointwise(x)))
        return self.pool(x)


class SpeakerEmbedder(nn.Module):
    """Depthwise-separable CNN that maps one 1.2 s log-mel window to an embedding.

    Args:
        emb_dim: Embedding width. Defaults to 64 (the deployment size); 128 is
            supported for larger experiments and still fits the parameter
            budget.

    ``forward`` returns L2-normalised embeddings with shape ``(B, emb_dim)``
    and unit length per row. The model does not normalise the input — features
    are expected on the fixed dB scale from the training pipeline. Embeddings
    are deterministic in ``eval()`` mode.
    """

    input_shape = INPUT_SHAPE
    channels = CHANNELS
    pooled_dim = POOLED_DIM

    def __init__(self, emb_dim: int = DEFAULT_EMB_DIM) -> None:
        super().__init__()
        if isinstance(emb_dim, bool) or not isinstance(emb_dim, int):
            raise TypeError("emb_dim must be an integer")
        if emb_dim <= 0:
            raise ValueError("emb_dim must be positive")

        self.emb_dim = emb_dim

        self.blocks = nn.ModuleList()
        in_channels = INPUT_SHAPE[0]
        for out_channels in CHANNELS:
            self.blocks.append(DepthwiseSeparableBlock(in_channels, out_channels))
            in_channels = out_channels

        self.fc = nn.Linear(POOLED_DIM, emb_dim, bias=False)
        self.bn = nn.BatchNorm1d(emb_dim)

    @staticmethod
    def statistics_pooling(x: torch.Tensor) -> torch.Tensor:
        """Pool ``(B, C, H, W)`` to ``(B, 2C)`` using mean and std over H, W."""
        if x.ndim != 4:
            raise ValueError(f"expected a 4-D tensor, got {tuple(x.shape)}")
        mean = x.mean(dim=(2, 3))
        std = torch.std(x, dim=(2, 3), unbiased=False)
        return torch.cat((mean, std), dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return unit-norm embeddings of shape ``(B, emb_dim)``.

        ``x`` must be shaped ``(B, 1, 120, 40)``; other spatial sizes work too
        as long as they survive the four 2x2 poolings.
        """
        if x.ndim != 4 or x.shape[1] != INPUT_SHAPE[0]:
            raise ValueError(
                f"expected input shaped (B, {INPUT_SHAPE[0]}, "
                f"{INPUT_SHAPE[1]}, {INPUT_SHAPE[2]}), got {tuple(x.shape)}"
            )
        for block in self.blocks:
            x = block(x)
        x = self.statistics_pooling(x)
        x = self.fc(x)
        x = self.bn(x)
        return F.normalize(x, p=2, dim=1, eps=1e-12)


class ArcFaceHead(nn.Module):
    """Additive angular margin softmax over speaker identities.

    Args:
        emb_dim: Width of the incoming embeddings; must match
            :class:`SpeakerEmbedder`.
        num_classes: Number of training speakers.
        scale: Logit scale (inverse temperature). ArcFace typically uses 30.
        margin: Additive angular margin in radians. ArcFace typically uses
            0.25-0.5.

    ``forward(embeddings, labels)`` returns scaled logits of shape
    ``(B, num_classes)`` suitable for :func:`torch.nn.functional.cross_entropy`:

    .. math:: L_i = s \\cdot \\cos(\\theta_{y_i} + m)

    for the target class and :math:`s \\cdot \\cos\\theta_j` for the others,
    where :math:`\\theta_j` is the angle between the embedding and the
    trainable class weight :math:`W_j`. Both embeddings and weights are
    L2-normalised inside ``forward``, so the head is scale-invariant.

    The head is training-only. Verification at inference time compares
    embeddings with :func:`cosine_similarity`.
    """

    def __init__(
        self,
        emb_dim: int,
        num_classes: int,
        scale: float = DEFAULT_SCALE,
        margin: float = DEFAULT_MARGIN,
    ) -> None:
        super().__init__()
        if emb_dim <= 0:
            raise ValueError("emb_dim must be positive")
        if num_classes <= 0:
            raise ValueError("num_classes must be positive")
        if scale <= 0.0:
            raise ValueError("scale must be positive")
        if not 0.0 <= margin < math.pi:
            raise ValueError("margin must be in [0, pi)")

        self.emb_dim = emb_dim
        self.num_classes = num_classes
        self.scale = float(scale)
        self.margin = float(margin)

        self.weight = nn.Parameter(torch.empty(num_classes, emb_dim))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """Return scaled ArcFace logits of shape ``(B, num_classes)``.

        ``labels`` are int64 class indices in ``[0, num_classes)``. The margin
        is added to the angle of the ground-truth class only.
        """
        if embeddings.ndim != 2:
            raise ValueError(
                f"expected embeddings shaped (B, emb_dim), got {tuple(embeddings.shape)}"
            )
        if embeddings.shape[1] != self.emb_dim:
            raise ValueError(
                f"expected embeddings with {self.emb_dim} features, "
                f"got {embeddings.shape[1]}"
            )
        if labels.ndim != 1:
            raise ValueError(f"expected labels shaped (B,), got {tuple(labels.shape)}")
        if labels.shape[0] != embeddings.shape[0]:
            raise ValueError(
                f"expected {embeddings.shape[0]} labels, got {labels.shape[0]}"
            )
        if labels.dtype != torch.long:
            raise ValueError("labels must be int64 class indices")
        if labels.numel() > 0 and (
            int(labels.min()) < 0 or int(labels.max()) >= self.num_classes
        ):
            raise ValueError(f"labels must be in [0, {self.num_classes})")

        cosine = F.linear(
            F.normalize(embeddings, p=2, dim=1, eps=1e-12),
            F.normalize(self.weight, p=2, dim=1, eps=1e-12),
        )
        cosine = cosine.clamp(-1.0 + _COS_EPS, 1.0 - _COS_EPS)

        index = labels.view(-1, 1)
        target = torch.cos(torch.acos(cosine.gather(1, index)) + self.margin)
        logits = cosine.clone()
        logits.scatter_(1, index, target)
        return logits * self.scale

    def extra_repr(self) -> str:
        return (
            f"emb_dim={self.emb_dim}, num_classes={self.num_classes}, "
            f"scale={self.scale}, margin={self.margin}"
        )


def cosine_similarity(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Return cosine similarity for each row pair of two ``(B, D)`` tensors.

    The result has shape ``(B,)`` and lies in ``[-1, 1]``. Zero vectors map to
    a similarity of zero rather than NaN.
    """
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError(
            f"expected 2-D tensors, got {tuple(a.shape)} and {tuple(b.shape)}"
        )
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {tuple(a.shape)} vs {tuple(b.shape)}")
    return F.cosine_similarity(a, b, dim=1, eps=1e-8)


def count_parameters(model: nn.Module) -> int:
    """Return the number of trainable parameters in ``model``."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

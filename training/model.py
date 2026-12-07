"""DS-CNN binary classifier for the "banana bread" key phrase.

Architecture (see ``training-spec.md`` section 3)::

    input [B, 1, 120, 40] float32
      -> ConvStemBlock(1->16) (standard 3x3 conv -> BN -> ReLU -> 2x2 pool)
      -> 3 x DepthwiseSeparableBlock(16->32->48->64) -> [B, 64, 7, 2]
      -> AvgPool2d((3, 2), stride=(2, 2), padding=(1, 0), count_include_pad=False)
         -> [B, 64, 4, 1] (pools frequency while preserving 4 ordered time slots)
      -> Flatten (256)
      -> Linear(256, 64) -> ReLU -> Dropout(0.2) -> Linear(64, 1)
      -> raw logits [B, 1]

Using a standard 3x3 stem on the 1-channel spectrogram avoids a rank-1
bottleneck, and preserving 4 ordered temporal slots lets the classifier head
distinguish sequential phrases ("banana" -> "bread") from near-misses
("banana", "bread", "banana split").  The model has 23,153 trainable parameters
(~23 KB int8), comfortably inside the < 100k parameter / < 100 KB int8
deployment budget.
"""

from __future__ import annotations

import torch
from torch import nn

#: Feature tensor shape expected by :class:`DSCNN`, excluding the batch axis.
INPUT_SHAPE: tuple[int, int, int] = (1, 120, 40)

#: Output channels of the four depthwise-separable blocks.
CHANNELS: tuple[int, int, int, int] = (16, 32, 48, 64)

#: Width of the fully connected head.
HEAD_DIM = 64

#: Ordered temporal slots preserved by the final pooling layer before the head.
TEMPORAL_SLOTS = 4

#: Dropout probability in the fully connected head.
DROPOUT = 0.2


class ConvStemBlock(nn.Module):
    """Standard 3x3 conv -> BN -> ReLU -> 2x2 max-pool stem for 1-channel input."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        if in_channels <= 0 or out_channels <= 0:
            raise ValueError("channel counts must be positive")
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pool(self.relu(self.bn(self.conv(x))))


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


class DSCNN(nn.Module):
    """Depthwise-separable CNN that scores one 1.2 s log-mel window.

    Args:
        dropout: Dropout probability in the classifier head. Keep the default
            for deployment so the exported graph matches the trained model.

    ``forward`` returns raw logits with shape ``(B, 1)``; use
    :meth:`predict_proba` for probabilities. The model does not normalise the
    input — features are expected on the fixed dB scale from the training
    pipeline.
    """

    input_shape = INPUT_SHAPE
    channels = CHANNELS

    def __init__(self, dropout: float = DROPOUT) -> None:
        super().__init__()
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")

        self.stem = ConvStemBlock(INPUT_SHAPE[0], CHANNELS[0])
        self.blocks = nn.ModuleList()
        in_channels = CHANNELS[0]
        for out_channels in CHANNELS[1:]:
            self.blocks.append(DepthwiseSeparableBlock(in_channels, out_channels))
            in_channels = out_channels

        self.pool = nn.AvgPool2d(
            kernel_size=(3, 2),
            stride=(2, 2),
            padding=(1, 0),
            count_include_pad=False,
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(CHANNELS[-1] * TEMPORAL_SLOTS, HEAD_DIM),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(HEAD_DIM, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return raw logits of shape ``(B, 1)`` for a ``(B, 1, 120, 40)`` batch."""
        if x.ndim != 4 or x.shape[1] != INPUT_SHAPE[0]:
            raise ValueError(
                f"expected input shaped (B, {INPUT_SHAPE[0]}, "
                f"{INPUT_SHAPE[1]}, {INPUT_SHAPE[2]}), got {tuple(x.shape)}"
            )
        x = self.stem(x)
        for block in self.blocks:
            x = block(x)
        x = self.pool(x)
        return self.classifier(x)

    @torch.no_grad()
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Return the positive-class probability, shape ``(B, 1)``.

        Call ``model.eval()`` first; this method only disables gradient tracking.
        """
        return torch.sigmoid(self.forward(x))


def count_parameters(model: nn.Module) -> int:
    """Return the number of trainable parameters in ``model``."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

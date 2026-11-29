"""Encoders that turn an agent's input (an image or an attribute vector) into one vector.

Speaker and listener each build their *own* encoder. They start with different
random weights and never share parameters, so whatever they agree on has to
travel through the message, not through a shared brain.

- small:  our Level 1 CNN, 4 strided conv layers. Cheap on a laptop CPU.
- paper:  the ConvNet of Lazaridou et al. 2018 (Appendix B): 8 conv layers, 32 filters,
          3x3 kernels, strides [2, 1, 1, 2, 1, 2, 1, 2], batch norm + ReLU after each.
          About 4x the compute of `small` at 64x64 and 16x at 124x124.
- mlp:    the paper's encoder for symbolic input (Study 1): one linear layer + sigmoid.
"""

from __future__ import annotations

import math

import torch
from torch import nn

ENCODERS = ("small", "paper", "mlp")
PAPER_STRIDES = (2, 1, 1, 2, 1, 2, 1, 2)


class VisionEncoder(nn.Module):
    """4 strided conv layers (64 -> 32 -> 16 -> 8 -> 4 pixels) then a linear layer to `out_dim`."""

    def __init__(self, out_dim: int = 128, channels: int = 32, image_size: int = 64) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        in_ch = 3
        for _ in range(4):
            # Stride 2 halves the resolution each time, which keeps the network cheap on a CPU.
            layers += [nn.Conv2d(in_ch, channels, kernel_size=3, stride=2, padding=1), nn.ReLU()]
            in_ch = channels
        self.conv = nn.Sequential(*layers)
        side = _output_side(image_size, (2, 2, 2, 2))
        self.fc = nn.Linear(channels * side * side, out_dim)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """images: (..., 3, H, W) floats in [0, 1] -> (..., out_dim)."""
        lead = images.shape[:-3]
        x = self.conv(images.reshape(-1, *images.shape[-3:]))
        x = self.fc(x.flatten(start_dim=1))
        return x.reshape(*lead, -1)


class PaperConvEncoder(nn.Module):
    """The 8-layer ConvNet from Lazaridou et al. 2018, Appendix B, then a linear layer to `out_dim`.

    The paper does not say how the last feature map becomes the vector u; we flatten it and
    apply one linear layer, as in VisionEncoder.
    """

    def __init__(self, out_dim: int = 50, channels: int = 32, image_size: int = 124) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        in_ch = 3
        for stride in PAPER_STRIDES:
            layers += [nn.Conv2d(in_ch, channels, kernel_size=3, stride=stride, padding=1),
                       nn.BatchNorm2d(channels), nn.ReLU()]
            in_ch = channels
        self.conv = nn.Sequential(*layers)
        side = _output_side(image_size, PAPER_STRIDES)
        self.fc = nn.Linear(channels * side * side, out_dim)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        lead = images.shape[:-3]
        x = self.conv(images.reshape(-1, *images.shape[-3:]))
        x = self.fc(x.flatten(start_dim=1))
        return x.reshape(*lead, -1)


class SymbolEncoder(nn.Module):
    """Study 1 encoder: an attribute vector -> sigmoid(W x + b)."""

    def __init__(self, input_dim: int, out_dim: int = 50) -> None:
        super().__init__()
        self.fc = nn.Linear(input_dim, out_dim)

    def forward(self, vectors: torch.Tensor) -> torch.Tensor:
        """vectors: (..., input_dim) -> (..., out_dim)."""
        return torch.sigmoid(self.fc(vectors))


def _output_side(size: int, strides: tuple[int, ...]) -> int:
    """Side length after 3x3 convs with padding 1 and these strides."""
    for s in strides:
        size = math.ceil(size / s)
    return size


def build_encoder(
    kind: str, out_dim: int, input_shape: tuple[int, ...] = (3, 64, 64), output_sigmoid: bool = False
) -> nn.Module:
    """An encoder for inputs of `input_shape` (one item, no batch dimension).

    output_sigmoid squashes a CNN's output vector into (0, 1), like the mlp encoder's. That bounds
    the listener's dot-product scores, which otherwise grew without limit under REINFORCE in Study 2.
    """
    if output_sigmoid and kind != "mlp":
        return nn.Sequential(build_encoder(kind, out_dim, input_shape), nn.Sigmoid())
    if kind == "mlp":
        if len(input_shape) != 1:
            raise ValueError(f"the mlp encoder needs vector input, got shape {input_shape}")
        return SymbolEncoder(input_shape[0], out_dim)
    if len(input_shape) != 3 or input_shape[1] != input_shape[2]:
        raise ValueError(f"the {kind!r} encoder needs square images (3, H, H), got shape {input_shape}")
    if kind == "small":
        return VisionEncoder(out_dim=out_dim, image_size=input_shape[1])
    if kind == "paper":
        return PaperConvEncoder(out_dim=out_dim, image_size=input_shape[1])
    raise ValueError(f"unknown encoder {kind!r}; choose from {ENCODERS}")

"""A small 2D encoder-decoder CNN trained from scratch."""

import torch
from torch import nn
from torch.nn import functional as F


def conv_block(in_channels: int, out_channels: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
        nn.GroupNorm(4, out_channels),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
        nn.GroupNorm(4, out_channels),
        nn.ReLU(inplace=True),
    )


class TerrainCNN(nn.Module):
    """U-Net-style skip connections preserve terrain boundary information.

    Input: float RGB tensors [batch, 3, height, width] scaled to [0, 1].
    Output: unnormalized class scores [batch, classes, height, width].
    This is an independent baseline, not the authors' DeepLabv3+ model.
    """

    def __init__(self, num_classes: int = 12, width: int = 16):
        super().__init__()
        if width < 4 or width % 4:
            raise ValueError("width must be a positive multiple of 4")
        if num_classes < 2:
            raise ValueError("num_classes must be at least 2")
        self.encoder1 = conv_block(3, width)
        self.encoder2 = conv_block(width, width * 2)
        self.bridge = conv_block(width * 2, width * 4)
        self.decoder2 = conv_block(width * 6, width * 2)
        self.decoder1 = conv_block(width * 3, width)
        self.head = nn.Conv2d(width, num_classes, 1)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        first = self.encoder1(images)
        second = self.encoder2(F.max_pool2d(first, 2))
        middle = self.bridge(F.max_pool2d(second, 2))
        up = F.interpolate(middle, size=second.shape[-2:], mode="bilinear", align_corners=False)
        up = self.decoder2(torch.cat((up, second), dim=1))
        up = F.interpolate(up, size=first.shape[-2:], mode="bilinear", align_corners=False)
        return self.head(self.decoder1(torch.cat((up, first), dim=1)))

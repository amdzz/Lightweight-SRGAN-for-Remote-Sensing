import torch.nn as nn
from .generator import DSConv

class SeparableConvBlock(nn.Module):
    """
    Lightweight block using Depthwise-Separable Convolution.

    Structure:
        Depthwise Conv2d -> Pointwise Conv2d -> BatchNorm -> LeakyReLU

    Args:
        in_channels:  Number of input channels.
        out_channels: Number of output channels.
        kernel_size:  Kernel size for the depthwise conv.
        stride:       Stride for the depthwise conv.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride=1):
        super().__init__()
        self.conv = nn.Sequential(
            DSConv(in_channels, out_channels, kernel_size, stride=stride, padding=(kernel_size // 2)),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(0.2, inplace=True),
        )

    def forward(self, x):
        return self.conv(x)

class Discriminator(nn.Module):
    """
    Lightweight SRGAN Discriminator.

    Accepts a (B, 3, 512, 512) image and outputs a single real/fake logit
    per sample via global average pooling and a two-layer MLP head.

    Args:
        in_channels:   Channels of the input image (default: 3).
        base_channels: Base feature-map width; doubles up to 8× (default: 64).
    """

    def __init__(self, in_channels: int = 3, base_channels: int = 64):
        super().__init__()
        C = base_channels  

        def _block(in_feat: int, out_feat: int, stride: int = 1) -> SeparableConvBlock:
            return SeparableConvBlock(in_feat, out_feat, kernel_size=3, stride=stride)

        # Initial standard conv: (B, 3, 512, 512) -> (B, C, 512, 512)
        self.initial_conv = nn.Sequential(
            nn.Conv2d(in_channels, C, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
        )

        # Feature extraction body
        self.body = nn.Sequential(
            _block(C,     C,     stride=2),  # (B, C,   256, 256)
            _block(C,     C * 2),            # (B, C*2, 256, 256)
            _block(C * 2, C * 2, stride=2),  # (B, C*2, 128, 128)
            _block(C * 2, C * 4),            # (B, C*4, 128, 128)
            _block(C * 4, C * 4, stride=2),  # (B, C*4,  64,  64)
            _block(C * 4, C * 8),            # (B, C*8,  64,  64)
            _block(C * 8, C * 8, stride=2),  # (B, C*8,  32,  32)
            _block(C * 8, C * 8, stride=2),  # (B, C*8,  16,  16)
            _block(C * 8, C * 8, stride=2),  # (B, C*8,   8,   8)
        )

        # Classifier head: (B, C*8, 8, 8) -> (B, 1)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),   # (B, C*8, 1, 1)
            nn.Flatten(),                   # (B, C*8)
            nn.Linear(C * 8, 128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(128, 1),
        )

    def forward(self, x):
        x = self.initial_conv(x)
        x = self.body(x)
        x = self.head(x)
        return x

import torch
import torch.nn as nn

class DSConv(nn.Module):
    """
    Depthwise-Separable Convolution.

    Sequential:
        - 3x3 Depthwise Conv  (groups=in_channels, no bias)
        - 1x1 Pointwise Conv  (no bias)
    """

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3, stride: int = 1, padding: int = 1):
        super().__init__()
        self.conv = nn.Sequential(
            # Depthwise
            nn.Conv2d(
                in_channels, in_channels, kernel_size,
                stride=stride, padding=padding, groups=in_channels, bias=False,
            ),
            # Pointwise
            nn.Conv2d(
                in_channels, out_channels, kernel_size=1,
                stride=1, padding=0, bias=False,
            ),
        )

    def forward(self, x):
        return self.conv(x)

class CoordAtt(nn.Module):
    """
    Coordinate Attention (CA) Block.

    Encodes channel relationships along horizontal and vertical directions
    separately, then uses them as spatial attention gates.

    Args:
        in_channels: Number of input channels.
        reduction:   Channel reduction ratio for the intermediate projection.
    """

    def __init__(self, in_channels: int, reduction: int = 16):
        super().__init__()
        mip_channels = max(8, in_channels // reduction)

        self.pool_h  = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w  = nn.AdaptiveAvgPool2d((1, None))
        self.conv1   = nn.Conv2d(in_channels,   mip_channels, kernel_size=1)
        self.act     = nn.SiLU(inplace=True)
        self.conv_h  = nn.Conv2d(mip_channels,  in_channels,  kernel_size=1)
        self.conv_w  = nn.Conv2d(mip_channels,  in_channels,  kernel_size=1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        B, C, H, W = x.shape

        # Pool along each axis and concatenate
        x_h   = self.pool_h(x)                               # (B, C, H, 1)
        x_w   = self.pool_w(x).permute(0, 1, 3, 2)          # (B, C, W, 1)
        x_cat = torch.cat([x_h, x_w], dim=2)                 # (B, C, H+W, 1)

        # Shared projection
        f = self.act(self.conv1(x_cat))                       # (B, mip, H+W, 1)

        # Split and generate attention gates
        f_h, f_w = f.split([H, W], dim=2)
        g_h = self.sigmoid(self.conv_h(f_h))                 # (B, C, H, 1)
        g_w = self.sigmoid(self.conv_w(f_w.permute(0, 1, 3, 2)))  # (B, C, 1, W)

        return x * g_h * g_w

class ResBlock(nn.Module):
    """
    Residual Block with Depthwise-Separable Convolutions and Coordinate Attention.

    Structure:
        DSConv -> BN -> PReLU -> DSConv -> BN -> CoordAtt -> (+residual)

    Args:
        channels: Number of input/output channels (identity residual).
    """

    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = DSConv(channels, channels)
        self.bn1   = nn.BatchNorm2d(channels)
        self.prelu = nn.PReLU(num_parameters=channels)
        self.conv2 = DSConv(channels, channels)
        self.bn2   = nn.BatchNorm2d(channels)
        self.ca    = CoordAtt(channels)

    def forward(self, x):
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.prelu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.ca(out)
        return out + x

class Generator(nn.Module):
    """
    SRGAN-style Generator with Depthwise-Separable Residual Blocks.

    Architecture:
        Head  →  Body (N * ResBlock + skip)  →  2× Upsample * 2  →  Tail

    Args:
        in_channels:       Channels of the LR input image  (default: 3).
        out_channels:      Channels of the SR output image (default: 3).
        base_channels:     Feature-map width throughout the network (default: 64).
        n_residual_blocks: Number of residual blocks in the body (default: 16).
    """

    def __init__(
        self,
        in_channels:       int = 3,
        out_channels:      int = 3,
        base_channels:     int = 64,
        n_residual_blocks: int = 16,
    ):
        super().__init__()
        scale_factor = 2

        # shallow feature extractor
        self.head = nn.Sequential(
            nn.Conv2d(in_channels, base_channels, kernel_size=9, padding=4),
            nn.PReLU(num_parameters=base_channels),
        )

        # residual stack + post-residual conv
        self.body = nn.Sequential(*[ResBlock(base_channels) for _ in range(n_residual_blocks)])

        self.body_conv = nn.Sequential(
            DSConv(base_channels, base_channels),
            nn.BatchNorm2d(base_channels),
        )

        # two successive 2× pixel-shuffle stages
        self.upsampling = nn.Sequential(
            nn.Conv2d(base_channels, base_channels * scale_factor ** 2, kernel_size=3, padding=1),
            nn.PixelShuffle(scale_factor),
            nn.PReLU(num_parameters=base_channels),

            nn.Conv2d(base_channels, base_channels * scale_factor ** 2, kernel_size=3, padding=1),
            nn.PixelShuffle(scale_factor),
            nn.PReLU(num_parameters=base_channels),
        )

        # final projection to output image space
        self.tail = nn.Sequential(
            nn.Conv2d(base_channels, out_channels, kernel_size=9, padding=4),
            nn.Tanh(),
        )
 
    def forward(self, x):
        out1 = self.head(x)          
        out  = self.body(out1)       
        out  = self.body_conv(out)
        out  = out1 + out            
        out  = self.upsampling(out)
        out  = self.tail(out)
        return out

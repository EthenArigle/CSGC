"""Rectify each stream with channel and spatial weights from the paired features."""

import torch
import torch.nn as nn
import math

from timm.layers import trunc_normal_


class ChannelWeight(nn.Module):
    def __init__(self, dim, reduction=1):
        super(ChannelWeight, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.mlp = nn.Sequential(
            nn.Linear(dim * 4, dim * 4 // reduction),
            nn.ReLU(inplace=True),
            nn.Linear(dim * 4 // reduction, dim * 2),
            nn.Sigmoid(),
        )
        self.dim = dim

    def forward(self, x1, x2):
        B = x1.shape[0]
        x = torch.cat([x1, x2], dim=1)  # (B, 2*C, H, W)
        avg = self.avg_pool(x).view(B, -1)  # (B, 2*C)
        max = self.max_pool(x).view(B, -1)  # (B, 2*C)
        y = torch.cat([avg, max], dim=1)  # (B, 4*C)
        y = self.mlp(y).view(B, self.dim * 2, 1)
        channel_weights = y.reshape(B, 2, self.dim, 1, 1).permute(
            1, 0, 2, 3, 4
        )  # (2, B, C, 1, 1)
        return channel_weights


class SpatialWeights(nn.Module):
    """Predict one spatial weight map per stream with two pointwise convolutions."""

    def __init__(self, dim, reduction=1):
        super(SpatialWeights, self).__init__()
        self.dim = dim

        self.mlp = nn.Sequential(
            nn.Conv2d(self.dim * 2, self.dim // reduction, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(self.dim // reduction, 2, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x1, x2):
        B, _, H, W = x1.shape
        x = torch.cat([x1, x2], dim=1)  # (B, 2*C, H, W)
        spatial_weights = (
            self.mlp(x).reshape(B, 2, 1, H, W).permute(1, 0, 2, 3, 4)
        )  # (2, B, 1, H, W)
        return spatial_weights


class FeatureRectifyModule(nn.Module):
    def __init__(self, dim, reduction=1, lambda_c=0.5, lambda_s=0.5):
        super(FeatureRectifyModule, self).__init__()
        self.lambda_c = lambda_c
        self.lambda_s = lambda_s
        self.channel_weight = ChannelWeight(dim, reduction)
        self.spatial_weight = SpatialWeights(dim, reduction)
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
        elif isinstance(module, nn.LayerNorm):
            nn.init.constant_(module.bias, 0)
            nn.init.constant_(module.weight, 1.0)
        elif isinstance(module, nn.Conv2d):
            fan_out = (
                module.kernel_size[0] * module.kernel_size[1] * module.out_channels
            )
            fan_out //= module.groups
            module.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            if module.bias is not None:
                module.bias.data.zero_()

    def forward(self, x1, x2):
        channel_weights = self.channel_weight(x1, x2)
        spatial_weights = self.spatial_weight(x1, x2)
        out_x1 = (
            x1
            + self.lambda_c * channel_weights[1] * x2
            + self.lambda_s * spatial_weights[1] * x2
        )
        out_x2 = (
            x2
            + self.lambda_c * channel_weights[0] * x1
            + self.lambda_s * spatial_weights[0] * x1
        )
        return out_x1, out_x2

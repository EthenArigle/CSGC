"""Fuse the rectified RGB and depth features using cross-attention."""

import math
import torch
import torch.nn as nn
from timm.layers import trunc_normal_


class _CrossAttention(nn.Module):
    """Cross-modal attention with channel-wise context matrices."""

    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None):
        super(_CrossAttention, self).__init__()
        assert dim % num_heads == 0, "dim should be divisible by num_heads"
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = qk_scale or self.head_dim**-0.5
        self.kv1 = nn.Linear(dim, dim * 2, bias=qkv_bias)
        self.kv2 = nn.Linear(dim, dim * 2, bias=qkv_bias)

    def forward(self, x1, x2):
        B, N, C = x1.shape
        q1 = (
            x1.reshape(B, -1, self.num_heads, C // self.num_heads)
            .permute(0, 2, 1, 3)
            .contiguous()
        )
        q2 = (
            x2.reshape(B, -1, self.num_heads, C // self.num_heads)
            .permute(0, 2, 1, 3)
            .contiguous()
        )
        k1, v1 = (
            self.kv1(x1)
            .reshape(B, -1, 2, self.num_heads, C // self.num_heads)
            .permute(2, 0, 3, 1, 4)
            .contiguous()
        )
        k2, v2 = (
            self.kv2(x2)
            .reshape(B, -1, 2, self.num_heads, C // self.num_heads)
            .permute(2, 0, 3, 1, 4)
            .contiguous()
        )

        out_dtype = q1.dtype
        q1f, q2f = q1.float(), q2.float()

        k1f = torch.clamp(torch.nan_to_num(k1.float(), nan=0.0), min=-1e4, max=1e4)
        v1f = torch.clamp(torch.nan_to_num(v1.float(), nan=0.0), min=-1e4, max=1e4)
        k2f = torch.clamp(torch.nan_to_num(k2.float(), nan=0.0), min=-1e4, max=1e4)
        v2f = torch.clamp(torch.nan_to_num(v2.float(), nan=0.0), min=-1e4, max=1e4)

        def get_context(k, v, scale):
            ctx = (k.transpose(-2, -1) @ v) * scale  # (B, H, D, D)
            ctx = ctx - ctx.amax(dim=-2, keepdim=True).detach()
            ctx = ctx.softmax(dim=-2)
            if not torch.isfinite(ctx).all():
                ctx = torch.nan_to_num(ctx, nan=1.0 / ctx.shape[-2])
            return ctx

        ctx1 = get_context(k1f, v1f, self.scale)
        ctx2 = get_context(k2f, v2f, self.scale)

        x1 = (
            (q1f @ ctx2).permute(0, 2, 1, 3).reshape(B, N, C).contiguous().to(out_dtype)
        )
        x2 = (
            (q2f @ ctx1).permute(0, 2, 1, 3).reshape(B, N, C).contiguous().to(out_dtype)
        )

        return x1, x2


class _CrossPath(nn.Module):
    """Apply cross-attention to half of each projection and concatenate the other half."""

    def __init__(self, dim, reduction=1, num_heads=8, norm_layer=nn.LayerNorm):
        super(_CrossPath, self).__init__()
        rd = dim // reduction
        self.proj1 = nn.Linear(dim, rd * 2)
        self.proj2 = nn.Linear(dim, rd * 2)
        self.act1 = nn.ReLU(inplace=True)
        self.act2 = nn.ReLU(inplace=True)
        self.cross = _CrossAttention(rd, num_heads=num_heads)
        self.end1 = nn.Linear(rd * 2, dim)
        self.end2 = nn.Linear(rd * 2, dim)
        self.norm1 = norm_layer(dim, eps=1e-5)
        self.norm2 = norm_layer(dim, eps=1e-5)

    def forward(self, x1, x2):

        y1, u1 = self.act1(self.proj1(x1)).chunk(2, dim=-1)  # (B, N, rd)
        y2, u2 = self.act2(self.proj2(x2)).chunk(2, dim=-1)  # (B, N, rd)
        v1, v2 = self.cross(u1, u2)
        out1 = self.norm1(x1 + self.end1(torch.cat([y1, v1], dim=-1)))  # (B, N, C)
        out2 = self.norm2(x2 + self.end2(torch.cat([y2, v2], dim=-1)))  # (B, N, C)
        return out1, out2


class _ChannelEmbed(nn.Module):
    """Combine a linear shortcut with a convolutional embedding of the concatenated features."""

    def __init__(self, in_ch, out_ch, reduction=1, norm_layer=nn.BatchNorm2d):
        super(_ChannelEmbed, self).__init__()
        self.residual = nn.Conv2d(in_ch, out_ch, 1, bias=False)
        self.embed = nn.Sequential(
            nn.Conv2d(in_ch, out_ch // reduction, 1, bias=True),
            nn.Conv2d(
                out_ch // reduction,
                out_ch // reduction,
                3,
                stride=1,
                padding=1,
                bias=True,
            ),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch // reduction, out_ch, 1, bias=True),
            norm_layer(out_ch),
        )
        self.norm = norm_layer(out_ch)

    def forward(self, x, H, W):
        B, N, C2 = x.shape
        x = x.permute(0, 2, 1).reshape(B, C2, H, W).contiguous()
        res = self.residual(x)
        emb = self.embed(x)
        out = self.norm(res + emb)
        return out


class FeatureFusionModule(nn.Module):
    def __init__(
        self, channels: int, reduction: int = 1, num_heads: int = None, **kwargs
    ):
        super(FeatureFusionModule, self).__init__()
        if num_heads is None:
            num_heads = max(1, channels // 64)

        self.cross = _CrossPath(channels, reduction=reduction, num_heads=num_heads)
        self.ch_embed = _ChannelEmbed(channels * 2, channels, reduction=reduction)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.LayerNorm):
                nn.init.constant_(m.bias, 0)
                nn.init.constant_(m.weight, 1.0)
            elif isinstance(m, nn.Conv2d):
                fan_out = (
                    m.kernel_size[0] * m.kernel_size[1] * m.out_channels // m.groups
                )
                m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
                if m.bias is not None:
                    m.bias.data.zero_()

    def forward(
        self,
        x_rgb: torch.Tensor,  # (B, C, H, W)
        x_d: torch.Tensor,  # (B, C, H, W)
    ) -> torch.Tensor:
        B, C, H, W = x_rgb.shape

        x_rgb_seq = x_rgb.flatten(2).transpose(1, 2).contiguous()  # (B, N, C)
        x_d_seq = x_d.flatten(2).transpose(1, 2).contiguous()  # (B, N, C)
        x_rgb_out, x_d_out = self.cross(x_rgb_seq, x_d_seq)  # (B, N, C)

        merged = torch.cat([x_rgb_out, x_d_out], dim=-1)  # (B, N, 2C)

        out = self.ch_embed(merged, H, W)  # (B, C, H, W)
        return out

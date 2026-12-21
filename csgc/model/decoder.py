import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List


class SegFormerHead(nn.Module):
    """Project the four feature maps to a common width and fuse them at stage-one resolution."""

    def __init__(
        self,
        in_channels: tuple = (64, 128, 320, 512),
        embed_dim: int = 256,
        num_classes: int = 40,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.projs = nn.ModuleList([nn.Conv2d(c, embed_dim, 1) for c in in_channels])
        self.fuse = nn.Sequential(
            nn.Conv2d(embed_dim * len(in_channels), embed_dim, 1),
            nn.BatchNorm2d(embed_dim),
            nn.GELU(),
            nn.Dropout2d(dropout),
        )
        self.cls = nn.Conv2d(embed_dim, num_classes, 1)

    def forward(self, features: List[torch.Tensor]) -> torch.Tensor:
        H0, W0 = features[0].shape[2:]
        outs = []
        for proj, feat in zip(self.projs, features):
            out = proj(feat)  # (B, embed_dim, H_s, W_s)
            if out.shape[2:] != (H0, W0):
                out = F.interpolate(out, (H0, W0), mode="bilinear", align_corners=False)
            outs.append(out)
        return self.cls(self.fuse(torch.cat(outs, dim=1)))  # (B, num_classes, H0, W0)

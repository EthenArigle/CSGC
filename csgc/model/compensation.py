"""Apply fixed channel matrices stored as buffers."""

from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


class Projection(nn.Module):
    def __init__(self, d_in, d_out):
        super().__init__()
        self.d_in, self.d_out = d_in, d_out

        self.register_buffer("P0", torch.zeros(d_in, d_out))
        self.loaded = False

    def load_p0(self, npz_path, direction="rgb_to_depth"):
        path = Path(npz_path)
        with np.load(path, allow_pickle=False) as a:
            p = a["P0_" + direction]
        if p.shape != (self.d_in, self.d_out) or not np.isfinite(p).all():
            raise ValueError("Invalid fixed operator")
        self.P0.copy_(torch.from_numpy(p.copy()))
        self.loaded = True

    def forward(self, x):
        if not self.loaded:
            raise RuntimeError("Fixed operator has not been loaded")
        return (
            (x.permute(0, 2, 3, 1) @ self.P0.to(dtype=x.dtype))
            .permute(0, 3, 1, 2)
            .contiguous()
        )


def compensate_features(source, target, mask, projection):
    """Retain valid target features and project source features at missing locations."""
    valid = F.interpolate(mask.float(), size=target.shape[-2:], mode="nearest")
    mapped = projection(source)
    return valid * target + (1.0 - valid) * mapped

"""Collect paired statistics with independent, frozen pretrained encoders."""

from pathlib import Path
import numpy as np
import torch

from .encoders import build_mit_cmx_encoder
from .operators import estimate_pair


@torch.inference_mode()
def estimate(
    batches,
    pretrained,
    output,
    dataset,
    backbone,
    device="cpu",
    *,
    energy=0.9,
    ridge=0.001,
    relative=0.1,
    cap=512,
    depth_init="mean",
):
    """Estimate both operators per stage from aligned, unmasked RGB and depth batches."""
    if not pretrained or depth_init not in ("mean", "sum"):
        raise ValueError(
            "Supply pretrained MiT weights and a valid depth initialization"
        )
    name = backbone.lower().replace("-", "_")
    rgb = build_mit_cmx_encoder(name, pretrained, False)
    depth = build_mit_cmx_encoder(name, pretrained, True)
    if depth_init == "sum":
        depth.model.patch_embed1.proj.weight.copy_(
            rgb.model.patch_embed1.proj.weight.sum(1, keepdim=True)
        )
    for model in (rgb, depth):
        model.eval().requires_grad_(False).to(device)
    stats = {}
    for batch in batches:
        r = batch["rgb"].to(device)
        d = (batch["depth_gt"] if "depth_gt" in batch else batch["depth"]).to(device)
        if r.ndim != 4 or r.shape[1] != 3 or d.shape != r[:, :1].shape:
            raise ValueError("Expected aligned RGB and single-channel depth batches")
        for stage, (x, y) in enumerate(zip(rgb(r), depth(d)), 1):
            x = x.permute(0, 2, 3, 1).reshape(-1, x.shape[1]).double()
            y = y.permute(0, 2, 3, 1).reshape(-1, y.shape[1]).double()
            if stage not in stats:
                stats[stage] = [x.new_zeros(x.shape[1], x.shape[1]) for _ in range(3)]
            rr, dd, rd = stats[stage]
            rr.add_(x.T @ x)
            dd.add_(y.T @ y)
            rd.add_(x.T @ y)
    if len(stats) != 4:
        raise ValueError("Four stages of complete paired features are required")
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    report = {}
    for stage, grams in stats.items():
        arrays, report[stage] = estimate_pair(
            *(q.cpu().numpy() for q in grams),
            energy=energy,
            ridge=ridge,
            relative=relative,
            cap=cap,
        )
        np.savez(out / f"{dataset}_{name}_stage{stage}_W.npz", **arrays)
    return report

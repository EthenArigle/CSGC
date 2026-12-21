import os
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..encoders import build_mit_cmx_encoder, get_mit_channels
from ..fusion import FeatureFusionModule, FeatureRectifyModule
from .compensation import Projection, compensate_features
from .decoder import SegFormerHead

_NUM_HEADS = {64: 1, 128: 2, 320: 5, 512: 8}


class CSGC(nn.Module):
    """Apply fixed bidirectional mappings before each stage's rectification."""

    def __init__(
        self,
        subspace_dir,
        dataset,
        backbone,
        num_classes,
        embed_dim,
        rgb_pretrained=None,
        depth_pretrained=None,
    ):
        super().__init__()
        self.backbone = backbone
        channels = get_mit_channels(backbone)
        self.rgb_encoder = build_mit_cmx_encoder(
            backbone, pretrained=rgb_pretrained, is_depth=False
        )
        self.depth_encoder = build_mit_cmx_encoder(
            backbone, pretrained=depth_pretrained, is_depth=True
        )
        name = backbone.lower().replace("-", "_")
        for stage, c in enumerate(channels, 1):
            path = os.path.join(subspace_dir, f"{dataset}_{name}_stage{stage}_W.npz")
            for target, direction in (("d", "rgb_to_depth"), ("r", "depth_to_rgb")):
                op = Projection(c, c)
                op.load_p0(path, direction)
                self.add_module(f"svd{stage}_{target}", op)
        self.fuse = nn.ModuleList(
            [
                FeatureFusionModule(
                    channels[0], num_heads=_NUM_HEADS.get(channels[0], 1)
                ),
                FeatureFusionModule(
                    channels[1], num_heads=_NUM_HEADS.get(channels[1], 2)
                ),
                FeatureFusionModule(
                    channels[2], num_heads=_NUM_HEADS.get(channels[2], 4)
                ),
                FeatureFusionModule(
                    channels[3], num_heads=_NUM_HEADS.get(channels[3], 8)
                ),
            ]
        )

        self.frm = nn.ModuleList(
            [
                FeatureRectifyModule(
                    channels[0], reduction=1, lambda_c=0.5, lambda_s=0.5
                ),
                FeatureRectifyModule(
                    channels[1], reduction=1, lambda_c=0.5, lambda_s=0.5
                ),
                FeatureRectifyModule(
                    channels[2], reduction=1, lambda_c=0.5, lambda_s=0.5
                ),
                FeatureRectifyModule(
                    channels[3], reduction=1, lambda_c=0.5, lambda_s=0.5
                ),
            ]
        )

        self.seg_head = SegFormerHead(
            in_channels=channels,
            embed_dim=embed_dim,
            num_classes=num_classes,
        )

    def load_checkpoint(self, state):
        """Load an unwrapped state dict only when its operators match."""
        for key, value in self.named_buffers():
            if key.endswith(".P0") and (
                key not in state or not torch.equal(value.cpu(), state[key].cpu())
            ):
                raise ValueError(f"Operator mismatch: {key}")
        return self.load_state_dict(state, strict=True)

    def compensate(self, stage, source, target, mask, branch):
        projection = getattr(self, f"svd{stage}_{branch}")
        return compensate_features(source, target, mask, projection)

    def forward(self, rgb, depth, mask=None, mode="full", return_features=False):
        """Process pre-masked inputs with a B x 1 x H x W target mask in missing modes."""
        if mode != "full" and (mask is None or mask.shape != rgb[:, :1].shape):
            raise ValueError("Expected a target validity mask of shape B x 1 x H x W")
        rgb_in = rgb
        depth_in = depth
        outs = []
        rgb_feats = []
        depth_feats = []

        for stage_idx in range(4):
            rgb_feat = self.rgb_encoder.forward_stage(rgb_in, stage_idx)

            depth_feat = self.depth_encoder.forward_stage(depth_in, stage_idx)

            if mode == "depth_missing":
                depth_feat = self.compensate(
                    stage_idx + 1, rgb_feat, depth_feat, mask, "d"
                )
            elif mode == "rgb_missing":
                rgb_feat = self.compensate(
                    stage_idx + 1, depth_feat, rgb_feat, mask, "r"
                )
            elif mode != "full":
                raise ValueError(f"Unsupported mode={mode}")

            if return_features:
                rgb_feats.append(rgb_feat)
                depth_feats.append(depth_feat)

            rgb_feat, depth_feat = self.frm[stage_idx](rgb_feat, depth_feat)
            fused = self.fuse[stage_idx](rgb_feat, depth_feat)
            outs.append(fused)

            rgb_in, depth_in = rgb_feat, depth_feat

        logits = self.seg_head(outs)
        logits = F.interpolate(
            logits, rgb.shape[2:], mode="bilinear", align_corners=False
        )
        output = {"seg_logits": logits}
        if return_features:
            output["rgb_feats"] = rgb_feats
            output["depth_feats"] = depth_feats
        return output

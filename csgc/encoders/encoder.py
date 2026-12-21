"""Stage-wise MiT encoder for RGB and single-channel depth."""

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from .mit import MIT_MODEL_FACTORY

MIT_CHANNELS = {
    "mit_b0": [32, 64, 160, 256],
    "mit_b1": [64, 128, 320, 512],
    "mit_b2": [64, 128, 320, 512],
    "mit_b3": [64, 128, 320, 512],
    "mit_b4": [64, 128, 320, 512],
    "mit_b5": [64, 128, 320, 512],
}


def get_mit_channels(backbone):
    return MIT_CHANNELS[backbone.lower().replace("-", "_")]


class CMXMITEncoder(nn.Module):
    """Expose each MiT stage separately for cross-modal interaction."""

    def __init__(
        self,
        backbone: str,
        pretrained: str | Path | None = None,
        is_depth: bool = False,
    ) -> None:
        super().__init__()

        self.backbone = backbone.lower().replace("-", "_")
        if self.backbone not in MIT_MODEL_FACTORY:
            available = ", ".join(sorted(MIT_MODEL_FACTORY))
            raise ValueError(
                f"Unsupported MiT backbone {self.backbone!r}. "
                f"Available backbones: {available}"
            )

        self.model = MIT_MODEL_FACTORY[self.backbone](pretrained=False)

        pretrained_patch_loaded = False
        if pretrained:
            checkpoint = torch.load(
                str(pretrained), map_location="cpu", weights_only=True
            )
            state = _extract_state_dict(checkpoint)
            state = _normalize_state_dict_keys(state)

            pretrained_patch_loaded = "patch_embed1.proj.weight" in state
            incompatible = self.model.load_state_dict(state, strict=False)

            if incompatible.missing_keys:
                raise ValueError(
                    f"Incomplete encoder weights: {incompatible.missing_keys[:5]}"
                )
        if is_depth:
            _adapt_first_layer_to_depth(
                self.model,
                use_loaded_rgb_weights=pretrained_patch_loaded,
            )

    def forward_stage(self, x: torch.Tensor, stage_idx: int) -> torch.Tensor:
        patch_embed, blocks, norm = _get_stage_modules(self.model, stage_idx)

        x, height, width = patch_embed(x)
        for block in blocks:
            x = block(x, height, width)
        x = norm(x)

        batch_size = x.shape[0]
        x = x.reshape(batch_size, height, width, -1).permute(0, 3, 1, 2).contiguous()
        return x

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        outputs = []
        for stage_idx in range(4):
            x = self.forward_stage(x, stage_idx)
            outputs.append(x)
        return outputs


def build_mit_cmx_encoder(
    backbone: str,
    pretrained: str | Path | None = None,
    is_depth: bool = False,
) -> nn.Module:
    return CMXMITEncoder(
        backbone=backbone,
        pretrained=pretrained,
        is_depth=is_depth,
    )


def _extract_state_dict(checkpoint: Any) -> Mapping[str, torch.Tensor]:
    """Extract a state dict from common checkpoint container formats."""

    if not isinstance(checkpoint, Mapping):
        raise TypeError(
            "The MiT checkpoint must be a state-dict mapping or contain one; "
            f"got {type(checkpoint).__name__}."
        )

    for key in ("state_dict", "model_state_dict", "model"):
        candidate = checkpoint.get(key)
        if isinstance(candidate, Mapping):
            return candidate

    if all(isinstance(key, str) for key in checkpoint):
        return checkpoint

    raise TypeError("Could not find a valid model state dict in the checkpoint.")


def _normalize_state_dict_keys(
    state: Mapping[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Remove common wrappers from checkpoint parameter names."""

    normalized: dict[str, torch.Tensor] = {}
    prefixes = ("module.", "model.", "backbone.", "encoder.")

    for original_key, value in state.items():
        key = original_key
        changed = True
        while changed:
            changed = False
            for prefix in prefixes:
                if key.startswith(prefix):
                    key = key[len(prefix) :]
                    changed = True
                    break
        normalized[key] = value

    return normalized


def _get_stage_modules(model: nn.Module, stage_idx: int):
    if stage_idx == 0:
        return model.patch_embed1, model.block1, model.norm1
    if stage_idx == 1:
        return model.patch_embed2, model.block2, model.norm2
    if stage_idx == 2:
        return model.patch_embed3, model.block3, model.norm3
    if stage_idx == 3:
        return model.patch_embed4, model.block4, model.norm4
    raise ValueError(f"Invalid stage_idx={stage_idx}; expected an integer from 0 to 3.")


def _adapt_first_layer_to_depth(
    model: nn.Module,
    use_loaded_rgb_weights: bool,
) -> None:
    """Replace the three-channel patch projection with a one-channel layer."""

    old = model.patch_embed1.proj
    if old.in_channels != 3:
        raise ValueError(
            "Expected patch_embed1.proj to have three input channels before "
            f"depth adaptation, got {old.in_channels}."
        )

    new = nn.Conv2d(
        in_channels=1,
        out_channels=old.out_channels,
        kernel_size=old.kernel_size,
        stride=old.stride,
        padding=old.padding,
        dilation=old.dilation,
        groups=old.groups,
        bias=old.bias is not None,
        padding_mode=old.padding_mode,
        device=old.weight.device,
        dtype=old.weight.dtype,
    )

    with torch.no_grad():
        if use_loaded_rgb_weights:
            new.weight.copy_(old.weight.mean(dim=1, keepdim=True))
        else:
            nn.init.kaiming_normal_(new.weight, mode="fan_out", nonlinearity="relu")

        if new.bias is not None:
            if old.bias is not None:
                new.bias.copy_(old.bias)
            else:
                new.bias.zero_()

    model.patch_embed1.proj = new

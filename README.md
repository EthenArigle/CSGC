# Cross-Modal Subspace-Guided Feature Compensation for Missing-Modality RGB-D Semantic Segmentation

CSGC fits two fixed channel mappings at each of four encoder stages using complete, registered RGB-D training pairs. During segmentation, each mapping fills missing target features before cross-modal rectification. Segmentation gradients propagate through the fixed mapping to the source encoder.

## Qualitative results on DeLiVER

The first three columns show the RGB image, depth map, and ground truth. The last three compare CSGC predictions using both modalities, RGB alone, and depth alone. Yellow dashed boxes highlight regions where the predictions differ across input conditions.

[![CSGC segmentation on DeLiVER in cloudy, foggy, rainy, sunny, nighttime, underexposed, and overexposed scenes](assets/deliver/qualitative.png)](assets/deliver/qualitative.pdf)

[View the full figure (PDF)](assets/deliver/qualitative.pdf)

## Repository layout

```text
CSGC/
├── assets/
│   └── deliver/
│       ├── qualitative.png
│       └── qualitative.pdf
├── csgc/
│   ├── __init__.py
│   ├── estimate.py            # Paired feature extraction and operator export
│   ├── operators/
│   │   ├── __init__.py
│   │   ├── subspace.py        # Candidate bases
│   │   ├── selection.py       # Whitened alignment and source selection
│   │   └── ridge.py           # Bidirectional ridge fit
│   ├── encoders/
│   │   ├── __init__.py
│   │   ├── mit.py             # Mix Transformer backbones
│   │   └── encoder.py         # Stage outputs and depth input adaptation
│   ├── fusion/
│   │   ├── __init__.py
│   │   ├── rectification.py   # Feature rectification
│   │   └── attention.py       # Cross-modal fusion
│   └── model/
│       ├── __init__.py
│       ├── compensation.py    # Fixed projection and spatial replacement, Eq. (14)
│       ├── network.py         # Four-stage segmentation network
│       └── decoder.py         # Multi-scale prediction head
├── .gitignore
├── README.md
└── requirements.txt
```

## Setup

Use Python 3.10 or later. From the repository root, run `python -m pip install -r requirements.txt`. The examples use caller-provided tensors, a complete-pair iterator, and pretrained MiT weights. Dataset readers, experiment configurations, mask sampling, and the training loop are external to this package.

## Offline estimation

Each batch in `complete_batches` must contain aligned float32 tensors `rgb` of shape (B, 3, H, W) and `depth` of shape (B, 1, H, W). If supplied, `depth_gt` takes precedence over `depth`. Use the same normalization as the segmentation model. Disable augmentation and simulated missingness, and use a fixed sample order.

```python
from csgc.estimate import estimate

weights = "mit_b5.pth"
operator_dir = "operators/nyuv2"
report = estimate(
    complete_batches, weights, operator_dir, "nyuv2", "mit_b5",
    device="cuda", depth_init="mean",
)
```

## Segmentation

```python
import torch.nn.functional as F
from csgc.model import CSGC

model = CSGC(
    operator_dir, "nyuv2", "mit_b5", num_classes=40, embed_dim=768,
    rgb_pretrained=weights, depth_pretrained=weights,
).to("cuda")
model.train()
masked_depth = depth * valid
out = model(rgb, masked_depth, valid, mode="depth_missing")
loss = F.cross_entropy(out["seg_logits"], labels, ignore_index=255)
loss.backward()
```

Place tensors on the model device. Labels are int64 with shape (B, H, W). Use one mode per batch. Apply the target mask to the normalized input before calling the network.

| Mode | RGB | Depth | Mask argument |
| --- | --- | --- | --- |
| `full` | Original | Original | Omit |
| `depth_missing` | Original | Masked | Depth mask |
| `rgb_missing` | Masked | Original | RGB mask |


## Acknowledgments

The implementation uses the MiT backbone and decoder design from [SegFormer](https://github.com/NVlabs/SegFormer), rectification and fusion based on [CMX](https://github.com/huaaaliu/RGBX_Semantic_Segmentation/blob/main/models/net_utils.py), and layers from [timm](https://github.com/huggingface/pytorch-image-models).
Thanks for contributions!

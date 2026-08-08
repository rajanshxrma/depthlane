"""Pretrained monocular depth model loading.

DepthLane runs MiDaS-small (Ranftl et al., "Towards Robust Monocular Depth
Estimation: Mixing Datasets for Zero-Shot Cross-Dataset Transfer", 2020),
loaded via ``torch.hub`` from ``intel-isl/MiDaS``. We do not train this
network from scratch -- see the README's "How It Works" section for exactly
what is pretrained vs. what this project adds (scale/shift calibration and
evaluation against real KITTI ground truth).

MiDaS-small backbone: EfficientNet-Lite3, ~21.3M parameters, ~118MB of
combined checkpoint weight (backbone + depth head) fetched once via
torch.hub and cached under ``~/.cache/torch/hub``.
"""
from __future__ import annotations

import torch


def get_device() -> torch.device:
    """Prefer Apple Silicon MPS, fall back to CPU. No CUDA path -- this
    project targets a local Apple Silicon Mac, not a CUDA machine."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_midas_small(device: torch.device | None = None):
    """Load the pretrained MiDaS-small model and its matching preprocessing
    transform. Returns (model, transform), model already in eval mode and
    moved to `device`."""
    if device is None:
        device = get_device()
    model = torch.hub.load("intel-isl/MiDaS", "MiDaS_small", trust_repo=True)
    model.to(device)
    model.eval()
    transforms = torch.hub.load("intel-isl/MiDaS", "transforms", trust_repo=True)
    return model, transforms.small_transform

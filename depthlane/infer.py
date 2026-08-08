"""Single-image forward pass through the pretrained depth model."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


@torch.no_grad()
def predict_disparity(model, transform, image_rgb: np.ndarray, device: torch.device) -> np.ndarray:
    """Run MiDaS on one RGB image, return an inverse-depth ("disparity") map
    resampled back to the original image resolution.

    image_rgb: (H, W, 3) uint8 array.
    Returns: (H, W) float32 array. Larger values = closer to the camera.
    This is *not* metric depth -- MiDaS is a scale-and-shift-invariant
    predictor, so absolute meters require the calibration step in
    depthlane.evaluate before any metric comparison against ground truth.
    """
    h, w = image_rgb.shape[:2]
    batch = transform(image_rgb).to(device)
    prediction = model(batch)
    prediction = F.interpolate(
        prediction.unsqueeze(1),
        size=(h, w),
        mode="bicubic",
        align_corners=False,
    ).squeeze()
    return prediction.detach().cpu().numpy().astype(np.float32)

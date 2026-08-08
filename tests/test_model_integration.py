"""Integration test: a real forward pass through the real pretrained model.

This is the "integration" layer of DepthLane's three-layer test suite. It
downloads (or reuses the local torch.hub cache of) the actual MiDaS-small
weights and runs a real image through the real network, checking that the
output is a correctly-shaped depth map. This does NOT run in CI -- CI has
no GPU/MPS and we don't want every CI run downloading ~118MB of weights
from a third-party mirror. Run it locally with:

    pytest tests/test_model_integration.py -m local
"""
import numpy as np
import pytest

from depthlane.data import load_kitti_val
from depthlane.infer import predict_disparity
from depthlane.model import get_device, load_midas_small

pytestmark = pytest.mark.local


def test_real_model_forward_pass_produces_correctly_shaped_depth_map(kitti_parquet_path):
    samples = load_kitti_val(kitti_parquet_path, limit=1)
    s = samples[0]

    device = get_device()
    model, transform = load_midas_small(device)
    disp = predict_disparity(model, transform, s.image, device)

    assert disp.shape == s.image.shape[:2]
    assert disp.dtype == np.float32
    assert np.isfinite(disp).all()
    # MiDaS's disparity output should not be degenerate (e.g. all zeros)
    assert disp.std() > 0


def test_real_model_forward_pass_varies_with_input():
    """Sanity check that the model is actually doing something input-
    dependent, not just returning a constant map regardless of the image."""
    device = get_device()
    model, transform = load_midas_small(device)

    rng = np.random.default_rng(0)
    img_a = rng.integers(0, 255, size=(200, 400, 3), dtype=np.uint8)
    img_b = rng.integers(0, 255, size=(200, 400, 3), dtype=np.uint8)

    disp_a = predict_disparity(model, transform, img_a, device)
    disp_b = predict_disparity(model, transform, img_b, device)

    assert disp_a.shape == (200, 400)
    assert not np.allclose(disp_a, disp_b)

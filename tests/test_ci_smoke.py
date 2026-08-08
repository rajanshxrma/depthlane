"""CI-only smoke test: a tiny CPU-only forward pass on a synthetic-shaped
tensor, exercising the real shape-handling code path in depthlane.infer
without downloading the real ~118MB MiDaS weights or needing MPS/GPU.

This is deliberately NOT presented as a real depth prediction -- the
"model" here is a stand-in callable returning a fixed-shape random tensor,
and the input image is random noise. It only proves that
depthlane.infer.predict_disparity correctly resizes a network's raw output
back to the original image resolution, which is the one piece of that
function's logic that's meaningful to check without the real network.
The real model (real MiDaS-small weights) is exercised by
tests/test_model_integration.py, which runs locally, not in CI --
see README Development section for why.
"""
import numpy as np
import torch

from depthlane.infer import predict_disparity


class _TinyStandInModel:
    """Callable stand-in for a depth network: takes a (1, 3, h, w) tensor,
    returns a (1, h//8, w//8) tensor of made-up values, same interface
    shape convention as the real MiDaS forward pass."""

    def __call__(self, batch: torch.Tensor) -> torch.Tensor:
        n, _, h, w = batch.shape
        torch.manual_seed(0)
        return torch.rand(n, max(h // 8, 1), max(w // 8, 1))


def _tiny_stand_in_transform(image_rgb: np.ndarray) -> torch.Tensor:
    """Stand-in for MiDaS's real preprocessing transform: just resizes to a
    fixed synthetic shape and adds a batch dim. Content is not meaningful."""
    return torch.rand(1, 3, 64, 96)


def test_predict_disparity_resizes_stand_in_output_to_input_resolution():
    image_rgb = np.zeros((181, 273, 3), dtype=np.uint8)  # arbitrary, non-square, synthetic
    device = torch.device("cpu")

    disp = predict_disparity(_TinyStandInModel(), _tiny_stand_in_transform, image_rgb, device)

    assert disp.shape == (181, 273)
    assert disp.dtype == np.float32
    assert np.isfinite(disp).all()


def test_predict_disparity_handles_square_and_small_inputs():
    device = torch.device("cpu")
    for h, w in [(32, 32), (10, 500), (500, 10)]:
        image_rgb = np.zeros((h, w, 3), dtype=np.uint8)
        disp = predict_disparity(_TinyStandInModel(), _tiny_stand_in_transform, image_rgb, device)
        assert disp.shape == (h, w)

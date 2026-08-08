"""Standard monocular depth estimation metrics.

Implements the metric set used by Eigen et al. (2014) and adopted by nearly
every monocular depth paper since (Godard et al. 2017/2019, Ranftl et al.
2020 / MiDaS). All functions operate on 1-D arrays of *valid* depth values
only -- callers are expected to have already applied a validity mask (KITTI
LiDAR ground truth is sparse, so most pixels have no ground truth at all).
"""
from __future__ import annotations

import numpy as np


def abs_rel(gt: np.ndarray, pred: np.ndarray) -> float:
    """Mean absolute relative error: mean(|gt - pred| / gt)."""
    return float(np.mean(np.abs(gt - pred) / gt))


def sq_rel(gt: np.ndarray, pred: np.ndarray) -> float:
    """Mean squared relative error: mean((gt - pred)^2 / gt)."""
    return float(np.mean(((gt - pred) ** 2) / gt))


def rmse(gt: np.ndarray, pred: np.ndarray) -> float:
    """Root mean squared error in the same units as depth (meters)."""
    return float(np.sqrt(np.mean((gt - pred) ** 2)))


def rmse_log(gt: np.ndarray, pred: np.ndarray) -> float:
    """RMSE computed in log-depth space."""
    return float(np.sqrt(np.mean((np.log(gt) - np.log(pred)) ** 2)))


def delta_threshold(gt: np.ndarray, pred: np.ndarray, power: int = 1) -> float:
    """Fraction of pixels where max(gt/pred, pred/gt) < 1.25**power.

    power=1 -> delta1 (the headline "accuracy" metric), power=2 -> delta2,
    power=3 -> delta3. Higher is better, max 1.0.
    """
    thresh = np.maximum(gt / pred, pred / gt)
    return float(np.mean(thresh < (1.25 ** power)))


def compute_all_metrics(gt: np.ndarray, pred: np.ndarray) -> dict:
    """Compute the full standard metric set for one array of valid pixels.

    gt, pred must be same-shape 1-D (or broadcastable) arrays of strictly
    positive real depth values in meters. Returns a plain dict of floats.
    """
    if gt.shape != pred.shape:
        raise ValueError(f"gt and pred shape mismatch: {gt.shape} vs {pred.shape}")
    if gt.size == 0:
        raise ValueError("cannot compute metrics on an empty array")
    if np.any(gt <= 0) or np.any(pred <= 0):
        raise ValueError("depth values must be strictly positive (mask invalid pixels first)")
    return {
        "abs_rel": abs_rel(gt, pred),
        "sq_rel": sq_rel(gt, pred),
        "rmse": rmse(gt, pred),
        "rmse_log": rmse_log(gt, pred),
        "delta1": delta_threshold(gt, pred, 1),
        "delta2": delta_threshold(gt, pred, 2),
        "delta3": delta_threshold(gt, pred, 3),
        "n_valid_px": int(gt.size),
    }


def least_squares_scale_shift(pred_disp: np.ndarray, gt_disp: np.ndarray) -> tuple[float, float]:
    """Solve for scalar (scale, shift) minimizing ||scale*pred + shift - gt||^2.

    This is the standard alignment used to evaluate *relative* / affine-
    invariant depth predictors (MiDaS-style networks predict inverse depth
    up to an unknown global scale and shift) against metric ground truth,
    per Ranftl et al., "Towards Robust Monocular Depth Estimation" (2020).
    Solved in closed form via the normal equations on the valid pixels only.
    """
    if pred_disp.shape != gt_disp.shape:
        raise ValueError("pred_disp and gt_disp shape mismatch")
    a = np.stack([pred_disp, np.ones_like(pred_disp)], axis=-1)  # (N, 2)
    # normal equations: (A^T A) x = A^T b
    ata = a.T @ a
    atb = a.T @ gt_disp
    scale, shift = np.linalg.solve(ata, atb)
    return float(scale), float(shift)


def median_scale(pred: np.ndarray, gt: np.ndarray) -> float:
    """Median-scaling factor used as a simpler alternative alignment.

    ratio = median(gt) / median(pred). Multiplying pred by this ratio
    matches its median to the ground truth's median (Zhou et al. 2017,
    Godard et al. 2017 "monodepth" protocol).
    """
    return float(np.median(gt) / np.median(pred))

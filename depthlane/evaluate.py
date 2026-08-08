"""End-to-end DepthLane evaluation pipeline.

Loads the real KITTI val subset, runs the pretrained MiDaS-small model on
each image, calibrates each prediction's unknown scale/shift against the
real sparse LiDAR ground truth, computes standard depth metrics, and writes
a JSON report plus a handful of qualitative example images (including the
project's honest failure-mode finding).

Run as: python -m depthlane.evaluate
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from depthlane.data import depth_range_mask, load_kitti_val
from depthlane.infer import predict_disparity
from depthlane.metrics import compute_all_metrics, least_squares_scale_shift
from depthlane.model import get_device, load_midas_small

DEPTH_BINS = [
    ("near_0_10m", 0.0, 10.0),
    ("mid_10_25m", 10.0, 25.0),
    ("far_25_80m", 25.0, 80.0),
]

EPS = 1e-6


def calibrate_and_predict_depth(disp: np.ndarray, gt_depth: np.ndarray, mask: np.ndarray):
    """Align MiDaS's scale/shift-ambiguous disparity to the real ground
    truth using the valid LiDAR pixels only, then invert to metric depth
    for the *entire* image (so the calibrated prediction can be visualized
    and sliced by depth range afterward)."""
    gt_disp = 1.0 / np.clip(gt_depth, EPS, None)
    scale, shift = least_squares_scale_shift(disp[mask], gt_disp[mask])
    aligned_disp = scale * disp + shift
    aligned_disp = np.clip(aligned_disp, EPS, None)
    pred_depth = 1.0 / aligned_disp
    return pred_depth, scale, shift


def run_evaluation(parquet_path: str, out_dir: str, limit: int | None = None, save_qualitative: int = 3):
    t0 = time.time()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    qual_dir = out_dir / "qualitative"
    qual_dir.mkdir(parents=True, exist_ok=True)

    device = get_device()
    model, transform = load_midas_small(device)
    samples = load_kitti_val(parquet_path, limit=limit)

    per_image = []
    all_gt_by_bin = {name: [] for name, _, _ in DEPTH_BINS}
    all_pred_by_bin = {name: [] for name, _, _ in DEPTH_BINS}
    all_gt = []
    all_pred = []

    for s in samples:
        disp = predict_disparity(model, transform, s.image, device)
        pred_depth, scale, shift = calibrate_and_predict_depth(disp, s.depth, s.mask)

        gt_valid = s.depth[s.mask]
        pred_valid = pred_depth[s.mask]
        m = compute_all_metrics(gt_valid, pred_valid)
        m["index"] = s.index
        m["kitti_path"] = s.kitti_path
        m["scale"] = scale
        m["shift"] = shift
        per_image.append(m)

        all_gt.append(gt_valid)
        all_pred.append(pred_valid)

        for name, lo, hi in DEPTH_BINS:
            bin_mask = depth_range_mask(s.depth, s.mask, lo, hi)
            if bin_mask.sum() > 0:
                all_gt_by_bin[name].append(s.depth[bin_mask])
                all_pred_by_bin[name].append(pred_depth[bin_mask])

    overall_gt = np.concatenate(all_gt)
    overall_pred = np.concatenate(all_pred)
    overall_metrics = compute_all_metrics(overall_gt, overall_pred)

    range_breakdown = {}
    for name, _, _ in DEPTH_BINS:
        if all_gt_by_bin[name]:
            g = np.concatenate(all_gt_by_bin[name])
            p = np.concatenate(all_pred_by_bin[name])
            range_breakdown[name] = compute_all_metrics(g, p)
        else:
            range_breakdown[name] = None

    # honest failure-mode finding: rank images by AbsRel, save the worst ones
    worst = sorted(per_image, key=lambda m: m["abs_rel"], reverse=True)[:save_qualitative]
    best = sorted(per_image, key=lambda m: m["abs_rel"])[:save_qualitative]
    _save_qualitative_examples(samples, worst, model, transform, device, qual_dir, tag="worst")
    _save_qualitative_examples(samples, best, model, transform, device, qual_dir, tag="best")

    report = {
        "project": "DepthLane",
        "model": "MiDaS_small (intel-isl/MiDaS, EfficientNet-Lite3 backbone, pretrained, not fine-tuned)",
        "dataset": {
            "name": "KITTI Eigen-split val subset",
            "source": "https://huggingface.co/datasets/WyettZ/kitti-raw-depth (val-00000-of-00001.parquet)",
            "note": "Real KITTI raw RGB frames with real Velodyne LiDAR-derived sparse depth ground truth. Not the full KITTI raw dataset (which requires site registration); this is a pre-derived val split mirror. See README Data section.",
            "n_images": len(samples),
            "mean_valid_pixel_fraction": float(np.mean([s.mask.mean() for s in samples])),
        },
        "device_used_for_inference": str(device),
        "calibration": "per-image least-squares scale+shift alignment of predicted disparity to real sparse ground-truth inverse depth (Ranftl et al. 2020 protocol), inverted to metric depth before computing metrics",
        "overall_metrics": overall_metrics,
        "depth_range_breakdown": range_breakdown,
        "per_image_metrics": per_image,
        "qualitative_examples": {
            "worst_abs_rel": [{"index": m["index"], "kitti_path": m["kitti_path"], "abs_rel": m["abs_rel"]} for m in worst],
            "best_abs_rel": [{"index": m["index"], "kitti_path": m["kitti_path"], "abs_rel": m["abs_rel"]} for m in best],
        },
        "runtime_seconds": round(time.time() - t0, 1),
    }

    report_path = out_dir / "report.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    return report


def _colorize_depth(depth: np.ndarray, vmin=None, vmax=None) -> np.ndarray:
    """Simple matplotlib-free depth colorization (inferno-ish) for saving
    qualitative PNGs without adding a matplotlib dependency."""
    d = depth.copy()
    vmin = np.percentile(d, 1) if vmin is None else vmin
    vmax = np.percentile(d, 99) if vmax is None else vmax
    d = np.clip((d - vmin) / max(vmax - vmin, 1e-6), 0, 1)
    # cheap 3-stop colormap: dark blue -> orange -> yellow
    r = np.clip(1.5 * d, 0, 1)
    g = np.clip(1.5 * d - 0.5, 0, 1)
    b = np.clip(1.0 - 1.5 * d, 0, 1)
    rgb = np.stack([r, g, b], axis=-1)
    return (rgb * 255).astype(np.uint8)


def _save_qualitative_examples(samples, metric_list, model, transform, device, qual_dir: Path, tag: str):
    from PIL import Image

    by_index = {s.index: s for s in samples}
    for m in metric_list:
        s = by_index[m["index"]]
        disp = predict_disparity(model, transform, s.image, device)
        pred_depth, _, _ = calibrate_and_predict_depth(disp, s.depth, s.mask)

        depth_vis = _colorize_depth(pred_depth)
        gt_vis = np.zeros_like(depth_vis)
        gt_vis[s.mask] = _colorize_depth(s.depth, vmin=s.depth[s.mask].min(), vmax=s.depth[s.mask].max())[s.mask]

        stacked = np.concatenate([s.image, depth_vis, gt_vis], axis=0)
        out_path = qual_dir / f"{tag}_idx{m['index']:04d}_absrel{m['abs_rel']:.3f}.png"
        Image.fromarray(stacked).save(out_path, optimize=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--parquet", default="data_cache/kitti_val.parquet")
    parser.add_argument("--out", default="results")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--save-qualitative", type=int, default=3)
    args = parser.parse_args()

    report = run_evaluation(args.parquet, args.out, limit=args.limit, save_qualitative=args.save_qualitative)
    print(json.dumps(report["overall_metrics"], indent=2))
    print(f"wrote {args.out}/report.json")

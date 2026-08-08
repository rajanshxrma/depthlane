"""KITTI validation-split loading and preprocessing.

The dataset used by this project is a 77-image subset of the KITTI Eigen
"val" split, mirrored on Hugging Face at ``WyettZ/kitti-raw-depth``
(``data/val-00000-of-00001.parquet``, ~73MB). Each row holds:

  image  -- PNG bytes of the left color camera frame (KITTI ``image_02``)
  depth  -- (H, W) float32 array, LiDAR-derived depth in meters (0 = no
            return at that pixel; KITTI's raw point cloud only covers
            roughly 10-20% of pixels once projected into the camera frame)
  mask   -- (H, W) bool array, True where ``depth`` is a valid LiDAR return
  path   -- original KITTI raw path, e.g.
            ``data/kitti/raw/2011_09_26/2011_09_26_drive_0113_sync/...``

Nothing here is synthetic: the depth values come from KITTI's Velodyne
HDL-64E LiDAR scans, projected into the camera image and interpolated by
the original KITTI depth-completion/prediction benchmark pipeline. See the
README's Data section for how this subset was chosen and verified.
"""
from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image


@dataclass
class Sample:
    index: int
    kitti_path: str
    image: np.ndarray  # (H, W, 3) uint8 RGB
    depth: np.ndarray  # (H, W) float32 meters, 0 where invalid
    mask: np.ndarray  # (H, W) bool, True where depth is a valid LiDAR return


def decode_image_bytes(image_cell: dict) -> np.ndarray:
    """Decode a HF-style {'bytes': ..., 'path': ...} image cell to an RGB array."""
    img = Image.open(io.BytesIO(image_cell["bytes"])).convert("RGB")
    return np.array(img)


def stack_ragged(arr) -> np.ndarray:
    """Parquet round-trips 2-D float/bool arrays as ragged object arrays of
    1-D rows. np.stack restores the real (H, W) array."""
    return np.stack(arr)


def load_kitti_val(parquet_path: str | Path, limit: int | None = None) -> list[Sample]:
    """Load the KITTI val subset from the cached parquet file.

    limit: if given, only load the first N rows (useful for fast tests).
    """
    import pandas as pd  # local import: pandas/pyarrow are a heavy dep only needed here

    df = pd.read_parquet(parquet_path)
    if limit is not None:
        df = df.iloc[:limit]

    samples = []
    for _, row in df.iterrows():
        image = decode_image_bytes(row["image"])
        depth = stack_ragged(row["depth"]).astype(np.float32)
        mask = stack_ragged(row["mask"]).astype(bool)
        samples.append(
            Sample(
                index=int(row["index"]),
                kitti_path=str(row["path"]),
                image=image,
                depth=depth,
                mask=mask,
            )
        )
    return samples


def depth_range_mask(depth: np.ndarray, mask: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Combine the validity mask with a [lo, hi) depth-range band, used for
    the near/mid/far breakdown ablation."""
    return mask & (depth >= lo) & (depth < hi)

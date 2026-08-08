"""Fetch the real KITTI val subset used by DepthLane.

Downloads a single ~73MB parquet file (77 real KITTI images + real
Velodyne-LiDAR-derived depth ground truth + validity masks) from a public,
no-login-required Hugging Face dataset mirror, and caches it at
data_cache/kitti_val.parquet (gitignored -- not committed to the repo).

Source dataset: https://huggingface.co/datasets/WyettZ/kitti-raw-depth
See the README's Data section for why this mirror was used instead of
KITTI's own site (which requires registration for the full raw dataset).
"""
import sys
import urllib.request
from pathlib import Path

URL = "https://huggingface.co/datasets/WyettZ/kitti-raw-depth/resolve/main/data/val-00000-of-00001.parquet"
OUT_PATH = Path(__file__).resolve().parent.parent / "data_cache" / "kitti_val.parquet"
EXPECTED_APPROX_BYTES = 76_000_000  # ~73MB


def main():
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    if OUT_PATH.exists() and OUT_PATH.stat().st_size > 1_000_000:
        print(f"already have {OUT_PATH} ({OUT_PATH.stat().st_size / 1e6:.1f}MB), skipping download")
        return

    print(f"downloading {URL}")
    print(f"-> {OUT_PATH} (~73MB, real KITTI RGB + real LiDAR depth ground truth)")

    def _report(block_num, block_size, total_size):
        downloaded = block_num * block_size
        pct = min(100, downloaded * 100 // max(total_size, 1))
        sys.stdout.write(f"\r  {pct}% ({downloaded / 1e6:.1f}MB)")
        sys.stdout.flush()

    urllib.request.urlretrieve(URL, OUT_PATH, reporthook=_report)
    print()
    size = OUT_PATH.stat().st_size
    print(f"done: {size / 1e6:.1f}MB")


if __name__ == "__main__":
    main()

"""Shared test fixtures / markers.

DepthLane's three test layers have different environment requirements:

  unit        -- pure Python/numpy, always runs (tests/test_metrics.py,
                 tests/test_data.py)
  ci_smoke    -- CPU-only, no downloads, no dataset (tests/test_ci_smoke.py)
  local       -- needs the real pretrained MiDaS weights (downloaded via
                 torch.hub on first use, ~118MB) and/or the real KITTI
                 val parquet (data_cache/kitti_val.parquet, ~73MB, fetched
                 by scripts/download_data.py). These are skipped
                 automatically when the required file isn't present, which
                 is always true in CI and true locally until you've run the
                 download script. See README Development section.
"""
import os
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PARQUET = REPO_ROOT / "data_cache" / "kitti_val.parquet"


def pytest_configure(config):
    config.addinivalue_line("markers", "local: requires real downloaded model weights and/or dataset")


@pytest.fixture(scope="session")
def kitti_parquet_path():
    path = Path(os.environ.get("DEPTHLANE_PARQUET", DEFAULT_PARQUET))
    if not path.exists():
        pytest.skip(
            f"real KITTI val parquet not found at {path} -- run "
            "`python scripts/download_data.py` first (see README Development)"
        )
    return path

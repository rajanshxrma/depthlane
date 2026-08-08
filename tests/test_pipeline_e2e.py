"""End-to-end test: the full pipeline runs on a small real sample and
produces a real report. Local-only (see tests/conftest.py) -- needs the
real KITTI parquet and the real pretrained weights.
"""
import json

import numpy as np
import pytest

from depthlane.evaluate import run_evaluation

pytestmark = pytest.mark.local


def test_pipeline_runs_on_small_sample_and_writes_valid_report(tmp_path, kitti_parquet_path):
    out_dir = tmp_path / "results"
    report = run_evaluation(str(kitti_parquet_path), str(out_dir), limit=4, save_qualitative=1)

    # report.json was actually written and is valid JSON
    report_path = out_dir / "report.json"
    assert report_path.exists()
    with open(report_path) as f:
        on_disk = json.load(f)
    assert on_disk["overall_metrics"]["abs_rel"] == pytest.approx(report["overall_metrics"]["abs_rel"])

    # sane, real-valued metrics -- not NaN, not fabricated placeholders
    m = report["overall_metrics"]
    for key in ["abs_rel", "sq_rel", "rmse", "rmse_log"]:
        assert np.isfinite(m[key])
        assert m[key] >= 0
    for key in ["delta1", "delta2", "delta3"]:
        assert 0.0 <= m[key] <= 1.0

    assert report["dataset"]["n_images"] == 4
    assert len(report["per_image_metrics"]) == 4

    # qualitative example images were actually written to disk
    qual_dir = out_dir / "qualitative"
    saved = list(qual_dir.glob("*.png"))
    assert len(saved) > 0

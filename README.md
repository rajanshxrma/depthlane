# DepthLane

DepthLane evaluates pretrained MiDaS-small on 77 KITTI driving images with sparse Velodyne depth. Even after each prediction is aligned to its own LiDAR reference, only 3.1% of valid pixels in the 25–80 m range meet the `δ < 1.25` threshold, compared with 81.1% within 10 m. [Evaluation report](results/report.json)

![KITTI RGB image above its calibrated MiDaS depth map and sparse LiDAR reference](results/qualitative/worst_idx0049_absrel0.268.png)

The panels show RGB, calibrated prediction, and sparse LiDAR depth, from top to bottom. In this frame the parked car and nearby foliage blend into a broad depth band. The panels use independent color ranges. [More examples](results/qualitative)

## From relative depth to meters

[MiDaS-small](https://github.com/intel-isl/MiDaS) from Ranftl et al. estimates relative inverse depth from one RGB image. The [evaluator](depthlane/evaluate.py) fits a scale and shift by least squares between the predicted values and LiDAR inverse depth at valid pixels, separately for each image. It applies that fit across the image and inverts the result to meters. The reported errors therefore measure depth after alignment with reference points in the same scene. The fit depends on LiDAR at evaluation time.

The evaluation uses the 77-image validation Parquet from the [WyettZ KITTI raw depth mirror](https://huggingface.co/datasets/WyettZ/kitti-raw-depth), a small Eigen-style subset of left-camera frames paired with projected Velodyne depth. LiDAR covers about 9.3% of pixels per image on average. [Loader and depth masks](depthlane/data.py)

| Reference range | AbsRel | RMSE (m) | δ < 1.25 | Valid pixels |
|---|---:|---:|---:|---:|
| 0–10 m | 0.163 | 1.94 | 81.1% | 1,325,489 |
| 10–25 m | 0.160 | 3.99 | 75.4% | 1,553,576 |
| 25–80 m | 0.525 | 26.04 | 3.1% | 185,966 |
| Overall | 0.183 | 7.13 | 73.5% | 3,065,031 |

The threshold counts a pixel when the larger of prediction/reference and reference/prediction is below 1.25. The report includes SqRel, log RMSE, the higher ratio thresholds, and the fitted coefficients for each image. The numbers describe this subset and this pretrained checkpoint. [Metrics](depthlane/metrics.py)

## Regenerate the depth report

Run from the repository root with Python 3.10 or newer. The first evaluation fetches MiDaS-small through PyTorch Hub. Inference uses MPS when available and CPU otherwise. The download script caches the roughly 73 MB validation file under `data_cache/`.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_data.py
python -m depthlane.evaluate
```

The evaluator writes `results/report.json` and saves the three lowest- and three highest-AbsRel examples by default. `pytest -m "not local"` runs the metric and loader tests and the CPU resizing smoke test without the dataset or model weights. After downloading the dataset, `pytest` also covers pretrained inference and the end-to-end evaluator. [CI](.github/workflows/ci.yml)

If you found this useful, consider starring the repo. It helps other people find it.

[MIT license](LICENSE)

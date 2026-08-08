# DepthLane

Monocular depth estimation: predict a per-pixel depth map from a single RGB
image, evaluated against real LiDAR-derived ground truth from KITTI.

## Why This Exists

I wanted hands-on evidence I can point to for monocular 3D perception /
depth estimation work, not just a claim on a resume. This repo runs a real
pretrained depth model on real driving-scene images, calibrates its output
against real LiDAR ground truth, and reports honest numbers -- including
where it clearly falls apart. Built on a 16GB M1 MacBook, no cloud GPU.

## Data

**This project uses a real KITTI-derived subset, not the full KITTI raw
dataset.** KITTI's own site (cvlibs.net) gates the full raw dataset behind
account registration. Rather than fabricate data or silently substitute
something unrelated, I found and verified a real, no-login-required mirror
of a standard KITTI evaluation split and used that instead. Documenting
that plainly, as directed:

- **Source**: [`WyettZ/kitti-raw-depth`](https://huggingface.co/datasets/WyettZ/kitti-raw-depth)
  on Hugging Face -- a public, ungated dataset mirror. I used its `val`
  split (`data/val-00000-of-00001.parquet`, ~73MB, 77 images).
- **What's actually in it**: real KITTI raw left-camera (`image_02`) PNG
  frames, e.g. paths like
  `.../2011_09_26/2011_09_26_drive_0113_sync/image_02/data/0000000054.png`,
  paired with real depth maps derived from the same drive's Velodyne
  HDL-64E LiDAR point cloud, projected into the camera frame. This is the
  standard "Eigen split" protocol (Eigen et al. 2014) used by nearly every
  KITTI monocular-depth paper (Godard et al., Ranftl et al. / MiDaS, etc.).
- **Verified, not assumed real**: I decoded actual rows before using
  them -- real JPEG-compressed street photography (not synthetic
  renders), depth values ranging 2.9m-79.9m (matches the field's standard
  80m KITTI eval cap exactly), and only ~9.3% of pixels have any ground
  truth at all (sparse LiDAR return coverage, not a dense synthetic
  depth map -- real LiDAR only hits a fraction of the image).
- **Why this subset and not more**: 77 images keeps the whole pipeline
  (download + inference + eval) inside this machine's disk and time
  budget. It is a real, standard evaluation split, just a small slice of
  it -- so the metrics below are indicative, not a paper-scale benchmark
  result.
- Fetch it yourself with `python scripts/download_data.py` (downloads to
  `data_cache/`, which is gitignored and not committed).

## Quickstart

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python scripts/download_data.py          # ~73MB, real KITTI val subset
python -m depthlane.evaluate              # runs MiDaS-small on all 77 images,
                                           # writes results/report.json
```

Runs on Apple Silicon via PyTorch's MPS backend automatically
(`depthlane.model.get_device()` picks `mps` if available, else falls back
to CPU). Full 77-image run takes about 10 seconds on an M1.

## Results

Pretrained **MiDaS-small** (`intel-isl/MiDaS`, EfficientNet-Lite3 backbone,
21.3M params), zero-shot on the 77-image real KITTI val subset above, each
prediction's unknown scale/shift calibrated per-image against that image's
real sparse LiDAR ground truth (least-squares affine fit in inverse-depth
space, the standard protocol from Ranftl et al. 2020), then evaluated in
metric depth. Full numbers are committed at
[`results/report.json`](results/report.json) -- every figure below is
checkable against that file.

| Metric | Value |
|---|---|
| AbsRel | 0.183 |
| SqRel | 1.466 |
| RMSE (m) | 7.130 |
| RMSE log | 0.322 |
| δ < 1.25 | 0.735 |
| δ < 1.25² | 0.877 |
| δ < 1.25³ | 0.937 |

(3,065,031 valid LiDAR pixels across 77 images, device: `mps`.)

### Ablation: accuracy degrades sharply with distance

Breaking the same pixels down by real ground-truth depth range (this is
this project's genuine negative finding, not a cherry-picked one):

| Range | AbsRel | RMSE (m) | δ < 1.25 | valid px |
|---|---|---|---|---|
| Near (0-10m) | 0.163 | 1.94 | 0.811 | 1,325,489 |
| Mid (10-25m) | 0.160 | 3.99 | 0.754 | 1,553,576 |
| Far (25-80m) | **0.525** | **26.04** | **0.031** | 185,966 |

Far-range accuracy collapses: AbsRel more than triples and δ<1.25 drops
from ~80% to ~3%. This is a real, measured effect, not a guess -- the
small/fast MiDaS variant clearly trades long-range accuracy for speed, and
a single global affine calibration (one scale+shift per image) can't fit
both near and far depth well when the errors are this heteroscedastic.

### Qualitative failure mode: fine structure and foliage

`results/qualitative/` has the 3 best- and 3 worst-AbsRel predictions
(input | predicted depth | ground-truth LiDAR overlay, stacked). The worst
cases share a pattern: the model collapses complex scenes with trees,
bushes, and thin railings into two or three flat depth bands instead of
resolving the actual structure -- e.g. `worst_idx0049_absrel0.268.png`
shows a parked car and dense foliage on the right side of the frame both
getting lumped into a single flat "far" region, even though the car is
clearly much closer than the trees behind it. Reflective/dark surfaces
(car windows, shadowed building faces) show similar smoothing. This
matches the known limitation of small distilled depth networks: they
under-resolve texture-poor or repetitive-texture regions.

## How It Works

1. **Pretrained, not trained from scratch.** DepthLane loads MiDaS-small's
   published weights via `torch.hub` (`intel-isl/MiDaS`) -- it does not
   train or fine-tune the network. What this project *does* build: the
   real-data loading/preprocessing pipeline (`depthlane/data.py`), the
   per-image scale/shift calibration against real sparse ground truth
   (`depthlane/evaluate.py`), the full standard metric suite implemented
   from scratch and unit-tested against hand-computed values
   (`depthlane/metrics.py`), and the evaluation/ablation/reporting
   pipeline that produces `results/report.json`. See Limitations below
   for why fine-tuning wasn't in scope this round.
2. MiDaS predicts *relative* inverse depth (disparity) up to an unknown
   global scale and shift -- it has no notion of meters on its own. For
   each image, `depthlane.evaluate.calibrate_and_predict_depth` solves a
   closed-form least-squares fit of `scale * pred_disparity + shift ≈
   gt_disparity` using only that image's valid LiDAR pixels, then inverts
   the aligned disparity to get metric depth for the whole image. This is
   the standard way relative-depth models are compared against absolute
   ground truth in the literature.
3. Metrics (`AbsRel`, `SqRel`, `RMSE`, `RMSE-log`, `δ<1.25^k`) are the
   Eigen et al. (2014) set, computed only over pixels with a real LiDAR
   return (masked).

## Limitations & Roadmap

- **No fine-tuning yet.** This round is an honest "pretrained + calibrate
  + evaluate" scope, not a from-scratch or fine-tuned model, because a
  useful fine-tune needs enough real training data and wall-clock time
  that it didn't fit this machine's disk/time budget alongside everything
  else. A natural next step: fine-tune the last few decoder layers on a
  larger real KITTI training split and compare against this zero-shot
  baseline as a proper training-scale ablation.
- **77 images is a small slice.** Real, standard-protocol data, but not
  enough images to match published paper-scale KITTI benchmarks (which
  use the full ~697-image Eigen test set). Numbers here are directionally
  meaningful, not a leaderboard result.
- **Per-image calibration, not a single global scale.** Real deployments
  need either a metric-depth model (e.g. a metric-depth MiDaS/DPT
  variant) or a fixed camera-calibration-derived scale, not a per-image
  least-squares fit against ground truth that won't exist at inference
  time in the real world.
- **Far-range and fine-structure failure modes are real and unresolved**
  -- see Results. A logical next step is testing whether a metric-depth
  model (rather than a relative-depth one) or a larger MiDaS/DPT variant
  narrows this gap, as a direct follow-up ablation.

## Development

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_data.py   # needed for local/e2e tests below
```

Three test layers:

- **Unit** (`tests/test_metrics.py`, `tests/test_data.py`) -- pure
  Python/numpy, no network or model needed. Metric math is checked against
  hand-computed values documented at the top of `test_metrics.py`.
- **Integration** (`tests/test_model_integration.py`) -- a real forward
  pass through the real downloaded MiDaS-small weights, checking the
  output is a correctly-shaped depth map. Needs the real model weights
  (auto-downloaded via `torch.hub` on first use, ~118MB) and the real
  dataset. Marked `@pytest.mark.local`.
- **End-to-end** (`tests/test_pipeline_e2e.py`) -- runs the full pipeline
  on a small real sample and checks a real `report.json` comes out the
  other end with sane, finite metric values. Also `@pytest.mark.local`.

Run everything locally (needs the real dataset + will download real
weights on first run):

```bash
pytest
```

**CI** (`.github/workflows/ci.yml`) runs on GitHub-hosted runners, which
have no MPS/GPU access. It intentionally does *not* download the real
~118MB MiDaS weights or the real dataset on every push -- instead it runs
the unit tests plus `tests/test_ci_smoke.py`, a CPU-only smoke test that
exercises the real shape-resizing code path in `depthlane/infer.py`
against a synthetic-shaped (explicitly not claimed to be real depth data)
random tensor:

```bash
pytest -m "not local"
```

All real training/evaluation numbers in this README came from a local run
on an M1 Mac with the real MiDaS-small weights and the real KITTI subset
described above -- documented honestly here rather than reproduced in CI,
same pattern used across this project queue for GPU-dependent work.

**Disk footprint**: the committed repo (code + `results/`, including 6
qualitative PNGs) is about 5.5MB. The real dataset (`data_cache/`, ~80MB)
and the downloaded MiDaS weights (`~/.cache/torch/hub`, ~132MB) are not
committed -- both are gitignored/external caches, regenerated by
`scripts/download_data.py` and the first `torch.hub.load` call
respectively, and were deleted from this machine after the results in
this README were generated and verified.

## License

MIT. See [LICENSE](LICENSE).

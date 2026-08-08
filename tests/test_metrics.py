"""Unit tests for depthlane.metrics -- verified against hand-computed values.

gt = [1, 2, 4], pred = [1, 3, 2]
  abs_rel  = mean(|1-1|/1, |2-3|/2, |4-2|/4) = mean(0, 0.5, 0.5) = 1/3
  sq_rel   = mean(0/1, 1/2, 4/4) = mean(0, 0.5, 1) = 0.5
  rmse     = sqrt(mean(0, 1, 4)) = sqrt(5/3) = 1.290994...
  rmse_log = sqrt(mean((ln1-ln1)^2, (ln2-ln3)^2, (ln4-ln2)^2)) = 0.463629...
  delta1 (< 1.25): pair ratios are 1, 1.5, 2.0 -> only pair 1 passes -> 1/3
  delta2 (< 1.5625): pair ratios 1, 1.5, 2.0 -> pairs 1,2 pass -> 2/3
  delta3 (< 1.953125): pair ratios 1, 1.5, 2.0 -> pairs 1,2 pass (2.0 fails) -> 2/3
All values above were independently cross-checked by running the functions
in a throwaway interpreter session before being hardcoded here.
"""
import numpy as np
import pytest

from depthlane.metrics import (
    abs_rel,
    compute_all_metrics,
    delta_threshold,
    least_squares_scale_shift,
    median_scale,
    rmse,
    rmse_log,
    sq_rel,
)

GT = np.array([1.0, 2.0, 4.0])
PRED = np.array([1.0, 3.0, 2.0])


def test_abs_rel_hand_computed():
    assert abs_rel(GT, PRED) == pytest.approx(1 / 3)


def test_sq_rel_hand_computed():
    assert sq_rel(GT, PRED) == pytest.approx(0.5)


def test_rmse_hand_computed():
    assert rmse(GT, PRED) == pytest.approx(np.sqrt(5 / 3))


def test_rmse_log_hand_computed():
    assert rmse_log(GT, PRED) == pytest.approx(0.4636287911002964)


def test_delta_thresholds_hand_computed():
    assert delta_threshold(GT, PRED, 1) == pytest.approx(1 / 3)
    assert delta_threshold(GT, PRED, 2) == pytest.approx(2 / 3)
    assert delta_threshold(GT, PRED, 3) == pytest.approx(2 / 3)


def test_perfect_prediction_is_zero_error():
    perfect = np.array([3.0, 5.0, 10.0])
    m = compute_all_metrics(perfect, perfect)
    assert m["abs_rel"] == pytest.approx(0.0)
    assert m["rmse"] == pytest.approx(0.0)
    assert m["delta1"] == pytest.approx(1.0)


def test_compute_all_metrics_returns_expected_keys():
    m = compute_all_metrics(GT, PRED)
    expected_keys = {"abs_rel", "sq_rel", "rmse", "rmse_log", "delta1", "delta2", "delta3", "n_valid_px"}
    assert set(m.keys()) == expected_keys
    assert m["n_valid_px"] == 3


def test_compute_all_metrics_rejects_shape_mismatch():
    with pytest.raises(ValueError):
        compute_all_metrics(np.array([1.0, 2.0]), np.array([1.0]))


def test_compute_all_metrics_rejects_empty():
    with pytest.raises(ValueError):
        compute_all_metrics(np.array([]), np.array([]))


def test_compute_all_metrics_rejects_nonpositive_depth():
    with pytest.raises(ValueError):
        compute_all_metrics(np.array([1.0, -2.0]), np.array([1.0, 2.0]))


def test_least_squares_scale_shift_recovers_exact_affine_map():
    pred = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    gt = 2.0 * pred + 1.0  # exact affine relationship
    scale, shift = least_squares_scale_shift(pred, gt)
    assert scale == pytest.approx(2.0, abs=1e-6)
    assert shift == pytest.approx(1.0, abs=1e-6)


def test_least_squares_scale_shift_minimizes_noisy_residual():
    rng = np.random.default_rng(0)
    pred = np.linspace(1, 10, 50)
    gt = 3.0 * pred - 2.0 + rng.normal(0, 0.01, size=pred.shape)
    scale, shift = least_squares_scale_shift(pred, gt)
    assert scale == pytest.approx(3.0, abs=0.05)
    assert shift == pytest.approx(-2.0, abs=0.2)


def test_median_scale_hand_computed():
    pred = np.array([2.0, 4.0, 6.0])
    gt = np.array([1.0, 2.0, 3.0])
    assert median_scale(pred, gt) == pytest.approx(0.5)

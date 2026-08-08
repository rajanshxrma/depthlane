"""Unit tests for depthlane.data preprocessing helpers.

These use small in-memory fixtures constructed by the test itself (a tiny
PNG encoded on the fly, small ragged arrays) purely to exercise the decode
and reshape logic -- they are NOT presented as real KITTI data anywhere.
The real KITTI-derived dataset is loaded and evaluated by
depthlane.evaluate against the parquet file documented in the README.
"""
import io

import numpy as np
import pytest
from PIL import Image

from depthlane.data import decode_image_bytes, depth_range_mask, stack_ragged


def _make_test_png_bytes(w=8, h=4, color=(10, 20, 30)):
    img = Image.new("RGB", (w, h), color=color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_decode_image_bytes_roundtrip():
    png_bytes = _make_test_png_bytes(w=8, h=4, color=(10, 20, 30))
    arr = decode_image_bytes({"bytes": png_bytes, "path": None})
    assert arr.shape == (4, 8, 3)
    assert arr.dtype == np.uint8
    # every pixel should be the fill color we encoded
    assert (arr == np.array([10, 20, 30], dtype=np.uint8)).all()


def test_stack_ragged_restores_2d_shape():
    # parquet round-trips a (3, 4) float array as an object array of 3 rows
    rows = np.empty(3, dtype=object)
    rows[0] = np.array([1.0, 2.0, 3.0, 4.0])
    rows[1] = np.array([5.0, 6.0, 7.0, 8.0])
    rows[2] = np.array([9.0, 10.0, 11.0, 12.0])
    out = stack_ragged(rows)
    assert out.shape == (3, 4)
    np.testing.assert_array_equal(out[1], [5.0, 6.0, 7.0, 8.0])


def test_stack_ragged_restores_2d_bool_mask():
    rows = np.empty(2, dtype=object)
    rows[0] = np.array([True, False, True])
    rows[1] = np.array([False, False, True])
    out = stack_ragged(rows)
    assert out.shape == (2, 3)
    assert out.dtype == bool
    assert out[0, 1] == False  # noqa: E712


def test_depth_range_mask_selects_only_band_and_valid_pixels():
    depth = np.array([[1.0, 5.0, 15.0], [30.0, 0.0, 8.0]])
    mask = np.array([[True, True, True], [True, False, True]])
    band = depth_range_mask(depth, mask, 0.0, 10.0)
    expected = np.array([[True, True, False], [False, False, True]])
    np.testing.assert_array_equal(band, expected)


def test_depth_range_mask_excludes_invalid_even_if_in_range():
    depth = np.array([5.0, 5.0])
    mask = np.array([True, False])
    band = depth_range_mask(depth, mask, 0.0, 10.0)
    np.testing.assert_array_equal(band, [True, False])

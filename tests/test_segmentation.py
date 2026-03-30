"""Tests for the image segmentation pipeline."""

import numpy as np
import cv2

from src.segmentation import (
    to_numpy,
    preprocess_image,
    find_symbol_contours,
    group_strokes,
    extract_segment,
    segment_equation,
    _overlap_x,
    _merge_boxes,
    _horizontal_gap,
)
import config


def _make_test_image(symbols, spacing=50):
    """Create a synthetic test image with white symbols on black background."""
    width = spacing * len(symbols) + 60
    img = np.zeros((80, width, 3), dtype=np.uint8)
    for i, char in enumerate(symbols):
        x = 20 + i * spacing
        cv2.putText(img, char, (x, 55), cv2.FONT_HERSHEY_SIMPLEX,
                     1.5, (255, 255, 255), 3)
    return img


# ── to_numpy ───────────────────────────────────────────────────────────────────


def test_to_numpy_bgr():
    img = np.zeros((32, 32, 3), dtype=np.uint8)
    assert to_numpy(img).shape == (32, 32, 3)


def test_to_numpy_grayscale():
    img = np.zeros((32, 32), dtype=np.uint8)
    assert to_numpy(img).shape == (32, 32, 3)


def test_to_numpy_rgba():
    img = np.zeros((32, 32, 4), dtype=np.uint8)
    assert to_numpy(img).shape == (32, 32, 3)


def test_to_numpy_pil():
    from PIL import Image
    pil = Image.new("RGB", (32, 32), color=(0, 0, 0))
    assert to_numpy(pil).shape == (32, 32, 3)


def test_to_numpy_invalid_raises():
    import pytest
    with pytest.raises(TypeError):
        to_numpy(42)


# ── preprocess_image ───────────────────────────────────────────────────────────


def test_preprocess_black_on_white_produces_white_foreground():
    img = np.full((64, 64, 3), 255, dtype=np.uint8)
    img[20:44, 28:36] = 0
    binary = preprocess_image(img)
    ink_ratio = np.mean(binary > 0)
    assert 0.01 < ink_ratio < 0.3


def test_preprocess_white_on_black_canvas_like_input():
    img = np.zeros((64, 64, 3), dtype=np.uint8)
    img[20:44, 28:36] = 255
    binary = preprocess_image(img)
    ink_ratio = np.mean(binary > 0)
    assert 0.01 < ink_ratio < 0.3


def test_preprocess_returns_binary():
    img = _make_test_image(["3", "+", "5"])
    binary = preprocess_image(img)
    assert binary.ndim == 2
    assert set(np.unique(binary)).issubset({0, 255})


# ── find_symbol_contours ──────────────────────────────────────────────────────


def test_finds_contours():
    img = _make_test_image(["3", "+", "5"])
    binary = preprocess_image(img)
    boxes = find_symbol_contours(binary)
    assert len(boxes) >= 2


def test_filters_noise():
    binary = np.zeros((100, 100), dtype=np.uint8)
    binary[10, 10] = 255  # single pixel
    boxes = find_symbol_contours(binary)
    assert len(boxes) == 0


def test_relative_size_filter():
    """Tiny speck next to real symbols should be filtered by relative size."""
    binary = np.zeros((100, 200), dtype=np.uint8)
    # Draw a large symbol
    cv2.rectangle(binary, (10, 10), (50, 60), 255, -1)
    # Draw a tiny speck
    binary[80, 150] = 255
    binary[81, 150] = 255
    binary[80, 151] = 255
    binary[81, 151] = 255
    boxes = find_symbol_contours(binary)
    # The tiny speck area is 4 pixels, well below 10% of the large box area
    assert all(b[2] * b[3] > 10 for b in boxes)


# ── stroke grouping ───────────────────────────────────────────────────────────


def test_no_merge_needed():
    boxes = [(10, 10, 20, 30), (50, 10, 20, 30), (90, 10, 20, 30)]
    assert len(group_strokes(boxes)) == 3


def test_merge_vertically_stacked():
    # Two boxes with high horizontal overlap (like '=')
    boxes = [(10, 10, 30, 5), (10, 25, 30, 5)]
    assert len(group_strokes(boxes)) == 1


def test_empty_list():
    assert group_strokes([]) == []


def test_single_box():
    assert group_strokes([(10, 10, 20, 20)]) == [(10, 10, 20, 20)]


def test_sorted_left_to_right():
    boxes = [(90, 10, 20, 30), (10, 10, 20, 30), (50, 10, 20, 30)]
    result = group_strokes(boxes)
    xs = [b[0] for b in result]
    assert xs == sorted(xs)


# ── overlap helpers ────────────────────────────────────────────────────────────


def test_full_overlap():
    assert _overlap_x((10, 0, 30, 10), (10, 20, 30, 10)) == 1.0


def test_no_overlap():
    assert _overlap_x((0, 0, 10, 10), (50, 0, 10, 10)) == 0.0


def test_partial_overlap():
    ratio = _overlap_x((0, 0, 20, 10), (10, 0, 20, 10))
    assert 0 < ratio < 1


def test_merge_boxes():
    assert _merge_boxes((10, 10, 20, 20), (25, 5, 20, 30)) == (10, 5, 35, 30)


def test_horizontal_gap_positive():
    assert _horizontal_gap((0, 0, 10, 10), (20, 0, 10, 10)) == 10


def test_horizontal_gap_overlap():
    assert _horizontal_gap((0, 0, 20, 10), (10, 0, 20, 10)) < 0


# ── extract_segment ────────────────────────────────────────────────────────────


def test_extract_shape():
    binary = np.ones((100, 100), dtype=np.uint8) * 255
    seg = extract_segment(binary, (10, 10, 30, 30))
    assert seg.shape == (config.IMG_SIZE, config.IMG_SIZE, 1)


def test_extract_normalized():
    binary = np.ones((100, 100), dtype=np.uint8) * 128
    seg = extract_segment(binary, (10, 10, 30, 30))
    assert seg.min() >= 0.0
    assert seg.max() <= 1.0


def test_extract_out_of_bounds():
    binary = np.zeros((100, 100), dtype=np.uint8)
    seg = extract_segment(binary, (200, 200, 10, 10))
    assert seg.shape == (config.IMG_SIZE, config.IMG_SIZE, 1)


# ── segment_equation (integration) ────────────────────────────────────────────


def test_segment_end_to_end():
    img = _make_test_image(["2", "+", "3"], spacing=50)
    segments, boxes, viz = segment_equation(img)
    assert len(segments) >= 1
    assert len(boxes) == len(segments)
    assert viz.shape[2] == 3


def test_segment_empty_image():
    empty = np.zeros((100, 200, 3), dtype=np.uint8)
    segments, boxes, viz = segment_equation(empty)
    assert len(segments) == 0
    assert len(boxes) == 0

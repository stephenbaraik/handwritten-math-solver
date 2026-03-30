"""Tests for the inference engine (unit tests that don't require a trained model)."""

import sys, os
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.inference import _is_plus_like, _looks_like_slash
import config


def _make_plus_segment() -> np.ndarray:
    """Create a 32x32 segment that looks like a '+' sign."""
    img = np.zeros((32, 32), dtype=np.float32)
    # Horizontal bar
    img[14:18, 6:26] = 1.0
    # Vertical bar
    img[6:26, 14:18] = 1.0
    return img.reshape(32, 32, 1)


def _make_slash_segment() -> np.ndarray:
    """Create a 32x32 segment that looks like a '/' slash."""
    img = np.zeros((32, 32), dtype=np.float32)
    for i in range(24):
        y = 4 + i
        x = 24 - i
        img[y, max(0, x):min(32, x + 3)] = 1.0
    return img.reshape(32, 32, 1)


def _make_digit_segment() -> np.ndarray:
    """Create a 32x32 segment that looks like a digit (blob)."""
    import cv2
    img = np.zeros((32, 32), dtype=np.uint8)
    cv2.circle(img, (16, 16), 10, 255, -1)
    return (img.astype(np.float32) / 255.0).reshape(32, 32, 1)


class TestIsPlusLike:
    def test_plus_shape_detected(self):
        segment = _make_plus_segment()
        assert _is_plus_like(segment) is True

    def test_slash_not_plus(self):
        segment = _make_slash_segment()
        assert _is_plus_like(segment) is False

    def test_empty_not_plus(self):
        segment = np.zeros((32, 32, 1), dtype=np.float32)
        assert _is_plus_like(segment) is False

    def test_none_returns_false(self):
        assert _is_plus_like(None) is False


class TestLooksLikeSlash:
    def test_slash_detected(self):
        segment = _make_slash_segment()
        assert _looks_like_slash(segment) is True

    def test_plus_not_slash(self):
        segment = _make_plus_segment()
        assert _looks_like_slash(segment) is False

    def test_empty_not_slash(self):
        segment = np.zeros((32, 32, 1), dtype=np.float32)
        assert _looks_like_slash(segment) is False

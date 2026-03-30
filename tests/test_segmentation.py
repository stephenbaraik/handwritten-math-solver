import numpy as np

from src.segmentation import preprocess_image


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

"""
Image Segmentation Pipeline.

Takes a raw image of a handwritten equation and extracts individual symbol
regions (ROIs), sorted left-to-right, each resized to 32x32 for classification.

Pipeline:
    1. Grayscale conversion
    2. Gaussian blur
    3. Adaptive / Otsu binarization (white foreground, black background)
    4. Morphological dilation to connect broken strokes
    5. Contour detection
    6. Bounding box extraction & noise filtering
    7. Stroke grouping (merge multi-component symbols like = and ÷)
    8. Left-to-right sorting
    9. ROI extraction, padding to square, resize to 32x32, normalize
"""

import cv2
import numpy as np
from PIL import Image

import sys, os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


# ── Preprocessing ──────────────────────────────────────────────────────────────


def to_numpy(image) -> np.ndarray:
    """Convert various image types to a numpy BGR array."""
    if isinstance(image, str):
        img = cv2.imread(image)
        if img is None:
            raise FileNotFoundError(f"Cannot read image: {image}")
        return img
    if isinstance(image, Image.Image):
        img = np.array(image.convert("RGB"))
        return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    if isinstance(image, np.ndarray):
        if image.ndim == 2:
            return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        if image.shape[2] == 4:  # RGBA
            return cv2.cvtColor(image, cv2.COLOR_RGBA2BGR)
        return image
    raise TypeError(f"Unsupported image type: {type(image)}")


def preprocess_image(image) -> np.ndarray:
    """
    Convert image to a binary mask (white foreground on black background).

    Uses a multi-strategy approach:
      1. CLAHE for contrast normalization (handles uneven lighting)
      2. Otsu binarization as primary
      3. Adaptive thresholding as fallback when Otsu produces poor results
      4. Auto-polarity correction for white-on-black inputs (canvas)
      5. Morphological opening to remove small noise specks
    """
    bgr = to_numpy(image)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    # CLAHE: normalize contrast across the image (handles shadows, uneven lighting)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
    enhanced = clahe.apply(gray)

    # Gaussian blur to reduce noise
    blurred = cv2.GaussianBlur(enhanced, (5, 5), 0)

    # Primary: Otsu binarization
    _, binary_otsu = cv2.threshold(
        blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU,
    )

    # Fallback: Adaptive thresholding for images with uneven backgrounds
    binary_adaptive = cv2.adaptiveThreshold(
        blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, blockSize=15, C=8,
    )

    # Choose method: if Otsu produces too few or too many foreground pixels,
    # use adaptive thresholding instead
    otsu_ratio = float(np.mean(binary_otsu > 0))
    if otsu_ratio < 0.01 or otsu_ratio > 0.6:
        binary = binary_adaptive
    else:
        binary = binary_otsu

    # Auto-correct polarity for white-on-black inputs (e.g., canvas).
    white_ratio = float(np.mean(binary > 0))
    if white_ratio > 0.5:
        binary = 255 - binary

    # Morphological opening: remove isolated noise pixels while preserving strokes
    open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, open_kernel)

    # Median blur for remaining salt-and-pepper noise
    binary = cv2.medianBlur(binary, 3)

    return binary


def dilate_strokes(binary: np.ndarray) -> np.ndarray:
    """
    Apply morphological dilation to connect nearby strokes.
    Helps merge components of multi-stroke symbols (=, ÷, i, etc.)
    """
    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (config.DILATION_KERNEL_SIZE, config.DILATION_KERNEL_SIZE)
    )
    return cv2.dilate(binary, kernel, iterations=config.DILATION_ITERATIONS)


# ── Contour Detection ─────────────────────────────────────────────────────────


def find_symbol_contours(binary: np.ndarray) -> list:
    """
    Find bounding rectangles for all significant contours.
    Returns list of (x, y, w, h) tuples, filtered by minimum area and
    relative size (rejects specks that are too small relative to the
    median symbol size).
    """
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    raw_boxes = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < config.MIN_CONTOUR_AREA:
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        raw_boxes.append((x, y, w, h))

    if len(raw_boxes) <= 1:
        return raw_boxes

    # Relative size filter: reject boxes whose area is <10% of the median
    # box area (likely noise specks that passed the absolute threshold)
    areas = [w * h for (_, _, w, h) in raw_boxes]
    median_area = float(np.median(areas))
    if median_area > 0:
        boxes = [
            b for b in raw_boxes
            if (b[2] * b[3]) >= median_area * 0.1
        ]
    else:
        boxes = raw_boxes

    return boxes


# ── Stroke Grouping ───────────────────────────────────────────────────────────


def _overlap_x(box_a, box_b) -> float:
    """Compute horizontal overlap ratio between two boxes."""
    ax, _, aw, _ = box_a
    bx, _, bw, _ = box_b
    overlap_start = max(ax, bx)
    overlap_end = min(ax + aw, bx + bw)
    overlap = max(0, overlap_end - overlap_start)
    min_width = min(aw, bw)
    if min_width == 0:
        return 0.0
    return overlap / min_width


def _merge_boxes(box_a, box_b) -> tuple:
    """Union two bounding boxes."""
    ax, ay, aw, ah = box_a
    bx, by, bw, bh = box_b
    x = min(ax, bx)
    y = min(ay, by)
    x2 = max(ax + aw, bx + bw)
    y2 = max(ay + ah, by + bh)
    return (x, y, x2 - x, y2 - y)


def _horizontal_gap(box_a, box_b) -> float:
    """Compute horizontal gap (negative = overlap) between two boxes."""
    ax, _, aw, _ = box_a
    bx, _, bw, _ = box_b
    right_a = ax + aw
    right_b = bx + bw
    # Gap = start of rightmost box - end of leftmost box
    if ax < bx:
        return bx - right_a
    else:
        return ax - right_b


def group_strokes(boxes: list) -> list:
    """
    Merge bounding boxes that likely belong to the same symbol.
    Uses horizontal overlap and gap heuristics.

    Symbols like '=' (two horizontal lines) and '÷' (dot-line-dot) have
    multiple disconnected components that are vertically stacked with
    significant horizontal overlap.
    """
    if len(boxes) <= 1:
        return boxes

    # Sort by x-coordinate first
    boxes = sorted(boxes, key=lambda b: b[0])

    merged = True
    while merged:
        merged = False
        new_boxes = []
        used = set()

        for i in range(len(boxes)):
            if i in used:
                continue
            current = boxes[i]
            for j in range(i + 1, len(boxes)):
                if j in used:
                    continue
                candidate = boxes[j]

                h_overlap = _overlap_x(current, candidate)
                h_gap = _horizontal_gap(current, candidate)

                # Merge if: high horizontal overlap (vertically stacked components)
                # or very small horizontal gap AND vertically close
                should_merge = False
                if h_overlap > config.MERGE_OVERLAP_THRESH:
                    should_merge = True
                elif abs(h_gap) < config.MERGE_GAP_THRESH:
                    # Check vertical alignment — centers should be reasonably close
                    cx_a, cy_a, cw_a, ch_a = current
                    cx_b, cy_b, cw_b, ch_b = candidate
                    center_a = cy_a + ch_a / 2
                    center_b = cy_b + ch_b / 2
                    center_x_a = cx_a + cw_a / 2
                    center_x_b = cx_b + cw_b / 2
                    max_h = max(ch_a, ch_b)
                    if max_h > 0 and abs(center_a - center_b) < max_h * 1.5:
                        # Prevent merging side-by-side digits (e.g., "1" and "8").
                        # For true multi-stroke symbols, x-centers should be close.
                        max_w = max(cw_a, cw_b)
                        x_centers_close = (
                            max_w > 0 and abs(center_x_a - center_x_b) < max_w * 0.45
                        )
                        if not x_centers_close:
                            continue

                        # Only merge very small components with nearby larger ones
                        min_area = min(
                            current[2] * current[3], candidate[2] * candidate[3]
                        )
                        max_area = max(
                            current[2] * current[3], candidate[2] * candidate[3]
                        )
                        if max_area > 0 and min_area / max_area < 0.3:
                            should_merge = True

                if should_merge:
                    current = _merge_boxes(current, candidate)
                    used.add(j)
                    merged = True

            new_boxes.append(current)
            used.add(i)

        boxes = new_boxes

    return sorted(boxes, key=lambda b: b[0])


# ── ROI Extraction ─────────────────────────────────────────────────────────────


def extract_segment(
    binary: np.ndarray, box: tuple, target_size: int = config.IMG_SIZE
) -> np.ndarray:
    """
    Extract a single symbol region, pad to square, resize to target_size.
    Returns normalized float32 array of shape (target_size, target_size, 1).
    """
    x, y, w, h = box
    # Clamp to image bounds
    y1 = max(0, y)
    y2 = min(binary.shape[0], y + h)
    x1 = max(0, x)
    x2 = min(binary.shape[1], x + w)

    roi = binary[y1:y2, x1:x2]
    if roi.size == 0:
        return np.zeros((target_size, target_size, 1), dtype=np.float32)

    # Pad to square while maintaining aspect ratio
    h_roi, w_roi = roi.shape
    max_dim = max(h_roi, w_roi)
    # Add some padding around the symbol
    pad = max(4, int(max_dim * 0.15))
    canvas_size = max_dim + 2 * pad
    canvas = np.zeros((canvas_size, canvas_size), dtype=np.uint8)

    y_off = (canvas_size - h_roi) // 2
    x_off = (canvas_size - w_roi) // 2
    canvas[y_off : y_off + h_roi, x_off : x_off + w_roi] = roi

    # Resize
    resized = cv2.resize(
        canvas, (target_size, target_size), interpolation=cv2.INTER_AREA
    )

    # Normalize to [0, 1]
    normalized = resized.astype(np.float32) / 255.0
    return normalized.reshape(target_size, target_size, 1)


def extract_segments(binary: np.ndarray, boxes: list) -> list:
    """Extract all symbol segments from bounding boxes."""
    return [extract_segment(binary, box) for box in boxes]


# ── Main Entry Point ───────────────────────────────────────────────────────────


def segment_equation(image) -> tuple:
    """
    Full segmentation pipeline.

    Args:
        image: file path, PIL Image, or numpy array

    Returns:
        segments: list of np.ndarray, each (32, 32, 1) float32 [0,1]
        boxes:    list of (x, y, w, h) bounding box tuples (sorted L-to-R)
        viz_image: BGR image with green bounding boxes drawn for visualization
    """
    bgr = to_numpy(image)
    binary = preprocess_image(image)

    # Detect contours on the original binary mask to avoid merging nearby symbols.
    raw_boxes = find_symbol_contours(binary)

    if not raw_boxes:
        return [], [], bgr

    # Group multi-stroke symbols
    grouped_boxes = group_strokes(raw_boxes)

    # Extract segments from the ORIGINAL binary (not dilated) for cleaner ROIs
    segments = extract_segments(binary, grouped_boxes)

    # Visualization: draw bounding boxes on original image
    viz = bgr.copy()
    for x, y, w, h in grouped_boxes:
        cv2.rectangle(viz, (x, y), (x + w, y + h), (0, 255, 0), 2)

    return segments, grouped_boxes, viz


def draw_boxes_on_image(image, boxes: list) -> np.ndarray:
    """Utility: draw green bounding boxes on an image for display."""
    bgr = to_numpy(image)
    viz = bgr.copy()
    for x, y, w, h in boxes:
        cv2.rectangle(viz, (x, y), (x + w, y + h), (0, 255, 0), 2)
    return viz

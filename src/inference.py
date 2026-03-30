"""
Inference Engine: ties segmentation, model prediction, and equation parsing together.

Usage:
    from src.inference import recognize_equation
    result = recognize_equation(image)
"""

import os
import json
from typing import Optional

import numpy as np
from tensorflow import keras

import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from src.segmentation import segment_equation, to_numpy
from src.equation_parser import (
    predictions_to_characters,
    build_equation_string,
    validate_equation,
    solve_equation,
    load_label_map,
)


# ── Model Cache ────────────────────────────────────────────────────────────────

_cached_model = None
_cached_model_path = None
_cached_label_map = None


def _is_plus_like(segment: np.ndarray) -> bool:
    """Heuristic: detect a centered horizontal+vertical cross shape."""
    if segment is None:
        return False

    img = segment.squeeze()
    if img.ndim != 2:
        return False

    binary = img > 0.2
    if np.count_nonzero(binary) < 16:
        return False

    ys, xs = np.where(binary)
    y1, y2 = int(np.min(ys)), int(np.max(ys))
    x1, x2 = int(np.min(xs)), int(np.max(xs))
    crop = binary[y1 : y2 + 1, x1 : x2 + 1]

    h, w = crop.shape
    if h < 6 or w < 6:
        return False
    aspect = float(w) / float(h)
    if aspect < 0.5 or aspect > 1.8:
        return False

    cy, cx = h // 2, w // 2
    center_row_density = float(np.mean(crop[cy, :]))
    center_col_density = float(np.mean(crop[:, cx]))
    if center_row_density < 0.32 or center_col_density < 0.32:
        return False

    diag_main = float(np.mean(np.diag(crop)))
    diag_other = float(np.mean(np.diag(np.fliplr(crop))))
    if (
        max(diag_main, diag_other) > 0.62
        and min(center_row_density, center_col_density) < 0.45
    ):
        return False

    h_proj = crop.sum(axis=1)
    v_proj = crop.sum(axis=0)

    h_idx = int(np.argmax(h_proj))
    v_idx = int(np.argmax(v_proj))

    h_strength = float(np.max(h_proj)) / float(crop.shape[1])
    v_strength = float(np.max(v_proj)) / float(crop.shape[0])

    center_y = crop.shape[0] // 2
    center_x = crop.shape[1] // 2
    near_center = abs(h_idx - center_y) <= 4 and abs(v_idx - center_x) <= 4

    return near_center and h_strength >= 0.3 and v_strength >= 0.3


def _looks_like_slash(segment: np.ndarray) -> bool:
    """Heuristic: detect diagonal slash-like symbol."""
    if segment is None:
        return False

    img = segment.squeeze()
    if img.ndim != 2:
        return False

    binary = img > 0.2
    if np.count_nonzero(binary) < 12:
        return False

    ys, xs = np.where(binary)
    y1, y2 = int(np.min(ys)), int(np.max(ys))
    x1, x2 = int(np.min(xs)), int(np.max(xs))
    crop = binary[y1 : y2 + 1, x1 : x2 + 1]
    h, w = crop.shape
    if h < 6 or w < 6:
        return False

    aspect = float(w) / float(h)
    if aspect < 0.4 or aspect > 1.8:
        return False

    ys2, xs2 = np.where(crop)
    if len(xs2) < 8:
        return False
    corr = np.corrcoef(xs2.astype(np.float32), ys2.astype(np.float32))[0, 1]
    if np.isnan(corr):
        return False

    center_row_density = float(np.mean(crop[h // 2, :]))
    center_col_density = float(np.mean(crop[:, w // 2]))
    not_plus_like = center_row_density < 0.45 or center_col_density < 0.45

    return abs(float(corr)) > 0.72 and not_plus_like


def get_model(model_path: Optional[str] = None, force_reload: bool = False):
    """Load and cache the trained model."""
    global _cached_model, _cached_model_path

    resolved_path = model_path or config.MODEL_SAVE_PATH
    path_changed = _cached_model_path != resolved_path

    if _cached_model is None or force_reload or path_changed:
        if not os.path.isfile(resolved_path):
            raise FileNotFoundError(
                f"Trained model not found at {resolved_path}. "
                "Run `python -m src.train` first."
            )
        _cached_model = keras.models.load_model(resolved_path)
        _cached_model_path = resolved_path
        print(f"[INFO] Model loaded from {resolved_path}")
    return _cached_model


def get_label_map():
    """Load and cache the label map."""
    global _cached_label_map
    if _cached_label_map is None:
        _cached_label_map = load_label_map()
    return _cached_label_map


# ── Prediction ─────────────────────────────────────────────────────────────────


def predict_segments(model, segments: list, use_tta: bool = True) -> tuple:
    """
    Run batch prediction on extracted segments with optional Test-Time Augmentation.

    TTA applies small random rotations and averages predictions for more
    robust classification, especially on ambiguous handwritten symbols.

    Args:
        model:    loaded Keras model
        segments: list of (32, 32, 1) float32 arrays
        use_tta:  whether to apply test-time augmentation

    Returns:
        predictions:  list of int class indices
        confidences:  list of float confidence scores
        probabilities: full probability matrix (N, num_classes)
    """
    if not segments:
        return [], [], np.array([])

    import cv2

    batch = np.array(segments)  # (N, 32, 32, 1)
    probabilities = model.predict(batch, verbose=0)

    if use_tta:
        n_augments = 4
        for _ in range(n_augments):
            aug_batch = batch.copy()
            for i in range(len(aug_batch)):
                img = (aug_batch[i].squeeze() * 255).astype(np.uint8)
                h, w = img.shape

                # Small random rotation
                angle = np.random.uniform(-7, 7)
                M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
                rotated = cv2.warpAffine(img, M, (w, h))

                # Small random shift
                dx = np.random.randint(-1, 2)
                dy = np.random.randint(-1, 2)
                M_shift = np.float32([[1, 0, dx], [0, 1, dy]])
                shifted = cv2.warpAffine(rotated, M_shift, (w, h))

                aug_batch[i] = shifted.astype(np.float32).reshape(h, w, 1) / 255.0

            probabilities += model.predict(aug_batch, verbose=0)

        probabilities /= (n_augments + 1)

    predictions = np.argmax(probabilities, axis=1).tolist()
    confidences = np.max(probabilities, axis=1).tolist()

    return predictions, confidences, probabilities


# ── Main Entry Point ───────────────────────────────────────────────────────────


def recognize_equation(image, model_path: Optional[str] = None) -> dict:
    """
    Full end-to-end pipeline: image -> segmented symbols -> predictions -> answer.

    Args:
        image: file path (str), PIL Image, or numpy array

    Returns:
        dict with keys:
            equation:        str  — recognized equation (e.g. "3+5")
            answer:          str  — computed result (e.g. "8")
            symbols:         list — per-symbol dicts with char, confidence, bbox
            segmented_image: np.ndarray — original with green bounding boxes
            segments:        list — individual segment images (32x32)
            valid:           bool — whether equation passed validation
            error:           str|None — error message if invalid
    """
    # 1. Segment the image
    segments, boxes, viz_image = segment_equation(image)

    if not segments:
        return {
            "equation": "",
            "answer": "Error: No symbols detected in the image.",
            "symbols": [],
            "segmented_image": viz_image,
            "segments": [],
            "valid": False,
            "error": "No symbols detected.",
        }

    # 2. Load model and predict
    model = get_model(model_path=model_path)
    label_map = get_label_map()

    predictions, confidences, probabilities = predict_segments(model, segments)

    # Lightweight post-processing to reduce + confusion for drawn symbols.
    # If ROI shape looks cross-like, prefer '+' in digit-operator-digit contexts.
    char_to_class = {v: k for k, v in label_map.items()}
    plus_cls = char_to_class.get("+")
    mult_cls = char_to_class.get("*")
    div_cls = char_to_class.get("/")
    minus_cls = char_to_class.get("-")
    if plus_cls is not None and probabilities.size > 0:
        provisional_chars = predictions_to_characters(predictions, label_map)

        def _is_digit_char(ch: str) -> bool:
            return isinstance(ch, str) and len(ch) == 1 and ch.isdigit()

        for i in range(len(predictions)):
            pred = predictions[i]
            plus_prob = float(probabilities[i, plus_cls])
            pred_prob = float(probabilities[i, pred])

            looks_plus = _is_plus_like(segments[i])
            if not looks_plus:
                continue

            left_digit = i > 0 and _is_digit_char(provisional_chars[i - 1])
            right_digit = i < len(predictions) - 1 and _is_digit_char(
                provisional_chars[i + 1]
            )
            between_digits = left_digit and right_digit

            likely_confusion = pred in {mult_cls, div_cls, minus_cls} or (
                _is_digit_char(provisional_chars[i]) and between_digits
            )

            slash_prob = (
                float(probabilities[i, div_cls]) if div_cls is not None else 0.0
            )
            clearly_slash = (
                div_cls is not None
                and pred == div_cls
                and _looks_like_slash(segments[i])
            )

            if clearly_slash:
                continue

            # Strong structural rule: if symbol is plus-like and appears between
            # digits, force '+' (common misread as 7, /, or *).
            if between_digits and looks_plus:
                predictions[i] = int(plus_cls)
                confidences[i] = max(confidences[i], plus_prob)
                provisional_chars[i] = "+"
                continue

            if likely_confusion and plus_prob >= max(
                config.PLUS_MIN_CONFIDENCE, pred_prob * 0.18
            ):
                predictions[i] = int(plus_cls)
                confidences[i] = max(confidences[i], plus_prob)
                provisional_chars[i] = "+"

            # Strong contextual correction: between multi-digit numbers, slash is
            # usually a mistaken plus in this handwriting setup.
            elif (
                div_cls is not None
                and pred == div_cls
                and between_digits
                and not clearly_slash
                and plus_prob
                >= max(config.PLUS_MIN_CONFIDENCE * 0.5, slash_prob * 0.05)
            ):
                predictions[i] = int(plus_cls)
                confidences[i] = max(confidences[i], plus_prob)
                provisional_chars[i] = "+"

    # 3. Convert predictions to characters and equation
    characters = predictions_to_characters(predictions, label_map)
    equation = build_equation_string(characters, confidences)

    # 4. Validate and solve
    is_valid, error_msg = validate_equation(equation)
    answer = solve_equation(equation) if is_valid else f"Error: {error_msg}"

    # 5. Build per-symbol detail list
    symbols = []
    for i, (pred, conf, box) in enumerate(zip(predictions, confidences, boxes)):
        symbols.append(
            {
                "index": i,
                "class_id": pred,
                "char": characters[i],
                "confidence": round(conf, 4),
                "bbox": box,
            }
        )

    return {
        "equation": equation,
        "answer": answer,
        "symbols": symbols,
        "segmented_image": viz_image,
        "segments": segments,
        "valid": is_valid,
        "error": error_msg if not is_valid else None,
    }


def recognize_with_corrections(
    image,
    corrections: Optional[dict] = None,
    model_path: Optional[str] = None,
) -> dict:
    """
    Recognize equation with optional manual corrections.

    Args:
        image:       the input image
        corrections: dict {symbol_index: new_character} for manual overrides

    Returns:
        Same dict as recognize_equation, with corrected values.
    """
    result = recognize_equation(image, model_path=model_path)

    if corrections and result["symbols"]:
        label_map = get_label_map()
        # Reverse map: character -> class_id
        char_to_class = {v: k for k, v in label_map.items()}

        characters = [s["char"] for s in result["symbols"]]
        for idx_str, new_char in corrections.items():
            idx = int(idx_str)
            if 0 <= idx < len(characters):
                characters[idx] = new_char
                result["symbols"][idx]["char"] = new_char
                result["symbols"][idx]["corrected"] = True
                if new_char in char_to_class:
                    result["symbols"][idx]["class_id"] = char_to_class[new_char]

        equation = build_equation_string(characters)
        is_valid, error_msg = validate_equation(equation)
        answer = solve_equation(equation) if is_valid else f"Error: {error_msg}"

        result["equation"] = equation
        result["answer"] = answer
        result["valid"] = is_valid
        result["error"] = error_msg if not is_valid else None

    return result

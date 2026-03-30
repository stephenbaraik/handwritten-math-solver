"""
Data Pipeline: Download, filter, merge, augment, and normalize datasets.

Uses MNIST (digits 0-9) and HASYv2 (math operators: +, -, ×, ÷, (, )).
Produces ready-to-train .npy files and a label_map.json.
"""

import os
import json
import tarfile
import urllib.request
import random

import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import tensorflow as tf

import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


def set_seed(seed: int = 42):
    """Set random seeds for reproducible preprocessing/augmentation."""
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


# ── Download & Extract ─────────────────────────────────────────────────────────


def download_hasyv2(dest_dir: str) -> str:
    """Download and extract HASYv2 dataset. Returns path to extracted folder."""
    os.makedirs(dest_dir, exist_ok=True)
    archive_path = os.path.join(dest_dir, "HASYv2.tar.bz2")
    extracted_dir = os.path.join(dest_dir, "HASYv2")

    if os.path.isdir(extracted_dir):
        print("[INFO] HASYv2 already extracted.")
        return extracted_dir

    if not os.path.isfile(archive_path):
        print("[INFO] Downloading HASYv2 dataset …")
        urllib.request.urlretrieve(config.HASYV2_URL, archive_path)
        print("[INFO] Download complete.")

    print("[INFO] Extracting HASYv2 …")
    with tarfile.open(archive_path, "r:bz2") as tar:
        for member in tar.getmembers():
            member_path = os.path.abspath(os.path.join(dest_dir, member.name))
            if not member_path.startswith(os.path.abspath(dest_dir)):
                raise RuntimeError("Blocked unsafe path in archive extraction.")
        tar.extractall(dest_dir)
    print("[INFO] Extraction complete.")
    return extracted_dir


def load_and_filter_hasyv2(hasy_dir: str) -> tuple:
    """
    Load HASYv2 images for target operator symbols only.
    Returns (X, y) where X is (N, 32, 32) uint8 and y is unified class indices.
    """
    import csv

    symbols_csv = os.path.join(hasy_dir, "symbols.csv")
    labels_csv = os.path.join(hasy_dir, "hasy-data-labels.csv")

    # Step 1: Build symbol_id -> unified class index mapping
    # Read symbols.csv to find symbol_id for each target LaTeX name
    latex_to_symbol_id = {}
    with open(symbols_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter=";")
        for row in reader:
            latex = row["latex"].strip()
            sid = int(row["symbol_id"].strip())
            if latex in config.HASYV2_SYMBOL_MAP:
                latex_to_symbol_id[latex] = sid

    print(f"[INFO] Found HASYv2 symbol_ids: {latex_to_symbol_id}")

    # symbol_id -> our unified class index
    sid_to_class = {}
    for latex, sid in latex_to_symbol_id.items():
        sid_to_class[sid] = config.HASYV2_SYMBOL_MAP[latex]

    if not sid_to_class:
        print("[WARNING] No matching symbols found in HASYv2. Trying alternate names …")
        # Fallback: try common alternate LaTeX names
        alternates = {
            "+": 10,
            "\\plus": 10,
            "-": 11,
            "\\minus": 11,
            "\\-": 11,
            "\\times": 12,
            "\\cdot": 12,
            "*": 12,
            "\\div": 13,
            "/": 13,
            "(": 14,
            "\\(": 14,
            ")": 15,
            "\\)": 15,
        }
        with open(symbols_csv, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f, delimiter=";")
            for row in reader:
                latex = row["latex"].strip()
                sid = int(row["symbol_id"].strip())
                if latex in alternates:
                    sid_to_class[sid] = alternates[latex]
                    latex_to_symbol_id[latex] = sid
        print(f"[INFO] Fallback found: {latex_to_symbol_id}")

    # Step 2: Load matching images
    target_sids = set(sid_to_class.keys())
    images = []
    labels = []

    with open(labels_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter=",")
        for row in reader:
            sid = int(row["symbol_id"].strip())
            if sid in target_sids:
                img_path = os.path.join(hasy_dir, row["path"].strip())
                if os.path.isfile(img_path):
                    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                    if img is not None:
                        # HASYv2 images are 32x32 already
                        if img.shape != (32, 32):
                            img = cv2.resize(img, (32, 32))
                        # HASYv2 has black ink on white background — invert
                        img = 255 - img
                        images.append(img)
                        labels.append(sid_to_class[sid])

    X = np.array(images, dtype=np.uint8)
    y = np.array(labels, dtype=np.int32)
    print(
        f"[INFO] Loaded {len(X)} HASYv2 operator images across {len(target_sids)} classes."
    )

    for cls_idx in sorted(set(y)):
        count = np.sum(y == cls_idx)
        char = config.LABEL_MAP[cls_idx]
        print(f"  Class {cls_idx} ('{char}'): {count} samples")

    return X, y


def load_and_resize_mnist(target_size: int = 32) -> tuple:
    """
    Load MNIST via Keras and resize to target_size x target_size.
    Returns (X, y) where X is (N, target_size, target_size) uint8, y is 0-9.
    """
    from tensorflow.keras.datasets import mnist

    print("[INFO] Loading MNIST …")
    (X_train, y_train), (X_test, y_test) = mnist.load_data()
    X = np.concatenate([X_train, X_test], axis=0)
    y = np.concatenate([y_train, y_test], axis=0)

    if target_size != 28:
        print(f"[INFO] Resizing MNIST from 28x28 to {target_size}x{target_size} …")
        X_resized = np.zeros((len(X), target_size, target_size), dtype=np.uint8)
        for i in range(len(X)):
            X_resized[i] = cv2.resize(
                X[i], (target_size, target_size), interpolation=cv2.INTER_AREA
            )
        X = X_resized

    print(f"[INFO] Loaded {len(X)} MNIST digit images.")
    return X, y.astype(np.int32)


# ── Advanced Augmentation Transforms ───────────────────────────────────────────


def elastic_distortion(image: np.ndarray, alpha: float = 36.0,
                       sigma: float = 6.0) -> np.ndarray:
    """
    Apply elastic deformation to simulate natural handwriting variation.
    Warps the image using random displacement fields smoothed with Gaussian blur.
    """
    h, w = image.shape[:2]
    dx = cv2.GaussianBlur(
        (np.random.rand(h, w).astype(np.float32) * 2 - 1), (0, 0), sigma
    ) * alpha
    dy = cv2.GaussianBlur(
        (np.random.rand(h, w).astype(np.float32) * 2 - 1), (0, 0), sigma
    ) * alpha
    x_grid, y_grid = np.meshgrid(np.arange(w), np.arange(h))
    map_x = (x_grid + dx).astype(np.float32)
    map_y = (y_grid + dy).astype(np.float32)
    return cv2.remap(image, map_x, map_y, cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REFLECT_101)


def morphological_augment(image: np.ndarray) -> np.ndarray:
    """
    Randomly apply erosion or dilation to simulate different pen thicknesses.
    Erosion = thin strokes (fine pen), Dilation = thick strokes (marker).
    """
    kernel_size = np.random.choice([2, 3])
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    if np.random.rand() > 0.5:
        return cv2.erode(image, kernel, iterations=1)
    else:
        return cv2.dilate(image, kernel, iterations=1)


def augment_single_image(image: np.ndarray) -> np.ndarray:
    """Apply a random combination of advanced augmentations to a single image."""
    img = image.copy()

    # Elastic distortion (~50% chance)
    if np.random.rand() > 0.5:
        alpha = np.random.uniform(20, 40)
        sigma = np.random.uniform(4, 7)
        img = elastic_distortion(img, alpha, sigma)

    # Morphological augment (~30% chance)
    if np.random.rand() > 0.7:
        img = morphological_augment(img)

    # Random brightness/contrast jitter (~40% chance)
    if np.random.rand() > 0.6:
        factor = np.random.uniform(0.8, 1.2)
        img = np.clip(img.astype(np.float32) * factor, 0, 255).astype(np.uint8)

    return img


# ── Augmentation ───────────────────────────────────────────────────────────────


def augment_minority_classes(X: np.ndarray, y: np.ndarray, target_count: int) -> tuple:
    """
    Oversample classes with fewer than target_count samples using augmentation.
    X shape: (N, H, W), y shape: (N,)
    """
    datagen = ImageDataGenerator(
        rotation_range=config.ROTATION_RANGE,
        width_shift_range=config.WIDTH_SHIFT,
        height_shift_range=config.HEIGHT_SHIFT,
        zoom_range=config.ZOOM_RANGE,
        shear_range=config.SHEAR_RANGE,
        fill_mode="nearest",
    )

    X_aug_all = [X]
    y_aug_all = [y]

    unique_classes = np.unique(y)
    for cls in unique_classes:
        cls_mask = y == cls
        cls_count = np.sum(cls_mask)
        if cls_count >= target_count:
            continue

        needed = target_count - cls_count
        X_cls = X[cls_mask].reshape(-1, config.IMG_SIZE, config.IMG_SIZE, 1)

        augmented = []
        for batch in datagen.flow(X_cls, batch_size=min(32, len(X_cls)), shuffle=True):
            augmented.append(batch)
            if sum(len(b) for b in augmented) >= needed:
                break

        X_new = np.concatenate(augmented, axis=0)[:needed]
        X_new = X_new.reshape(-1, config.IMG_SIZE, config.IMG_SIZE)
        X_new = np.clip(X_new, 0, 255).astype(np.uint8)

        X_aug_all.append(X_new)
        y_aug_all.append(np.full(len(X_new), cls, dtype=np.int32))

        char = config.LABEL_MAP.get(cls, "?")
        print(
            f"  Augmented class {cls} ('{char}'): {cls_count} -> {cls_count + len(X_new)}"
        )

    return np.concatenate(X_aug_all), np.concatenate(y_aug_all)


def augment_operators_heavily(X: np.ndarray, y: np.ndarray, target_count: int) -> tuple:
    """Extra augmentation pass for operators to reduce digit/operator confusion."""
    operator_classes = [idx for idx, ch in config.LABEL_MAP.items() if not ch.isdigit()]
    datagen = ImageDataGenerator(
        rotation_range=max(config.ROTATION_RANGE, 18),
        width_shift_range=max(config.WIDTH_SHIFT, 0.14),
        height_shift_range=max(config.HEIGHT_SHIFT, 0.14),
        zoom_range=max(config.ZOOM_RANGE, 0.16),
        shear_range=max(config.SHEAR_RANGE, 0.14),
        fill_mode="nearest",
    )

    X_aug_all = [X]
    y_aug_all = [y]

    for cls in operator_classes:
        cls_mask = y == cls
        cls_count = int(np.sum(cls_mask))
        if cls_count == 0 or cls_count >= target_count:
            continue

        needed = target_count - cls_count
        X_cls = X[cls_mask].reshape(-1, config.IMG_SIZE, config.IMG_SIZE, 1)
        augmented_batches = []
        for batch in datagen.flow(X_cls, batch_size=min(32, len(X_cls)), shuffle=True):
            augmented_batches.append(batch)
            if sum(len(b) for b in augmented_batches) >= needed:
                break

        X_new = np.concatenate(augmented_batches, axis=0)[:needed]
        X_new = X_new.reshape(-1, config.IMG_SIZE, config.IMG_SIZE)
        X_new = np.clip(X_new, 0, 255).astype(np.uint8)

        X_aug_all.append(X_new)
        y_aug_all.append(np.full(len(X_new), cls, dtype=np.int32))
        print(
            f"  Operator boost class {cls} ('{config.LABEL_MAP[cls]}'): "
            f"{cls_count} -> {cls_count + len(X_new)}"
        )

    return np.concatenate(X_aug_all), np.concatenate(y_aug_all)


# ── Build Dataset ──────────────────────────────────────────────────────────────


def build_dataset():
    """Main orchestrator: download, load, merge, augment, normalize, split, save."""
    set_seed(42)

    os.makedirs(config.PROCESSED_DATA_DIR, exist_ok=True)
    os.makedirs(config.RAW_DATA_DIR, exist_ok=True)

    # 1. Load MNIST digits
    X_mnist, y_mnist = load_and_resize_mnist(config.IMG_SIZE)

    # 2. Download & load HASYv2 operators
    hasy_dir = download_hasyv2(config.HASYV2_DIR)
    X_hasy, y_hasy = load_and_filter_hasyv2(hasy_dir)

    if len(X_hasy) == 0:
        print("[WARNING] No HASYv2 data loaded. Generating synthetic operator data …")
        X_hasy, y_hasy = generate_synthetic_operators()
    else:
        # Fill in any operator classes that HASYv2 didn't provide
        X_synth, y_synth = generate_synthetic_operators()
        hasy_classes = set(np.unique(y_hasy))
        missing_mask = np.array([c not in hasy_classes for c in y_synth])
        if np.any(missing_mask):
            missing_classes = sorted(set(y_synth[missing_mask]))
            print(f"[INFO] HASYv2 missing classes {missing_classes}, adding synthetic samples")
            X_hasy = np.concatenate([X_hasy, X_synth[missing_mask]])
            y_hasy = np.concatenate([y_hasy, y_synth[missing_mask]])

    # 3. Merge
    X = np.concatenate([X_mnist, X_hasy], axis=0)
    y = np.concatenate([y_mnist, y_hasy], axis=0)
    print(
        f"[INFO] Merged dataset: {len(X)} total samples, {len(np.unique(y))} classes."
    )

    # 4. Augment minority classes
    print("[INFO] Augmenting minority classes …")
    X, y = augment_minority_classes(X, y, config.TARGET_SAMPLES_PER_CLASS)
    print("[INFO] Extra augmentation for operator classes …")
    X, y = augment_operators_heavily(X, y, config.TARGET_OPERATOR_SAMPLES_PER_CLASS)
    print(f"[INFO] After augmentation: {len(X)} total samples.")

    # 4b. Apply advanced augmentations (elastic distortion, morphological) to a
    # subset for extra diversity without bloating the dataset
    print("[INFO] Applying advanced augmentations (elastic, morphological) …")
    advanced_ratio = 0.15  # augment 15% of samples
    n_advanced = int(len(X) * advanced_ratio)
    indices = np.random.choice(len(X), size=n_advanced, replace=False)
    for idx in indices:
        X[idx] = augment_single_image(X[idx])
    print(f"[INFO] Advanced augmentation applied to {n_advanced} samples.")

    # 5. Normalize to [0, 1] and reshape to (N, 32, 32, 1)
    X = X.astype(np.float32) / 255.0
    X = X.reshape(-1, config.IMG_SIZE, config.IMG_SIZE, 1)

    # 6. Stratified split: train / val / test
    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=(config.VALIDATION_SPLIT + config.TEST_SPLIT),
        random_state=42,
        stratify=y,
    )
    relative_test = config.TEST_SPLIT / (config.VALIDATION_SPLIT + config.TEST_SPLIT)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=relative_test, random_state=42, stratify=y_temp
    )

    print(f"[INFO] Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")

    # 7. Save
    np.save(os.path.join(config.PROCESSED_DATA_DIR, "X_train.npy"), X_train)
    np.save(os.path.join(config.PROCESSED_DATA_DIR, "y_train.npy"), y_train)
    np.save(os.path.join(config.PROCESSED_DATA_DIR, "X_val.npy"), X_val)
    np.save(os.path.join(config.PROCESSED_DATA_DIR, "y_val.npy"), y_val)
    np.save(os.path.join(config.PROCESSED_DATA_DIR, "X_test.npy"), X_test)
    np.save(os.path.join(config.PROCESSED_DATA_DIR, "y_test.npy"), y_test)

    with open(config.LABEL_MAP_PATH, "w") as f:
        json.dump({str(k): v for k, v in config.LABEL_MAP.items()}, f, indent=2)

    print("[INFO] Dataset saved to:", config.PROCESSED_DATA_DIR)
    print("[DONE] Data pipeline complete.")


def generate_synthetic_operators():
    """
    Fallback: generate simple synthetic images for operators if HASYv2 fails.
    Draws operator characters onto 32x32 images using OpenCV.
    """
    operators = {10: "+", 11: "-", 12: "*", 13: "/", 14: "(", 15: ")"}
    display_chars = {10: "+", 11: "-", 12: "x", 13: "/", 14: "(", 15: ")"}
    images = []
    labels = []
    samples_per = 1000

    for cls_idx, char in display_chars.items():
        for _ in range(samples_per):
            img = np.zeros((32, 32), dtype=np.uint8)
            # Random variations
            thickness = np.random.randint(1, 3)
            font_scale = np.random.uniform(0.7, 1.2)
            dx = np.random.randint(-3, 4)
            dy = np.random.randint(-3, 4)

            text_size = cv2.getTextSize(
                char, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness
            )[0]
            x = (32 - text_size[0]) // 2 + dx
            y_pos = (32 + text_size[1]) // 2 + dy

            cv2.putText(
                img,
                char,
                (x, y_pos),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                255,
                thickness,
            )

            # Random rotation
            angle = np.random.uniform(-15, 15)
            M = cv2.getRotationMatrix2D((16, 16), angle, 1.0)
            img = cv2.warpAffine(img, M, (32, 32))

            images.append(img)
            labels.append(cls_idx)

    return np.array(images, dtype=np.uint8), np.array(labels, dtype=np.int32)


if __name__ == "__main__":
    build_dataset()

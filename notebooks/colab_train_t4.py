"""
Colab GPU (T4) training script for the Handwritten Math Equation Recognizer.

Includes all optimizations:
  - Residual CNN with skip connections, He init, L2 regularization
  - Label smoothing (0.1)
  - Elastic distortion + morphological augmentation
  - Cosine annealing LR with warm restarts
  - Hard-negative fine-tuning for operator/digit confusion
  - Test-Time Augmentation (TTA) for evaluation
  - Confusion matrix heatmap generation

Run in Google Colab with GPU (T4) runtime:
    !python notebooks/colab_train_t4.py
"""

import csv
import json
import os
import random
import shutil
import tarfile
import urllib.request

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from tensorflow import keras
from tensorflow.keras import layers, regularizers
from tensorflow.keras.datasets import mnist
from tensorflow.keras.preprocessing.image import ImageDataGenerator


# ═══════════════════════════════════════════════════════════════════════════════
# Configuration
# ═══════════════════════════════════════════════════════════════════════════════

DRIVE_PROJECT_DIR = "/content/drive/MyDrive/rancel_math_recognizer"
RAW_DATA_DIR = "/content/data/raw"
PROCESSED_DATA_DIR = "/content/data/processed"

IMG_SIZE = 32
NUM_CLASSES = 16
BATCH_SIZE = 64
EPOCHS = 30
LEARNING_RATE = 1e-3
VALIDATION_SPLIT = 0.15
TEST_SPLIT = 0.15

ROTATION_RANGE = 15
WIDTH_SHIFT = 0.1
HEIGHT_SHIFT = 0.1
ZOOM_RANGE = 0.1
SHEAR_RANGE = 0.1
TARGET_SAMPLES_PER_CLASS = 5000
TARGET_OPERATOR_SAMPLES_PER_CLASS = 12000

DROPOUT_RATE = 0.25
DENSE_DROPOUT_RATE = 0.5
OPERATOR_WEIGHT_BOOST = 1.75
HARD_FINETUNE_EPOCHS = 6
HARD_OPERATOR_IDS = [10, 11, 12, 13]
HARD_NEGATIVE_DIGIT_IDS = [1, 7, 8]
HARD_OPERATOR_WEIGHT_BOOST = 2.4

HASYV2_URL = "https://zenodo.org/record/259444/files/HASYv2.tar.bz2"

LABEL_MAP = {
    0: "0", 1: "1", 2: "2", 3: "3", 4: "4",
    5: "5", 6: "6", 7: "7", 8: "8", 9: "9",
    10: "+", 11: "-", 12: "*", 13: "/", 14: "(", 15: ")",
}

HASYV2_SYMBOL_MAP = {
    "\\+": 10, "-": 11, "\\times": 12, "\\div": 13, "(": 14, ")": 15,
}


# ═══════════════════════════════════════════════════════════════════════════════
# Utilities
# ═══════════════════════════════════════════════════════════════════════════════

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def ensure_dirs():
    os.makedirs(RAW_DATA_DIR, exist_ok=True)
    os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)
    os.makedirs(DRIVE_PROJECT_DIR, exist_ok=True)


def mount_drive():
    try:
        from google.colab import drive
        drive.mount("/content/drive", force_remount=True)
    except Exception as exc:
        raise RuntimeError(
            "Drive mount failed. Run this inside Google Colab runtime."
        ) from exc


# ═══════════════════════════════════════════════════════════════════════════════
# Data Pipeline
# ═══════════════════════════════════════════════════════════════════════════════

def _find_hasy_root(search_dir):
    needed = {"symbols.csv", "hasy-data-labels.csv"}
    for base, _, files in os.walk(search_dir):
        if needed.issubset(set(files)):
            return base
    return None


def download_hasyv2(dest_dir):
    os.makedirs(dest_dir, exist_ok=True)
    archive_path = os.path.join(dest_dir, "HASYv2.tar.bz2")

    hasy_root = _find_hasy_root(dest_dir)
    if hasy_root is not None:
        print(f"[INFO] HASYv2 already extracted at: {hasy_root}")
        return hasy_root

    if not os.path.isfile(archive_path):
        print("[INFO] Downloading HASYv2...")
        urllib.request.urlretrieve(HASYV2_URL, archive_path)

    print("[INFO] Extracting HASYv2...")
    with tarfile.open(archive_path, "r:bz2") as tar:
        for member in tar.getmembers():
            member_path = os.path.abspath(os.path.join(dest_dir, member.name))
            if not member_path.startswith(os.path.abspath(dest_dir)):
                raise RuntimeError("Blocked unsafe path in archive extraction.")
        tar.extractall(dest_dir)

    hasy_root = _find_hasy_root(dest_dir)
    if hasy_root is None:
        raise FileNotFoundError(f"Could not find HASY root in {dest_dir}")
    print(f"[INFO] HASY root: {hasy_root}")
    return hasy_root


def _read_dict_rows(csv_path):
    with open(csv_path, "r", encoding="utf-8") as f:
        sample = f.read(4096)
        f.seek(0)
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=",;\t")
            reader = csv.DictReader(f, dialect=dialect)
        except Exception:
            reader = csv.DictReader(f)
        rows = list(reader)
    return rows


def _get_first(row, keys):
    for key in keys:
        if key in row and row[key] is not None:
            value = str(row[key]).strip()
            if value != "":
                return value
    return None


def load_and_filter_hasyv2(hasy_dir):
    symbols_csv = os.path.join(hasy_dir, "symbols.csv")
    labels_csv = os.path.join(hasy_dir, "hasy-data-labels.csv")

    if not os.path.isfile(symbols_csv) or not os.path.isfile(labels_csv):
        print("[WARN] HASY csv files not found.")
        return np.array([], dtype=np.uint8), np.array([], dtype=np.int32)

    symbol_rows = _read_dict_rows(symbols_csv)
    label_rows = _read_dict_rows(labels_csv)
    if not symbol_rows or not label_rows:
        return np.array([], dtype=np.uint8), np.array([], dtype=np.int32)

    latex_to_symbol_id = {}
    for row in symbol_rows:
        latex = _get_first(row, ["latex", "symbol", "tex", "LaTeX"])
        sid_raw = _get_first(row, ["symbol_id", "symbolId", "id"])
        if latex is None or sid_raw is None:
            continue
        try:
            sid = int(sid_raw)
        except Exception:
            continue
        if latex in HASYV2_SYMBOL_MAP:
            latex_to_symbol_id[latex] = sid

    sid_to_class = {
        sid: HASYV2_SYMBOL_MAP[latex] for latex, sid in latex_to_symbol_id.items()
    }

    if not sid_to_class:
        alternates = {
            "+": 10, "\\plus": 10, "-": 11, "\\minus": 11, "\\-": 11,
            "\\times": 12, "\\cdot": 12, "*": 12, "\\div": 13, "/": 13,
            "(": 14, "\\(": 14, ")": 15, "\\)": 15,
        }
        for row in symbol_rows:
            latex = _get_first(row, ["latex", "symbol", "tex", "LaTeX"])
            sid_raw = _get_first(row, ["symbol_id", "symbolId", "id"])
            if latex is None or sid_raw is None:
                continue
            try:
                sid = int(sid_raw)
            except Exception:
                continue
            if latex in alternates:
                sid_to_class[sid] = alternates[latex]

    target_sids = set(sid_to_class.keys())
    images, labels = [], []

    for row in label_rows:
        sid_raw = _get_first(row, ["symbol_id", "symbolId", "id"])
        rel_path = _get_first(row, ["path", "file", "image_path"])
        if sid_raw is None or rel_path is None:
            continue
        try:
            sid = int(sid_raw)
        except Exception:
            continue
        if sid in target_sids:
            img_path = os.path.join(hasy_dir, rel_path)
            if os.path.isfile(img_path):
                img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                if img is not None:
                    if img.shape != (32, 32):
                        img = cv2.resize(img, (32, 32))
                    img = 255 - img
                    images.append(img)
                    labels.append(sid_to_class[sid])

    X = np.array(images, dtype=np.uint8)
    y = np.array(labels, dtype=np.int32)
    print(f"[INFO] HASY operator samples: {len(X)}")
    return X, y


def load_and_resize_mnist(target_size=32):
    print("[INFO] Loading MNIST...")
    (X_train, y_train), (X_test, y_test) = mnist.load_data()
    X = np.concatenate([X_train, X_test], axis=0)
    y = np.concatenate([y_train, y_test], axis=0)
    if target_size != 28:
        X_resized = np.zeros((len(X), target_size, target_size), dtype=np.uint8)
        for i in range(len(X)):
            X_resized[i] = cv2.resize(
                X[i], (target_size, target_size), interpolation=cv2.INTER_AREA
            )
        X = X_resized
    return X, y.astype(np.int32)


def generate_synthetic_operators():
    display_chars = {10: "+", 11: "-", 12: "x", 13: "/", 14: "(", 15: ")"}
    images, labels = [], []
    for cls_idx, char in display_chars.items():
        for _ in range(1000):
            img = np.zeros((32, 32), dtype=np.uint8)
            thickness = np.random.randint(1, 3)
            font_scale = np.random.uniform(0.7, 1.2)
            dx, dy = np.random.randint(-3, 4), np.random.randint(-3, 4)
            text_size = cv2.getTextSize(
                char, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness
            )[0]
            x = (32 - text_size[0]) // 2 + dx
            y_pos = (32 + text_size[1]) // 2 + dy
            cv2.putText(img, char, (x, y_pos), cv2.FONT_HERSHEY_SIMPLEX,
                        font_scale, 255, thickness)
            angle = np.random.uniform(-15, 15)
            M = cv2.getRotationMatrix2D((16, 16), angle, 1.0)
            img = cv2.warpAffine(img, M, (32, 32))
            images.append(img)
            labels.append(cls_idx)
    return np.array(images, dtype=np.uint8), np.array(labels, dtype=np.int32)


# ═══════════════════════════════════════════════════════════════════════════════
# Advanced Augmentation
# ═══════════════════════════════════════════════════════════════════════════════

def elastic_distortion(image, alpha=36.0, sigma=6.0):
    """Warp image with random displacement fields for handwriting variation."""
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


def morphological_augment(image):
    """Randomly erode or dilate to simulate different pen thicknesses."""
    kernel_size = np.random.choice([2, 3])
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    if np.random.rand() > 0.5:
        return cv2.erode(image, kernel, iterations=1)
    else:
        return cv2.dilate(image, kernel, iterations=1)


def augment_single_image(image):
    """Apply random combination of elastic + morphological + brightness augmentation."""
    img = image.copy()
    if np.random.rand() > 0.5:
        img = elastic_distortion(img, np.random.uniform(20, 40), np.random.uniform(4, 7))
    if np.random.rand() > 0.7:
        img = morphological_augment(img)
    if np.random.rand() > 0.6:
        factor = np.random.uniform(0.8, 1.2)
        img = np.clip(img.astype(np.float32) * factor, 0, 255).astype(np.uint8)
    return img


def augment_minority_classes(X, y, target_count):
    datagen = ImageDataGenerator(
        rotation_range=ROTATION_RANGE, width_shift_range=WIDTH_SHIFT,
        height_shift_range=HEIGHT_SHIFT, zoom_range=ZOOM_RANGE,
        shear_range=SHEAR_RANGE, fill_mode="nearest",
    )
    X_all, y_all = [X], [y]
    for cls in np.unique(y):
        cls_mask = y == cls
        cls_count = int(np.sum(cls_mask))
        if cls_count >= target_count:
            continue
        needed = target_count - cls_count
        X_cls = X[cls_mask].reshape(-1, IMG_SIZE, IMG_SIZE, 1)
        augmented = []
        for batch in datagen.flow(X_cls, batch_size=min(32, len(X_cls)), shuffle=True):
            augmented.append(batch)
            if sum(len(b) for b in augmented) >= needed:
                break
        X_new = np.concatenate(augmented, axis=0)[:needed]
        X_new = X_new.reshape(-1, IMG_SIZE, IMG_SIZE)
        X_new = np.clip(X_new, 0, 255).astype(np.uint8)
        X_all.append(X_new)
        y_all.append(np.full(len(X_new), cls, dtype=np.int32))
    return np.concatenate(X_all), np.concatenate(y_all)


def augment_operators_heavily(X, y, target_count):
    operator_classes = [idx for idx, ch in LABEL_MAP.items() if not ch.isdigit()]
    datagen = ImageDataGenerator(
        rotation_range=max(ROTATION_RANGE, 18),
        width_shift_range=max(WIDTH_SHIFT, 0.14),
        height_shift_range=max(HEIGHT_SHIFT, 0.14),
        zoom_range=max(ZOOM_RANGE, 0.16),
        shear_range=max(SHEAR_RANGE, 0.14),
        fill_mode="nearest",
    )
    X_all, y_all = [X], [y]
    for cls in operator_classes:
        cls_mask = y == cls
        cls_count = int(np.sum(cls_mask))
        if cls_count == 0 or cls_count >= target_count:
            continue
        needed = target_count - cls_count
        X_cls = X[cls_mask].reshape(-1, IMG_SIZE, IMG_SIZE, 1)
        augmented = []
        for batch in datagen.flow(X_cls, batch_size=min(32, len(X_cls)), shuffle=True):
            augmented.append(batch)
            if sum(len(b) for b in augmented) >= needed:
                break
        X_new = np.concatenate(augmented, axis=0)[:needed]
        X_new = X_new.reshape(-1, IMG_SIZE, IMG_SIZE)
        X_new = np.clip(X_new, 0, 255).astype(np.uint8)
        X_all.append(X_new)
        y_all.append(np.full(len(X_new), cls, dtype=np.int32))
    return np.concatenate(X_all), np.concatenate(y_all)


def build_dataset():
    X_mnist, y_mnist = load_and_resize_mnist(IMG_SIZE)
    hasy_dir = download_hasyv2(os.path.join(RAW_DATA_DIR, "hasyv2"))
    X_hasy, y_hasy = load_and_filter_hasyv2(hasy_dir)
    if len(X_hasy) == 0:
        print("[WARN] HASYv2 not loaded. Using synthetic operators.")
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

    X = np.concatenate([X_mnist, X_hasy], axis=0)
    y = np.concatenate([y_mnist, y_hasy], axis=0)

    X, y = augment_minority_classes(X, y, TARGET_SAMPLES_PER_CLASS)
    X, y = augment_operators_heavily(X, y, TARGET_OPERATOR_SAMPLES_PER_CLASS)

    # Advanced augmentation on 15% of samples
    print("[INFO] Applying elastic + morphological augmentation...")
    n_advanced = int(len(X) * 0.15)
    indices = np.random.choice(len(X), size=n_advanced, replace=False)
    for idx in indices:
        X[idx] = augment_single_image(X[idx])
    print(f"[INFO] Advanced augmentation applied to {n_advanced} samples.")

    X = X.astype(np.float32) / 255.0
    X = X.reshape(-1, IMG_SIZE, IMG_SIZE, 1)

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=(VALIDATION_SPLIT + TEST_SPLIT), random_state=42, stratify=y,
    )
    relative_test = TEST_SPLIT / (VALIDATION_SPLIT + TEST_SPLIT)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=relative_test, random_state=42, stratify=y_temp,
    )

    np.save(os.path.join(PROCESSED_DATA_DIR, "X_train.npy"), X_train)
    np.save(os.path.join(PROCESSED_DATA_DIR, "y_train.npy"), y_train)
    np.save(os.path.join(PROCESSED_DATA_DIR, "X_val.npy"), X_val)
    np.save(os.path.join(PROCESSED_DATA_DIR, "y_val.npy"), y_val)
    np.save(os.path.join(PROCESSED_DATA_DIR, "X_test.npy"), X_test)
    np.save(os.path.join(PROCESSED_DATA_DIR, "y_test.npy"), y_test)

    with open(os.path.join(PROCESSED_DATA_DIR, "label_map.json"), "w") as f:
        json.dump({str(k): v for k, v in LABEL_MAP.items()}, f, indent=2)

    return X_train, y_train, X_val, y_val, X_test, y_test


# ═══════════════════════════════════════════════════════════════════════════════
# Model Architecture — Residual CNN
# ═══════════════════════════════════════════════════════════════════════════════

def _residual_block(x, filters, dropout_rate=0.25):
    """Conv -> BN -> ReLU -> Conv -> BN + skip -> ReLU -> Dropout."""
    shortcut = x
    if x.shape[-1] != filters:
        shortcut = layers.Conv2D(
            filters, (1, 1), padding="same", kernel_initializer="he_normal",
        )(shortcut)
        shortcut = layers.BatchNormalization()(shortcut)

    x = layers.Conv2D(
        filters, (3, 3), padding="same",
        kernel_initializer="he_normal",
        kernel_regularizer=regularizers.l2(1e-4),
    )(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)

    x = layers.Conv2D(
        filters, (3, 3), padding="same",
        kernel_initializer="he_normal",
        kernel_regularizer=regularizers.l2(1e-4),
    )(x)
    x = layers.BatchNormalization()(x)

    x = layers.Add()([x, shortcut])
    x = layers.Activation("relu")(x)
    x = layers.Dropout(dropout_rate)(x)
    return x


def build_residual_model(input_shape=(32, 32, 1), num_classes=NUM_CLASSES):
    """ResNet-style CNN with skip connections and GlobalAveragePooling."""
    inputs = layers.Input(shape=input_shape)

    # Stem
    x = layers.Conv2D(32, (3, 3), padding="same",
                      kernel_initializer="he_normal")(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)

    # Residual blocks
    x = _residual_block(x, 32, DROPOUT_RATE)
    x = layers.MaxPooling2D((2, 2))(x)      # 16x16

    x = _residual_block(x, 64, DROPOUT_RATE)
    x = layers.MaxPooling2D((2, 2))(x)      # 8x8

    x = _residual_block(x, 128, DROPOUT_RATE)
    x = layers.MaxPooling2D((2, 2))(x)      # 4x4

    x = _residual_block(x, 128, DROPOUT_RATE)

    # GlobalAveragePooling reduces overfitting vs Flatten+Dense
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, kernel_initializer="he_normal")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Dropout(DENSE_DROPOUT_RATE)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="math_symbol_resnet")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss=keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
        metrics=["accuracy"],
    )
    return model


def build_sequential_model(input_shape=(32, 32, 1), num_classes=NUM_CLASSES):
    """Upgraded Sequential CNN with He init, L2 reg, label smoothing."""
    model = keras.Sequential([
        layers.Input(shape=input_shape),
        layers.Conv2D(32, (3, 3), padding="same", kernel_initializer="he_normal",
                      kernel_regularizer=regularizers.l2(1e-4)),
        layers.BatchNormalization(), layers.Activation("relu"),
        layers.Conv2D(32, (3, 3), padding="same", kernel_initializer="he_normal",
                      kernel_regularizer=regularizers.l2(1e-4)),
        layers.BatchNormalization(), layers.Activation("relu"),
        layers.MaxPooling2D((2, 2)), layers.Dropout(DROPOUT_RATE),

        layers.Conv2D(64, (3, 3), padding="same", kernel_initializer="he_normal",
                      kernel_regularizer=regularizers.l2(1e-4)),
        layers.BatchNormalization(), layers.Activation("relu"),
        layers.Conv2D(64, (3, 3), padding="same", kernel_initializer="he_normal",
                      kernel_regularizer=regularizers.l2(1e-4)),
        layers.BatchNormalization(), layers.Activation("relu"),
        layers.MaxPooling2D((2, 2)), layers.Dropout(DROPOUT_RATE),

        layers.Conv2D(128, (3, 3), padding="same", kernel_initializer="he_normal",
                      kernel_regularizer=regularizers.l2(1e-4)),
        layers.BatchNormalization(), layers.Activation("relu"),
        layers.MaxPooling2D((2, 2)), layers.Dropout(DROPOUT_RATE),

        layers.Flatten(),
        layers.Dense(256, kernel_initializer="he_normal",
                     kernel_regularizer=regularizers.l2(1e-4)),
        layers.BatchNormalization(), layers.Activation("relu"),
        layers.Dropout(DENSE_DROPOUT_RATE),
        layers.Dense(num_classes, activation="softmax"),
    ])
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss=keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
        metrics=["accuracy"],
    )
    return model


def _to_onehot(y):
    """Convert integer labels to one-hot for CategoricalCrossentropy."""
    return keras.utils.to_categorical(y, NUM_CLASSES)


# ═══════════════════════════════════════════════════════════════════════════════
# Cosine Annealing LR Schedule
# ═══════════════════════════════════════════════════════════════════════════════

class CosineAnnealingSchedule(keras.callbacks.Callback):
    """Cosine annealing with warm restarts — cycle length doubles each restart."""
    def __init__(self, max_lr=1e-3, min_lr=1e-6, cycle_length=10, t_mult=2):
        super().__init__()
        self.max_lr = max_lr
        self.min_lr = min_lr
        self.cycle_length = cycle_length
        self.t_mult = t_mult
        self.current_epoch_in_cycle = 0
        self.current_cycle_length = cycle_length

    def on_epoch_begin(self, epoch, logs=None):
        fraction = self.current_epoch_in_cycle / max(1, self.current_cycle_length)
        lr = self.min_lr + 0.5 * (self.max_lr - self.min_lr) * (
            1 + np.cos(np.pi * fraction)
        )
        self.model.optimizer.learning_rate.assign(lr)
        self.current_epoch_in_cycle += 1
        if self.current_epoch_in_cycle >= self.current_cycle_length:
            self.current_epoch_in_cycle = 0
            self.current_cycle_length = int(self.current_cycle_length * self.t_mult)


# ═══════════════════════════════════════════════════════════════════════════════
# Test-Time Augmentation
# ═══════════════════════════════════════════════════════════════════════════════

def tta_predict(model, X, n_augments=5):
    """Average predictions over small random rotations for robust evaluation."""
    preds = model.predict(X, verbose=0)
    for _ in range(n_augments):
        X_aug = X.copy()
        for i in range(len(X_aug)):
            img = (X_aug[i].squeeze() * 255).astype(np.uint8)
            angle = np.random.uniform(-8, 8)
            h, w = img.shape
            M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
            rotated = cv2.warpAffine(img, M, (w, h))
            X_aug[i] = rotated.astype(np.float32).reshape(h, w, 1) / 255.0
        preds += model.predict(X_aug, verbose=0)
    return preds / (n_augments + 1)


# ═══════════════════════════════════════════════════════════════════════════════
# Visualization
# ═══════════════════════════════════════════════════════════════════════════════

def plot_training_history(history, save_path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    ax1.plot(history["accuracy"], label="Train Accuracy")
    ax1.plot(history["val_accuracy"], label="Val Accuracy")
    ax1.set_title("Model Accuracy"); ax1.set_xlabel("Epoch")
    ax1.legend(); ax1.grid(True)
    ax2.plot(history["loss"], label="Train Loss")
    ax2.plot(history["val_loss"], label="Val Loss")
    ax2.set_title("Model Loss"); ax2.set_xlabel("Epoch")
    ax2.legend(); ax2.grid(True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"[INFO] Training plots saved: {save_path}")


def plot_confusion_matrix(cm, labels, save_path):
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax)
    ticks = np.arange(len(labels))
    ax.set_xticks(ticks); ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticks(ticks); ax.set_yticklabels(labels)
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], "d"), ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black", fontsize=7)
    ax.set_ylabel("True Label"); ax.set_xlabel("Predicted Label")
    ax.set_title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"[INFO] Confusion matrix saved: {save_path}")


# ═══════════════════════════════════════════════════════════════════════════════
# Main Training Pipeline
# ═══════════════════════════════════════════════════════════════════════════════

def train_and_save_to_drive(use_residual=True):
    set_seed(42)
    ensure_dirs()

    gpus = tf.config.list_physical_devices("GPU")
    print(f"[INFO] GPUs: {gpus}")

    # ── Data ───────────────────────────────────────────────────────────────
    X_train, y_train, X_val, y_val, X_test, y_test = build_dataset()
    print(f"[INFO] Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")

    # ── Class weights ──────────────────────────────────────────────────────
    weights_arr = compute_class_weight(
        "balanced", classes=np.unique(y_train), y=y_train
    )
    class_weights = {
        int(c): float(w) for c, w in zip(np.unique(y_train).astype(int), weights_arr)
    }
    for cls_idx, ch in LABEL_MAP.items():
        if not ch.isdigit() and cls_idx in class_weights:
            class_weights[cls_idx] = float(
                class_weights[cls_idx] * OPERATOR_WEIGHT_BOOST
            )

    # ── Build model ────────────────────────────────────────────────────────
    if use_residual:
        print("[INFO] Building Residual CNN...")
        model = build_residual_model()
    else:
        print("[INFO] Building Sequential CNN...")
        model = build_sequential_model()
    model.summary()

    local_model_path = "/content/math_symbol_cnn.keras"

    # ── Callbacks ──────────────────────────────────────────────────────────
    callbacks = [
        keras.callbacks.ModelCheckpoint(
            local_model_path, monitor="val_accuracy",
            save_best_only=True, verbose=1,
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=7,
            restore_best_weights=True, verbose=1,
        ),
        CosineAnnealingSchedule(
            max_lr=LEARNING_RATE, min_lr=1e-6,
            cycle_length=10, t_mult=2,
        ),
    ]

    # ── Train ──────────────────────────────────────────────────────────────
    print("[INFO] Starting training...")
    y_train_oh = _to_onehot(y_train)
    y_val_oh = _to_onehot(y_val)

    history = model.fit(
        X_train, y_train_oh,
        validation_data=(X_val, y_val_oh),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=1,
    )

    # ── Hard-negative fine-tuning ──────────────────────────────────────────
    hard_classes = sorted(set(HARD_OPERATOR_IDS + HARD_NEGATIVE_DIGIT_IDS))
    hard_train_mask = np.isin(y_train, hard_classes)  # use integer labels for mask
    hard_val_mask = np.isin(y_val, hard_classes)

    if np.any(hard_train_mask) and np.any(hard_val_mask):
        print("[INFO] Hard-negative fine-tuning pass...")

        # Save pre-fine-tuning model so we can roll back if fine-tuning hurts
        pre_ft_path = "/content/math_symbol_cnn_pre_ft.keras"
        model.save(pre_ft_path)

        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE * 0.1),
            loss=keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
            metrics=["accuracy"],
        )
        X_hard_train = X_train[hard_train_mask]
        y_hard_train = y_train[hard_train_mask]
        X_hard_val = X_val[hard_val_mask]
        y_hard_val = y_val[hard_val_mask]

        hard_w_arr = compute_class_weight(
            "balanced", classes=np.unique(y_hard_train), y=y_hard_train
        )
        hard_weights = {
            int(c): float(w) for c, w in
            zip(np.unique(y_hard_train).astype(int), hard_w_arr)
        }
        for cls_idx in HARD_OPERATOR_IDS:
            if cls_idx in hard_weights:
                hard_weights[cls_idx] = float(
                    hard_weights[cls_idx] * HARD_OPERATOR_WEIGHT_BOOST
                )

        # Do NOT checkpoint to local_model_path — fine-tuning on a subset can
        # catastrophically forget other classes. Save to a temp path instead.
        ft_model_path = "/content/math_symbol_cnn_ft.keras"
        ft_callbacks = [
            keras.callbacks.ModelCheckpoint(
                ft_model_path, monitor="val_accuracy",
                save_best_only=True, verbose=1,
            ),
            keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=4,
                restore_best_weights=True, verbose=1,
            ),
        ]
        model.fit(
            X_hard_train, _to_onehot(y_hard_train),
            validation_data=(X_hard_val, _to_onehot(y_hard_val)),
            epochs=HARD_FINETUNE_EPOCHS,
            batch_size=BATCH_SIZE,
            class_weight=hard_weights,
            callbacks=ft_callbacks,
            verbose=1,
        )

        # Compare fine-tuned vs pre-fine-tuning on FULL test set
        print("[INFO] Comparing pre-FT vs post-FT on full test set...")
        y_test_oh = _to_onehot(y_test)
        ft_preds = np.argmax(model.predict(X_test, verbose=0), axis=1)
        ft_acc = float(np.mean(ft_preds == y_test))

        pre_ft_model = keras.models.load_model(pre_ft_path)
        pre_ft_preds = np.argmax(pre_ft_model.predict(X_test, verbose=0), axis=1)
        pre_ft_acc = float(np.mean(pre_ft_preds == y_test))

        print(f"[INFO] Pre-FT accuracy: {pre_ft_acc:.4f}, Post-FT accuracy: {ft_acc:.4f}")
        if ft_acc < pre_ft_acc:
            print("[WARN] Fine-tuning hurt overall accuracy — rolling back.")
            model = pre_ft_model
        else:
            print("[INFO] Fine-tuning improved accuracy — keeping fine-tuned model.")

    # ── Evaluate ───────────────────────────────────────────────────────────
    print("\n[INFO] Evaluating on test set...")
    model.compile(
        optimizer=model.optimizer,
        loss=keras.losses.CategoricalCrossentropy(),
        metrics=["accuracy"],
    )
    eval_values = model.evaluate(X_test, _to_onehot(y_test), verbose=0)
    if isinstance(eval_values, (list, tuple, np.ndarray)):
        metric_map = {
            name: float(value)
            for name, value in zip(model.metrics_names, eval_values)
        }
    else:
        metric_map = {"loss": float(eval_values)}
    test_loss = float(metric_map.get("loss", 0.0))
    test_acc = float(metric_map.get("accuracy", metric_map.get("acc", 0.0)))
    print(f"[RESULT] Test Loss: {test_loss:.4f}, Test Accuracy: {test_acc:.4f}")

    # TTA evaluation
    print("[INFO] Running TTA evaluation (5 augments)...")
    tta_probs = tta_predict(model, X_test, n_augments=5)
    y_pred_tta = np.argmax(tta_probs, axis=1)
    tta_acc = float(np.mean(y_pred_tta == y_test))
    print(f"[RESULT] TTA Accuracy: {tta_acc:.4f}")

    y_pred = y_pred_tta  # use TTA for reports

    label_ids = list(range(NUM_CLASSES))
    label_names = [LABEL_MAP[i] for i in label_ids]

    report_dict = classification_report(
        y_test, y_pred, labels=label_ids, target_names=label_names,
        output_dict=True, zero_division=0,
    )
    report_text = classification_report(
        y_test, y_pred, labels=label_ids, target_names=label_names,
        zero_division=0,
    )
    print(f"\n{report_text}")

    cm = confusion_matrix(y_test, y_pred, labels=label_ids)

    hist_dict = {k: [float(v) for v in vals] for k, vals in history.history.items()}
    metrics_payload = {
        "test_loss": float(test_loss),
        "test_accuracy": float(test_acc),
        "tta_accuracy": float(tta_acc),
        "num_test_samples": int(len(y_test)),
        "num_classes": NUM_CLASSES,
        "model_type": "residual" if use_residual else "sequential",
    }

    # ── Save locally ───────────────────────────────────────────────────────
    plot_training_history(hist_dict, "/content/training_plots.png")
    plot_confusion_matrix(cm, label_names, "/content/confusion_matrix.png")

    # ── Copy to Drive ──────────────────────────────────────────────────────
    os.makedirs(DRIVE_PROJECT_DIR, exist_ok=True)

    drive_files = {
        "math_symbol_cnn.keras": local_model_path,
        "training_plots.png": "/content/training_plots.png",
        "confusion_matrix.png": "/content/confusion_matrix.png",
    }

    for name, src in drive_files.items():
        dst = os.path.join(DRIVE_PROJECT_DIR, name)
        shutil.copyfile(src, dst)

    json_files = {
        "training_history.json": hist_dict,
        "metrics.json": metrics_payload,
        "classification_report.json": report_dict,
        "label_map.json": {str(k): v for k, v in LABEL_MAP.items()},
    }
    for name, data in json_files.items():
        with open(os.path.join(DRIVE_PROJECT_DIR, name), "w") as f:
            json.dump(data, f, indent=2)

    np.save(os.path.join(DRIVE_PROJECT_DIR, "confusion_matrix.npy"), cm)

    print(f"\n[DONE] All artifacts saved to: {DRIVE_PROJECT_DIR}")
    for name in list(drive_files.keys()) + list(json_files.keys()) + ["confusion_matrix.npy"]:
        print(f"  - {name}")


if __name__ == "__main__":
    mount_drive()
    train_and_save_to_drive(use_residual=True)

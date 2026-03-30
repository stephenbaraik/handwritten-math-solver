"""Central configuration for the Handwritten Math Equation Recognizer."""

import os

# ── Paths ──────────────────────────────────────────────────────────────────────
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
RAW_DATA_DIR = os.path.join(PROJECT_ROOT, "data", "raw")
PROCESSED_DATA_DIR = os.path.join(PROJECT_ROOT, "data", "processed")
MODEL_DIR = os.path.join(PROJECT_ROOT, "models")
MODEL_SAVE_PATH = os.path.join(MODEL_DIR, "math_symbol_cnn.keras")
HISTORY_PATH = os.path.join(MODEL_DIR, "training_history.json")
LABEL_MAP_PATH = os.path.join(PROCESSED_DATA_DIR, "label_map.json")

# ── HASYv2 ─────────────────────────────────────────────────────────────────────
HASYV2_URL = "https://zenodo.org/record/259444/files/HASYv2.tar.bz2"
HASYV2_DIR = os.path.join(RAW_DATA_DIR, "hasyv2")

# ── Image ──────────────────────────────────────────────────────────────────────
IMG_SIZE = 32  # HASYv2 native; MNIST 28x28 gets resized up

# ── Classes ────────────────────────────────────────────────────────────────────
# Unified label map: class_index -> display character
LABEL_MAP = {
    0: "0",
    1: "1",
    2: "2",
    3: "3",
    4: "4",
    5: "5",
    6: "6",
    7: "7",
    8: "8",
    9: "9",
    10: "+",
    11: "-",
    12: "*",
    13: "/",
    14: "(",
    15: ")",
}

NUM_CLASSES = len(LABEL_MAP)

# HASYv2 LaTeX symbol names -> our unified class index
HASYV2_SYMBOL_MAP = {
    "\\+": 10,
    "-": 11,
    "\\times": 12,
    "\\div": 13,
    "(": 14,
    ")": 15,
}

# ── Hyperparameters ────────────────────────────────────────────────────────────
BATCH_SIZE = 64
EPOCHS = 30
LEARNING_RATE = 0.001
DROPOUT_RATE = 0.25
DENSE_DROPOUT_RATE = 0.5
VALIDATION_SPLIT = 0.15
TEST_SPLIT = 0.15

# ── Augmentation ───────────────────────────────────────────────────────────────
ROTATION_RANGE = 15
WIDTH_SHIFT = 0.1
HEIGHT_SHIFT = 0.1
ZOOM_RANGE = 0.1
SHEAR_RANGE = 0.1
TARGET_SAMPLES_PER_CLASS = 5000
TARGET_OPERATOR_SAMPLES_PER_CLASS = 12000

# ── Segmentation ───────────────────────────────────────────────────────────────
MIN_CONTOUR_AREA = 50
MERGE_OVERLAP_THRESH = 0.4
MERGE_GAP_THRESH = 15
DILATION_KERNEL_SIZE = 3
DILATION_ITERATIONS = 1

# Per-class confidence floor for operator post-processing in inference
PLUS_MIN_CONFIDENCE = 0.08

# Training emphasis for operators, useful when + is confused with / or *
OPERATOR_WEIGHT_BOOST = 1.75

# Hard-negative fine-tuning (focus on commonly confused symbols)
HARD_FINETUNE_EPOCHS = 6
HARD_OPERATOR_IDS = [10, 11, 12, 13]
HARD_NEGATIVE_DIGIT_IDS = [1, 7, 8]
HARD_OPERATOR_WEIGHT_BOOST = 2.4

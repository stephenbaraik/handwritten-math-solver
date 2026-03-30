"""
Colab GPU (T4) training script for the Handwritten Math Equation Recognizer.

Run in Google Colab or VS Code Colab extension.
It mounts Google Drive, trains the model on GPU, and saves model + analytics
artifacts directly into Drive for local Streamlit inference.
"""

import json
import os
import random
import shutil
import tarfile
import urllib.request

import cv2
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.datasets import mnist
from tensorflow.keras.preprocessing.image import ImageDataGenerator


# -----------------------------
# Configuration
# -----------------------------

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

DROPOUT_RATE = 0.25
DENSE_DROPOUT_RATE = 0.5

HASYV2_URL = "https://zenodo.org/record/259444/files/HASYv2.tar.bz2"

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

HASYV2_SYMBOL_MAP = {
    "\\+": 10,
    "-": 11,
    "\\times": 12,
    "\\div": 13,
    "(": 14,
    ")": 15,
}


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def mount_drive():
    try:
        from google.colab import drive

        drive.mount("/content/drive", force_remount=True)
    except Exception as exc:
        raise RuntimeError(
            "Drive mount failed. Run this inside Google Colab runtime."
        ) from exc


def ensure_dirs():
    os.makedirs(RAW_DATA_DIR, exist_ok=True)
    os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)
    os.makedirs(DRIVE_PROJECT_DIR, exist_ok=True)


def download_hasyv2(dest_dir: str) -> str:
    os.makedirs(dest_dir, exist_ok=True)
    archive_path = os.path.join(dest_dir, "HASYv2.tar.bz2")
    extracted_dir = os.path.join(dest_dir, "HASYv2")

    if os.path.isdir(extracted_dir):
        print("[INFO] HASYv2 already extracted.")
        return extracted_dir

    if not os.path.isfile(archive_path):
        print("[INFO] Downloading HASYv2...")
        urllib.request.urlretrieve(HASYV2_URL, archive_path)
        print("[INFO] Download complete.")

    print("[INFO] Extracting HASYv2...")
    with tarfile.open(archive_path, "r:bz2") as tar:
        for member in tar.getmembers():
            member_path = os.path.abspath(os.path.join(dest_dir, member.name))
            if not member_path.startswith(os.path.abspath(dest_dir)):
                raise RuntimeError("Blocked unsafe path in archive extraction.")
        tar.extractall(dest_dir)
    print("[INFO] Extraction complete.")
    return extracted_dir


def load_and_filter_hasyv2(hasy_dir: str):
    import csv

    symbols_csv = os.path.join(hasy_dir, "symbols.csv")
    labels_csv = os.path.join(hasy_dir, "hasy-data-labels.csv")

    latex_to_symbol_id = {}
    with open(symbols_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter=";")
        for row in reader:
            latex = row["latex"].strip()
            sid = int(row["symbol_id"].strip())
            if latex in HASYV2_SYMBOL_MAP:
                latex_to_symbol_id[latex] = sid

    sid_to_class = {
        sid: HASYV2_SYMBOL_MAP[latex] for latex, sid in latex_to_symbol_id.items()
    }

    if not sid_to_class:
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
                        if img.shape != (32, 32):
                            img = cv2.resize(img, (32, 32))
                        img = 255 - img
                        images.append(img)
                        labels.append(sid_to_class[sid])

    X = np.array(images, dtype=np.uint8)
    y = np.array(labels, dtype=np.int32)
    print(f"[INFO] HASYv2 operators loaded: {len(X)} samples")
    return X, y


def load_and_resize_mnist(target_size: int = 32):
    (X_train, y_train), (X_test, y_test) = mnist.load_data()
    X = np.concatenate([X_train, X_test], axis=0)
    y = np.concatenate([y_train, y_test], axis=0)

    if target_size != 28:
        resized = np.zeros((len(X), target_size, target_size), dtype=np.uint8)
        for i in range(len(X)):
            resized[i] = cv2.resize(
                X[i], (target_size, target_size), interpolation=cv2.INTER_AREA
            )
        X = resized

    print(f"[INFO] MNIST loaded: {len(X)} samples")
    return X, y.astype(np.int32)


def generate_synthetic_operators():
    display_chars = {10: "+", 11: "-", 12: "x", 13: "/", 14: "(", 15: ")"}
    images = []
    labels = []
    samples_per = 1000

    for cls_idx, char in display_chars.items():
        for _ in range(samples_per):
            img = np.zeros((32, 32), dtype=np.uint8)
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

            angle = np.random.uniform(-15, 15)
            M = cv2.getRotationMatrix2D((16, 16), angle, 1.0)
            img = cv2.warpAffine(img, M, (32, 32))

            images.append(img)
            labels.append(cls_idx)

    return np.array(images, dtype=np.uint8), np.array(labels, dtype=np.int32)


def augment_minority_classes(X, y, target_count: int):
    datagen = ImageDataGenerator(
        rotation_range=ROTATION_RANGE,
        width_shift_range=WIDTH_SHIFT,
        height_shift_range=HEIGHT_SHIFT,
        zoom_range=ZOOM_RANGE,
        shear_range=SHEAR_RANGE,
        fill_mode="nearest",
    )

    X_all = [X]
    y_all = [y]

    for cls in np.unique(y):
        cls_mask = y == cls
        cls_count = int(np.sum(cls_mask))
        if cls_count >= target_count:
            continue

        needed = target_count - cls_count
        X_cls = X[cls_mask].reshape(-1, IMG_SIZE, IMG_SIZE, 1)
        augmented_batches = []

        for batch in datagen.flow(X_cls, batch_size=min(32, len(X_cls)), shuffle=True):
            augmented_batches.append(batch)
            if sum(len(b) for b in augmented_batches) >= needed:
                break

        X_new = np.concatenate(augmented_batches, axis=0)[:needed]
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
        X_hasy, y_hasy = generate_synthetic_operators()

    X = np.concatenate([X_mnist, X_hasy], axis=0)
    y = np.concatenate([y_mnist, y_hasy], axis=0)
    X, y = augment_minority_classes(X, y, TARGET_SAMPLES_PER_CLASS)

    X = X.astype(np.float32) / 255.0
    X = X.reshape(-1, IMG_SIZE, IMG_SIZE, 1)

    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=(VALIDATION_SPLIT + TEST_SPLIT),
        random_state=42,
        stratify=y,
    )
    relative_test = TEST_SPLIT / (VALIDATION_SPLIT + TEST_SPLIT)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=relative_test,
        random_state=42,
        stratify=y_temp,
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


def build_model(input_shape=(32, 32, 1), num_classes=NUM_CLASSES):
    model = keras.Sequential(
        [
            layers.Input(shape=input_shape),
            layers.Conv2D(32, (3, 3), padding="same", activation="relu"),
            layers.BatchNormalization(),
            layers.Conv2D(32, (3, 3), padding="same", activation="relu"),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(DROPOUT_RATE),
            layers.Conv2D(64, (3, 3), padding="same", activation="relu"),
            layers.BatchNormalization(),
            layers.Conv2D(64, (3, 3), padding="same", activation="relu"),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(DROPOUT_RATE),
            layers.Conv2D(128, (3, 3), padding="same", activation="relu"),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(DROPOUT_RATE),
            layers.Flatten(),
            layers.Dense(256, activation="relu"),
            layers.BatchNormalization(),
            layers.Dropout(DENSE_DROPOUT_RATE),
            layers.Dense(num_classes, activation="softmax"),
        ]
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def train_and_save_to_drive():
    set_seed(42)
    ensure_dirs()

    gpus = tf.config.list_physical_devices("GPU")
    print("[INFO] GPUs:", gpus)

    X_train, y_train, X_val, y_val, X_test, y_test = build_dataset()

    class_weights_arr = compute_class_weight(
        class_weight="balanced", classes=np.unique(y_train), y=y_train
    )
    class_weights = {
        int(c): float(w)
        for c, w in zip(np.unique(y_train).astype(int), class_weights_arr)
    }

    model = build_model()

    local_model_path = "/content/math_symbol_cnn.keras"
    callbacks = [
        keras.callbacks.ModelCheckpoint(
            local_model_path,
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=7, restore_best_weights=True, verbose=1
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6, verbose=1
        ),
    ]

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=1,
    )

    eval_values = model.evaluate(X_test, y_test, verbose=0)
    if isinstance(eval_values, (list, tuple, np.ndarray)):
        metric_map = {
            name: float(value) for name, value in zip(model.metrics_names, eval_values)
        }
    else:
        metric_map = {"loss": float(eval_values)}
    test_loss = float(metric_map.get("loss", 0.0))
    test_acc = float(metric_map.get("accuracy", metric_map.get("acc", 0.0)))

    y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)
    label_names = [LABEL_MAP[i] for i in range(NUM_CLASSES)]
    report_dict = classification_report(
        y_test,
        y_pred,
        target_names=label_names,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y_test, y_pred, labels=list(range(NUM_CLASSES)))

    hist_dict = {k: [float(v) for v in vals] for k, vals in history.history.items()}
    metrics_payload = {
        "test_loss": test_loss,
        "test_accuracy": test_acc,
        "num_test_samples": int(len(y_test)),
        "num_classes": NUM_CLASSES,
    }

    os.makedirs(DRIVE_PROJECT_DIR, exist_ok=True)
    drive_model = os.path.join(DRIVE_PROJECT_DIR, "math_symbol_cnn.keras")
    drive_history = os.path.join(DRIVE_PROJECT_DIR, "training_history.json")
    drive_metrics = os.path.join(DRIVE_PROJECT_DIR, "metrics.json")
    drive_report = os.path.join(DRIVE_PROJECT_DIR, "classification_report.json")
    drive_cm = os.path.join(DRIVE_PROJECT_DIR, "confusion_matrix.npy")
    drive_label_map = os.path.join(DRIVE_PROJECT_DIR, "label_map.json")

    shutil.copyfile(local_model_path, drive_model)
    with open(drive_history, "w") as f:
        json.dump(hist_dict, f, indent=2)
    with open(drive_metrics, "w") as f:
        json.dump(metrics_payload, f, indent=2)
    with open(drive_report, "w") as f:
        json.dump(report_dict, f, indent=2)
    np.save(drive_cm, cm)
    with open(drive_label_map, "w") as f:
        json.dump({str(k): v for k, v in LABEL_MAP.items()}, f, indent=2)

    print("[DONE] Saved to Drive:")
    print(" -", drive_model)
    print(" -", drive_history)
    print(" -", drive_metrics)
    print(" -", drive_report)
    print(" -", drive_cm)
    print(" -", drive_label_map)


if __name__ == "__main__":
    mount_drive()
    train_and_save_to_drive()

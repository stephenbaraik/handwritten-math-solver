"""
Training script: loads processed data, trains the CNN, saves the best model.

Usage:
    python -m src.train
"""

import os
import json
from typing import Any, cast

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow import keras

import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from src.model import build_model


def load_data():
    """Load preprocessed .npy arrays."""
    d = config.PROCESSED_DATA_DIR
    X_train = np.load(os.path.join(d, "X_train.npy"))
    y_train = np.load(os.path.join(d, "y_train.npy"))
    X_val = np.load(os.path.join(d, "X_val.npy"))
    y_val = np.load(os.path.join(d, "y_val.npy"))
    X_test = np.load(os.path.join(d, "X_test.npy"))
    y_test = np.load(os.path.join(d, "y_test.npy"))
    return X_train, y_train, X_val, y_val, X_test, y_test


def compute_weights(y_train: np.ndarray) -> dict:
    """Compute class weights to handle imbalanced classes."""
    classes = np.unique(y_train)
    weights = compute_class_weight("balanced", classes=classes, y=y_train)
    class_weights = dict(zip(classes.astype(int), weights))

    # Emphasize operators to reduce confusion with digits.
    for cls_idx, ch in config.LABEL_MAP.items():
        if not ch.isdigit() and cls_idx in class_weights:
            class_weights[cls_idx] = float(
                class_weights[cls_idx] * config.OPERATOR_WEIGHT_BOOST
            )
    return class_weights


def plot_history(history: dict, save_dir: str):
    """Save accuracy and loss plots."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(history["accuracy"], label="Train Accuracy")
    ax1.plot(history["val_accuracy"], label="Val Accuracy")
    ax1.set_title("Model Accuracy")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Accuracy")
    ax1.legend()
    ax1.grid(True)

    ax2.plot(history["loss"], label="Train Loss")
    ax2.plot(history["val_loss"], label="Val Loss")
    ax2.set_title("Model Loss")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Loss")
    ax2.legend()
    ax2.grid(True)

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "training_plots.png"), dpi=150)
    plt.close()
    print(f"[INFO] Training plots saved to {save_dir}/training_plots.png")


def train_model():
    """Full training pipeline."""
    os.makedirs(config.MODEL_DIR, exist_ok=True)

    # Load data
    print("[INFO] Loading data …")
    X_train, y_train, X_val, y_val, X_test, y_test = load_data()
    print(f"[INFO] Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")

    # Class weights
    class_weights = compute_weights(y_train)
    print(f"[INFO] Class weights: {class_weights}")

    # Build model
    model = build_model()
    model.summary()

    # Callbacks
    callbacks = [
        keras.callbacks.ModelCheckpoint(
            config.MODEL_SAVE_PATH,
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=7,
            restore_best_weights=True,
            verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-6,
            verbose=1,
        ),
    ]

    # Train
    print("[INFO] Starting training …")
    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=config.EPOCHS,
        batch_size=config.BATCH_SIZE,
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=1,
    )

    # Save history
    hist_dict = {k: [float(v) for v in vals] for k, vals in history.history.items()}
    with open(config.HISTORY_PATH, "w") as f:
        json.dump(hist_dict, f, indent=2)

    # Plot
    plot_history(hist_dict, config.MODEL_DIR)

    # Optional hard-negative fine-tuning for operator/digit confusion
    hard_classes = sorted(
        set(config.HARD_OPERATOR_IDS + config.HARD_NEGATIVE_DIGIT_IDS)
    )
    hard_mask_train = np.isin(y_train, hard_classes)
    hard_mask_val = np.isin(y_val, hard_classes)

    if np.any(hard_mask_train) and np.any(hard_mask_val):
        print("[INFO] Starting hard-negative fine-tuning pass …")
        X_hard_train = X_train[hard_mask_train]
        y_hard_train = y_train[hard_mask_train]
        X_hard_val = X_val[hard_mask_val]
        y_hard_val = y_val[hard_mask_val]

        hard_weights = compute_weights(y_hard_train)
        for cls_idx in config.HARD_OPERATOR_IDS:
            if cls_idx in hard_weights:
                hard_weights[cls_idx] = float(
                    hard_weights[cls_idx] * config.HARD_OPERATOR_WEIGHT_BOOST
                )

        model.fit(
            X_hard_train,
            y_hard_train,
            validation_data=(X_hard_val, y_hard_val),
            epochs=config.HARD_FINETUNE_EPOCHS,
            batch_size=config.BATCH_SIZE,
            class_weight=hard_weights,
            callbacks=callbacks,
            verbose=1,
        )

    # Evaluate on test set
    print("\n[INFO] Evaluating on test set …")
    eval_values = model.evaluate(X_test, y_test, verbose=0)
    if isinstance(eval_values, (list, tuple, np.ndarray)):
        metric_map = {
            name: float(value) for name, value in zip(model.metrics_names, eval_values)
        }
    else:
        metric_map = {"loss": float(eval_values)}
    test_loss = float(metric_map.get("loss", 0.0))
    test_acc = float(metric_map.get("accuracy", metric_map.get("acc", 0.0)))
    print(f"[RESULT] Test Loss: {test_loss:.4f}, Test Accuracy: {test_acc:.4f}")

    # Classification report
    y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)
    label_names = [config.LABEL_MAP[i] for i in range(config.NUM_CLASSES)]
    report_dict = cast(
        dict[str, Any],
        classification_report(
            y_test,
            y_pred,
            target_names=label_names,
            output_dict=True,
            zero_division=cast(Any, 0),
        ),
    )
    report_text = classification_report(
        y_test,
        y_pred,
        target_names=label_names,
        zero_division=cast(Any, 0),
    )
    print(f"\n{cast(str, report_text)}")

    cm = confusion_matrix(y_test, y_pred, labels=list(range(config.NUM_CLASSES)))

    metrics_payload = {
        "test_loss": float(test_loss),
        "test_accuracy": float(test_acc),
        "num_test_samples": int(len(y_test)),
        "num_classes": int(config.NUM_CLASSES),
    }

    with open(os.path.join(config.MODEL_DIR, "metrics.json"), "w") as f:
        json.dump(metrics_payload, f, indent=2)
    with open(os.path.join(config.MODEL_DIR, "classification_report.json"), "w") as f:
        json.dump(report_dict, f, indent=2)
    np.save(os.path.join(config.MODEL_DIR, "confusion_matrix.npy"), cm)

    print(f"[INFO] Saved model metrics to {config.MODEL_DIR}/metrics.json")
    print(
        f"[INFO] Saved classification report to {config.MODEL_DIR}/classification_report.json"
    )
    print(f"[INFO] Saved confusion matrix to {config.MODEL_DIR}/confusion_matrix.npy")

    print("[DONE] Training complete. Model saved to:", config.MODEL_SAVE_PATH)


if __name__ == "__main__":
    train_model()

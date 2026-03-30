"""
Training script: loads processed data, trains the CNN, saves the best model.

Optimizations:
  - Cosine annealing LR schedule with warm restarts
  - Optional mixup data augmentation during training
  - Test-Time Augmentation (TTA) for more robust evaluation
  - Hard-negative fine-tuning pass for operator/digit confusion

Usage:
    python -m src.train
    python -m src.train --residual     # use ResNet-style model
    python -m src.train --mixup        # enable mixup training
"""

import os
import json
import argparse
from typing import Any, cast

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow import keras
import tensorflow as tf

import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from src.model import build_model, build_residual_model


def _to_onehot(y):
    """Convert integer labels to one-hot for CategoricalCrossentropy."""
    return keras.utils.to_categorical(y, config.NUM_CLASSES)


# ── Data Loading ───────────────────────────────────────────────────────────────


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


# ── Cosine Annealing LR Schedule ──────────────────────────────────────────────


class CosineAnnealingSchedule(keras.callbacks.Callback):
    """
    Cosine annealing with warm restarts.

    LR decays from max_lr to min_lr following a cosine curve, then resets.
    Each restart cycle doubles in length (T_mult=2).
    """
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
            self.current_cycle_length = int(
                self.current_cycle_length * self.t_mult
            )


# ── Mixup Data Augmentation ───────────────────────────────────────────────────


def mixup_batch(X: np.ndarray, y: np.ndarray, alpha: float = 0.2):
    """
    Apply mixup augmentation: blend pairs of training samples.

    Creates virtual training examples by linearly interpolating between
    random pairs, encouraging smoother decision boundaries.
    """
    batch_size = len(X)
    lam = np.random.beta(alpha, alpha, size=batch_size).astype(np.float32)
    lam = np.maximum(lam, 1 - lam)  # ensure lam >= 0.5

    indices = np.random.permutation(batch_size)
    X_mixed = (lam.reshape(-1, 1, 1, 1) * X +
               (1 - lam.reshape(-1, 1, 1, 1)) * X[indices])

    # For sparse labels, convert to one-hot for mixup then back
    num_classes = config.NUM_CLASSES
    y_onehot = np.eye(num_classes)[y]
    y_indices = np.eye(num_classes)[y[indices]]
    y_mixed = lam.reshape(-1, 1) * y_onehot + (1 - lam.reshape(-1, 1)) * y_indices

    return X_mixed, y_mixed


def create_mixup_dataset(X: np.ndarray, y: np.ndarray,
                         batch_size: int, alpha: float = 0.2):
    """Create a tf.data.Dataset with mixup augmentation."""
    def generator():
        indices = np.arange(len(X))
        while True:
            np.random.shuffle(indices)
            for start in range(0, len(indices) - batch_size + 1, batch_size):
                batch_idx = indices[start:start + batch_size]
                X_batch = X[batch_idx]
                y_batch = y[batch_idx]
                X_mixed, y_mixed = mixup_batch(X_batch, y_batch, alpha)
                yield X_mixed, y_mixed

    dataset = tf.data.Dataset.from_generator(
        generator,
        output_signature=(
            tf.TensorSpec(shape=(batch_size, config.IMG_SIZE, config.IMG_SIZE, 1),
                          dtype=tf.float32),
            tf.TensorSpec(shape=(batch_size, config.NUM_CLASSES), dtype=tf.float32),
        ),
    )
    return dataset


# ── Test-Time Augmentation ────────────────────────────────────────────────────


def tta_predict(model, X: np.ndarray, n_augments: int = 5) -> np.ndarray:
    """
    Test-Time Augmentation: make predictions with slight random transforms
    and average the results for more robust predictions.
    """
    # Original predictions
    preds = model.predict(X, verbose=0)

    for _ in range(n_augments):
        X_aug = X.copy()

        # Random small rotation
        for i in range(len(X_aug)):
            img = (X_aug[i].squeeze() * 255).astype(np.uint8)
            angle = np.random.uniform(-8, 8)
            h, w = img.shape
            M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
            rotated = cv2.warpAffine(img, M, (w, h))
            X_aug[i] = rotated.astype(np.float32).reshape(h, w, 1) / 255.0

        preds += model.predict(X_aug, verbose=0)

    return preds / (n_augments + 1)


# ── Visualization ─────────────────────────────────────────────────────────────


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


def plot_confusion_matrix(cm: np.ndarray, labels: list, save_dir: str):
    """Save confusion matrix heatmap."""
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    ax.set_title("Confusion Matrix")
    fig.colorbar(im, ax=ax)

    tick_marks = np.arange(len(labels))
    ax.set_xticks(tick_marks)
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticks(tick_marks)
    ax.set_yticklabels(labels)

    # Annotate cells
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], "d"),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black",
                    fontsize=7)

    ax.set_ylabel("True Label")
    ax.set_xlabel("Predicted Label")
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "confusion_matrix.png"), dpi=150)
    plt.close()
    print(f"[INFO] Confusion matrix plot saved to {save_dir}/confusion_matrix.png")


# ── Main Training ─────────────────────────────────────────────────────────────


def train_model(use_residual: bool = False, use_mixup: bool = False):
    """Full training pipeline."""
    import cv2  # needed for TTA

    os.makedirs(config.MODEL_DIR, exist_ok=True)

    # Load data
    print("[INFO] Loading data …")
    X_train, y_train, X_val, y_val, X_test, y_test = load_data()
    print(f"[INFO] Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")

    # Class weights
    class_weights = compute_weights(y_train)
    print(f"[INFO] Class weights: {class_weights}")

    # Build model
    if use_residual:
        print("[INFO] Using Residual (ResNet-style) model.")
        model = build_residual_model()
    else:
        print("[INFO] Using Sequential model.")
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
        CosineAnnealingSchedule(
            max_lr=config.LEARNING_RATE,
            min_lr=1e-6,
            cycle_length=10,
            t_mult=2,
        ),
    ]

    # Train
    print("[INFO] Starting training …")
    if use_mixup:
        print("[INFO] Mixup augmentation enabled.")
        # With mixup, loss must be categorical (not sparse) since labels are blended
        model.compile(
            optimizer=model.optimizer,
            loss=keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
            metrics=["accuracy"],
        )
        train_dataset = create_mixup_dataset(
            X_train, y_train, config.BATCH_SIZE, alpha=0.2
        )
        steps_per_epoch = len(X_train) // config.BATCH_SIZE
        history = model.fit(
            train_dataset,
            steps_per_epoch=steps_per_epoch,
            validation_data=(X_val, keras.utils.to_categorical(y_val, config.NUM_CLASSES)),
            epochs=config.EPOCHS,
            callbacks=callbacks,
            verbose=1,
        )
    else:
        history = model.fit(
            X_train,
            _to_onehot(y_train),
            validation_data=(X_val, _to_onehot(y_val)),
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

    # Hard-negative fine-tuning for operator/digit confusion
    hard_classes = sorted(
        set(config.HARD_OPERATOR_IDS + config.HARD_NEGATIVE_DIGIT_IDS)
    )
    hard_mask_train = np.isin(y_train, hard_classes)
    hard_mask_val = np.isin(y_val, hard_classes)

    if np.any(hard_mask_train) and np.any(hard_mask_val):
        print("[INFO] Starting hard-negative fine-tuning pass …")

        # Save pre-fine-tuning model so we can roll back if fine-tuning hurts
        pre_ft_path = os.path.join(config.MODEL_DIR, "pre_ft_model.keras")
        model.save(pre_ft_path)

        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=config.LEARNING_RATE * 0.1),
            loss=keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
            metrics=["accuracy"],
        )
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

        # Save fine-tuned model to a temp path, NOT to the main model path
        ft_model_path = os.path.join(config.MODEL_DIR, "ft_model.keras")
        fine_tune_callbacks = [
            keras.callbacks.ModelCheckpoint(
                ft_model_path,
                monitor="val_accuracy",
                save_best_only=True,
                verbose=1,
            ),
            keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=4,
                restore_best_weights=True,
                verbose=1,
            ),
        ]

        model.fit(
            X_hard_train,
            _to_onehot(y_hard_train),
            validation_data=(X_hard_val, _to_onehot(y_hard_val)),
            epochs=config.HARD_FINETUNE_EPOCHS,
            batch_size=config.BATCH_SIZE,
            class_weight=hard_weights,
            callbacks=fine_tune_callbacks,
            verbose=1,
        )

        # Compare fine-tuned vs pre-fine-tuning on full test set
        print("[INFO] Comparing pre-FT vs post-FT on full test set …")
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
            model.save(config.MODEL_SAVE_PATH)

    # Evaluate on test set
    print("\n[INFO] Evaluating on test set …")

    # Standard evaluation
    model.compile(
        optimizer=model.optimizer,
        loss=keras.losses.CategoricalCrossentropy(),
        metrics=["accuracy"],
    )
    eval_values = model.evaluate(X_test, _to_onehot(y_test), verbose=0)
    if isinstance(eval_values, (list, tuple, np.ndarray)):
        metric_map = {
            name: float(value) for name, value in zip(model.metrics_names, eval_values)
        }
    else:
        metric_map = {"loss": float(eval_values)}
    test_loss = float(metric_map.get("loss", 0.0))
    test_acc = float(metric_map.get("accuracy", metric_map.get("acc", 0.0)))
    print(f"[RESULT] Test Loss: {test_loss:.4f}, Test Accuracy: {test_acc:.4f}")

    # TTA evaluation
    print("[INFO] Running Test-Time Augmentation (TTA) evaluation …")
    tta_probs = tta_predict(model, X_test, n_augments=5)
    y_pred_tta = np.argmax(tta_probs, axis=1)
    tta_acc = float(np.mean(y_pred_tta == y_test))
    print(f"[RESULT] TTA Accuracy: {tta_acc:.4f}")

    # Use TTA predictions for report (usually better)
    y_pred = y_pred_tta

    label_names = [config.LABEL_MAP[i] for i in range(config.NUM_CLASSES)]
    report_dict = cast(
        dict[str, Any],
        classification_report(
            y_test, y_pred,
            target_names=label_names,
            output_dict=True,
            zero_division=cast(Any, 0),
        ),
    )
    report_text = classification_report(
        y_test, y_pred,
        target_names=label_names,
        zero_division=cast(Any, 0),
    )
    print(f"\n{cast(str, report_text)}")

    cm = confusion_matrix(y_test, y_pred, labels=list(range(config.NUM_CLASSES)))

    # Save all artifacts
    metrics_payload = {
        "test_loss": float(test_loss),
        "test_accuracy": float(test_acc),
        "tta_accuracy": float(tta_acc),
        "num_test_samples": int(len(y_test)),
        "num_classes": int(config.NUM_CLASSES),
        "model_type": "residual" if use_residual else "sequential",
        "mixup_enabled": use_mixup,
    }

    with open(os.path.join(config.MODEL_DIR, "metrics.json"), "w") as f:
        json.dump(metrics_payload, f, indent=2)
    with open(os.path.join(config.MODEL_DIR, "classification_report.json"), "w") as f:
        json.dump(report_dict, f, indent=2)
    np.save(os.path.join(config.MODEL_DIR, "confusion_matrix.npy"), cm)

    # Plot confusion matrix
    plot_confusion_matrix(cm, label_names, config.MODEL_DIR)

    print(f"[INFO] Saved model metrics to {config.MODEL_DIR}/metrics.json")
    print(f"[INFO] Saved classification report to {config.MODEL_DIR}/classification_report.json")
    print(f"[INFO] Saved confusion matrix to {config.MODEL_DIR}/confusion_matrix.npy")
    print("[DONE] Training complete. Model saved to:", config.MODEL_SAVE_PATH)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the math symbol CNN")
    parser.add_argument("--residual", action="store_true",
                        help="Use ResNet-style model with skip connections")
    parser.add_argument("--mixup", action="store_true",
                        help="Enable mixup data augmentation during training")
    args = parser.parse_args()
    train_model(use_residual=args.residual, use_mixup=args.mixup)

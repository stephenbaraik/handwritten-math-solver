"""
CNN Model Architecture for handwritten math symbol classification.

Three convolutional blocks with increasing depth (32 -> 64 -> 128),
BatchNormalization, MaxPooling, Dropout, and a Dense head with Softmax output.
"""

from tensorflow import keras
from tensorflow.keras import layers

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


def build_model(input_shape=(32, 32, 1), num_classes=config.NUM_CLASSES) -> keras.Model:
    """
    Build and compile the CNN classifier.

    Architecture:
        Block 1: Conv(32) -> BN -> Conv(32) -> BN -> MaxPool -> Dropout(0.25)
        Block 2: Conv(64) -> BN -> Conv(64) -> BN -> MaxPool -> Dropout(0.25)
        Block 3: Conv(128) -> BN -> MaxPool -> Dropout(0.25)
        Head:    Flatten -> Dense(256) -> BN -> Dropout(0.5) -> Softmax(num_classes)
    """
    model = keras.Sequential([
        layers.Input(shape=input_shape),

        # ── Block 1 ────────────────────────────────────────────────────────
        layers.Conv2D(32, (3, 3), padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.Conv2D(32, (3, 3), padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(pool_size=(2, 2)),
        layers.Dropout(config.DROPOUT_RATE),

        # ── Block 2 ────────────────────────────────────────────────────────
        layers.Conv2D(64, (3, 3), padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.Conv2D(64, (3, 3), padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(pool_size=(2, 2)),
        layers.Dropout(config.DROPOUT_RATE),

        # ── Block 3 ────────────────────────────────────────────────────────
        layers.Conv2D(128, (3, 3), padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(pool_size=(2, 2)),
        layers.Dropout(config.DROPOUT_RATE),

        # ── Dense Head ─────────────────────────────────────────────────────
        layers.Flatten(),
        layers.Dense(256, activation="relu"),
        layers.BatchNormalization(),
        layers.Dropout(config.DENSE_DROPOUT_RATE),
        layers.Dense(num_classes, activation="softmax"),
    ])

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=config.LEARNING_RATE),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    return model


if __name__ == "__main__":
    model = build_model()
    model.summary()

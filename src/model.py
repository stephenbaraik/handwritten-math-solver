"""
CNN Model Architecture for handwritten math symbol classification.

Two variants:
  - build_model():          Improved Sequential with He init + label smoothing
  - build_residual_model(): ResNet-style with skip connections for deeper learning
"""

from tensorflow import keras
from tensorflow.keras import layers, regularizers

import sys, os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


# ── Residual Block ─────────────────────────────────────────────────────────────


def _residual_block(x, filters, dropout_rate=0.25):
    """Conv -> BN -> ReLU -> Conv -> BN + skip -> ReLU -> Dropout."""
    shortcut = x

    # If channel count changes, project the shortcut
    if x.shape[-1] != filters:
        shortcut = layers.Conv2D(
            filters, (1, 1), padding="same",
            kernel_initializer="he_normal",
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


# ── Sequential Model (original, upgraded) ──────────────────────────────────────


def build_model(input_shape=(32, 32, 1), num_classes=config.NUM_CLASSES) -> keras.Model:
    """
    Improved Sequential CNN with He initialization and label smoothing.

    Architecture:
        Block 1: Conv(32) -> BN -> Conv(32) -> BN -> MaxPool -> Dropout(0.25)
        Block 2: Conv(64) -> BN -> Conv(64) -> BN -> MaxPool -> Dropout(0.25)
        Block 3: Conv(128) -> BN -> MaxPool -> Dropout(0.25)
        Head:    Flatten -> Dense(256) -> BN -> Dropout(0.5) -> Softmax(num_classes)
    """
    model = keras.Sequential([
        layers.Input(shape=input_shape),

        # ── Block 1 ────────────────────────────────────────────────────────
        layers.Conv2D(32, (3, 3), padding="same",
                      kernel_initializer="he_normal",
                      kernel_regularizer=regularizers.l2(1e-4)),
        layers.BatchNormalization(),
        layers.Activation("relu"),
        layers.Conv2D(32, (3, 3), padding="same",
                      kernel_initializer="he_normal",
                      kernel_regularizer=regularizers.l2(1e-4)),
        layers.BatchNormalization(),
        layers.Activation("relu"),
        layers.MaxPooling2D(pool_size=(2, 2)),
        layers.Dropout(config.DROPOUT_RATE),

        # ── Block 2 ────────────────────────────────────────────────────────
        layers.Conv2D(64, (3, 3), padding="same",
                      kernel_initializer="he_normal",
                      kernel_regularizer=regularizers.l2(1e-4)),
        layers.BatchNormalization(),
        layers.Activation("relu"),
        layers.Conv2D(64, (3, 3), padding="same",
                      kernel_initializer="he_normal",
                      kernel_regularizer=regularizers.l2(1e-4)),
        layers.BatchNormalization(),
        layers.Activation("relu"),
        layers.MaxPooling2D(pool_size=(2, 2)),
        layers.Dropout(config.DROPOUT_RATE),

        # ── Block 3 ────────────────────────────────────────────────────────
        layers.Conv2D(128, (3, 3), padding="same",
                      kernel_initializer="he_normal",
                      kernel_regularizer=regularizers.l2(1e-4)),
        layers.BatchNormalization(),
        layers.Activation("relu"),
        layers.MaxPooling2D(pool_size=(2, 2)),
        layers.Dropout(config.DROPOUT_RATE),

        # ── Dense Head ─────────────────────────────────────────────────────
        layers.Flatten(),
        layers.Dense(256, kernel_initializer="he_normal",
                     kernel_regularizer=regularizers.l2(1e-4)),
        layers.BatchNormalization(),
        layers.Activation("relu"),
        layers.Dropout(config.DENSE_DROPOUT_RATE),
        layers.Dense(num_classes, activation="softmax"),
    ])

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=config.LEARNING_RATE),
        loss=keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
        metrics=["accuracy"],
    )

    return model


# ── Residual Model ─────────────────────────────────────────────────────────────


def build_residual_model(
    input_shape=(32, 32, 1), num_classes=config.NUM_CLASSES
) -> keras.Model:
    """
    ResNet-style CNN with skip connections.

    Architecture:
        Stem:    Conv(32) -> BN -> ReLU
        Block 1: ResBlock(32) -> MaxPool
        Block 2: ResBlock(64) -> MaxPool
        Block 3: ResBlock(128) -> MaxPool
        Block 4: ResBlock(128)
        Head:    GlobalAvgPool -> Dense(256) -> BN -> Dropout -> Softmax

    Skip connections help gradients flow, improving training on small 32x32 images
    and reducing vanishing gradient issues in deeper networks.
    """
    inputs = layers.Input(shape=input_shape)

    # Stem
    x = layers.Conv2D(
        32, (3, 3), padding="same", kernel_initializer="he_normal",
    )(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)

    # Residual blocks with progressive downsampling
    x = _residual_block(x, 32, dropout_rate=config.DROPOUT_RATE)
    x = layers.MaxPooling2D(pool_size=(2, 2))(x)  # 16x16

    x = _residual_block(x, 64, dropout_rate=config.DROPOUT_RATE)
    x = layers.MaxPooling2D(pool_size=(2, 2))(x)  # 8x8

    x = _residual_block(x, 128, dropout_rate=config.DROPOUT_RATE)
    x = layers.MaxPooling2D(pool_size=(2, 2))(x)  # 4x4

    x = _residual_block(x, 128, dropout_rate=config.DROPOUT_RATE)

    # Global Average Pooling eliminates spatial dimensions cleanly
    # Reduces overfitting vs Flatten + Dense by having fewer parameters
    x = layers.GlobalAveragePooling2D()(x)

    x = layers.Dense(256, kernel_initializer="he_normal")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Dropout(config.DENSE_DROPOUT_RATE)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="math_symbol_resnet")

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=config.LEARNING_RATE),
        loss=keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
        metrics=["accuracy"],
    )

    return model


if __name__ == "__main__":
    print("=== Sequential Model ===")
    m1 = build_model()
    m1.summary()
    print(f"\nTotal params: {m1.count_params():,}")

    print("\n=== Residual Model ===")
    m2 = build_residual_model()
    m2.summary()
    print(f"\nTotal params: {m2.count_params():,}")

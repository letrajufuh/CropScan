"""Custom CNN baseline — lightweight 5-block architecture."""

import tensorflow as tf
from tensorflow.keras import layers, models, regularizers
from config import IMAGE_SIZE, NUM_CLASSES, DROPOUT_RATE


def _conv_block(x, filters: int, kernel=3):
    x = layers.Conv2D(filters, kernel, padding="same",
                      kernel_regularizer=regularizers.l2(1e-4))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Conv2D(filters, kernel, padding="same",
                      kernel_regularizer=regularizers.l2(1e-4))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D(2)(x)
    return x


def build_custom_cnn(num_classes: int = NUM_CLASSES) -> tf.keras.Model:
    inputs = layers.Input(shape=(*IMAGE_SIZE, 3))

    x = _conv_block(inputs, 32)
    x = _conv_block(x, 64)
    x = _conv_block(x, 128)
    x = _conv_block(x, 256)
    x = _conv_block(x, 512)

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(512, activation="relu",
                     kernel_regularizer=regularizers.l2(1e-4))(x)
    x = layers.Dropout(DROPOUT_RATE)(x)
    x = layers.Dense(256, activation="relu",
                     kernel_regularizer=regularizers.l2(1e-4))(x)
    x = layers.Dropout(DROPOUT_RATE / 2)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = models.Model(inputs, outputs, name="custom_cnn")
    return model

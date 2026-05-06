"""
Transfer-learning models: EfficientNetV2S (primary), MobileNetV2, ResNet50.

Input contract: the data loader feeds float32 images normalised to [0, 1].
Inside each model a Rescaling layer maps [0,1] → [-1, 1], which is exactly
what all three backbones' ImageNet pre-trained weights expect.

WHY Rescaling instead of preprocess_input:
  preprocess_input expects raw [0, 255] pixel values.
  Our data pipeline already divides by 255 for augmentation compatibility.
  Calling preprocess_input on [0,1] input compresses everything to ~[-1, -0.99]
  — virtually no variance — which is why earlier runs got only 57–81% accuracy.
  Rescaling(scale=2, offset=-1) correctly converts [0,1] → [-1, 1].
"""

import tensorflow as tf
from tensorflow.keras import layers, models, regularizers
from config import IMAGE_SIZE, NUM_CLASSES, DROPOUT_RATE, FINE_TUNE_AT


def _rescale(inputs):
    """[0, 1] → [-1, 1] to match ImageNet pre-training normalisation."""
    return layers.Rescaling(scale=2.0, offset=-1.0)(inputs)


def _classification_head(x, num_classes: int, dropout: float):
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dense(512, activation="relu",
                     kernel_regularizer=regularizers.l2(1e-4))(x)
    x = layers.Dropout(dropout)(x)
    x = layers.Dense(256, activation="relu",
                     kernel_regularizer=regularizers.l2(1e-4))(x)
    x = layers.Dropout(dropout / 2)(x)
    return layers.Dense(num_classes, activation="softmax")(x)


# ── MobileNetV2 ───────────────────────────────────────────────────────────────

def build_mobilenetv2(num_classes: int = NUM_CLASSES, trainable_base: bool = False):
    base = tf.keras.applications.MobileNetV2(
        input_shape=(*IMAGE_SIZE, 3),
        include_top=False,
        weights="imagenet",
    )
    base.trainable = trainable_base

    inputs  = layers.Input(shape=(*IMAGE_SIZE, 3))
    x       = base(_rescale(inputs), training=False)
    outputs = _classification_head(x, num_classes, DROPOUT_RATE)

    model = models.Model(inputs, outputs, name="mobilenetv2_head")
    return model, base


def unfreeze_mobilenetv2(model: tf.keras.Model, fine_tune_at: int = FINE_TUNE_AT):
    base = next(l for l in model.layers if isinstance(l, tf.keras.Model))
    base.trainable = True
    for layer in base.layers[:fine_tune_at]:
        layer.trainable = False
    unfrozen = sum(1 for l in base.layers if l.trainable)
    print(f"Fine-tuning MobileNetV2: {unfrozen} / {len(base.layers)} layers unfrozen.")
    return model


# ── EfficientNetV2S ───────────────────────────────────────────────────────────

def build_efficientnetv2s(num_classes: int = NUM_CLASSES, trainable_base: bool = False):
    base = tf.keras.applications.EfficientNetV2S(
        input_shape=(*IMAGE_SIZE, 3),
        include_top=False,
        weights="imagenet",
    )
    base.trainable = trainable_base

    inputs  = layers.Input(shape=(*IMAGE_SIZE, 3))
    x       = base(_rescale(inputs), training=False)
    outputs = _classification_head(x, num_classes, DROPOUT_RATE)

    model = models.Model(inputs, outputs, name="efficientnetv2s_head")
    return model, base


def unfreeze_efficientnetv2s(model: tf.keras.Model, fine_tune_at: int = FINE_TUNE_AT):
    base = next(l for l in model.layers if isinstance(l, tf.keras.Model))
    base.trainable = True
    for layer in base.layers[:fine_tune_at]:
        layer.trainable = False
    # Keep BatchNorm frozen during fine-tuning to prevent distribution shift
    for layer in base.layers:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False
    unfrozen = sum(1 for l in base.layers if l.trainable)
    print(f"Fine-tuning EfficientNetV2S: {unfrozen} / {len(base.layers)} layers unfrozen.")
    return model


# ── ResNet50 ──────────────────────────────────────────────────────────────────

def build_resnet50(num_classes: int = NUM_CLASSES, trainable_base: bool = False):
    base = tf.keras.applications.ResNet50(
        input_shape=(*IMAGE_SIZE, 3),
        include_top=False,
        weights="imagenet",
    )
    base.trainable = trainable_base

    inputs  = layers.Input(shape=(*IMAGE_SIZE, 3))
    x       = base(_rescale(inputs), training=False)
    outputs = _classification_head(x, num_classes, DROPOUT_RATE)

    model = models.Model(inputs, outputs, name="resnet50_head")
    return model, base

"""Dataset loading using tf.data for efficient pipeline construction."""

import os
import math
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from config import (
    DATA_DIR, IMAGE_SIZE, BATCH_SIZE, VAL_SPLIT, TEST_SPLIT,
    RANDOM_SEED, NUM_CLASSES, USE_MIXUP, MIXUP_ALPHA,
)

_SENTINEL = object()  # distinguish "not passed" from False
from utils.augmentation import mixup_batch


def _get_image_paths_and_labels(root: str):
    paths, labels = [], []
    class_dirs = sorted(
        d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))
    )
    label_map = {name: idx for idx, name in enumerate(class_dirs)}
    for class_name in class_dirs:
        class_dir = os.path.join(root, class_name)
        for fname in os.listdir(class_dir):
            if fname.lower().endswith((".jpg", ".jpeg", ".png")):
                paths.append(os.path.join(class_dir, fname))
                labels.append(label_map[class_name])
    return np.array(paths), np.array(labels), class_dirs


def _parse_image(path, label, num_classes: int, augment: bool = False):
    img = tf.io.read_file(path)
    img = tf.image.decode_jpeg(img, channels=3)
    img = tf.image.resize(img, IMAGE_SIZE)
    img = tf.cast(img, tf.float32) / 255.0

    if augment:
        img = tf.image.random_flip_left_right(img)
        img = tf.image.random_flip_up_down(img)
        img = tf.image.random_brightness(img, 0.2)
        img = tf.image.random_contrast(img, 0.8, 1.2)
        img = tf.image.random_saturation(img, 0.8, 1.2)
        img = tf.image.random_hue(img, 0.05)
        img = tf.clip_by_value(img, 0.0, 1.0)

    # One-hot encode so MixUp / CutMix can blend labels as floats
    one_hot = tf.one_hot(label, num_classes)
    return img, one_hot


def build_datasets(data_dir: str = DATA_DIR, num_classes: int = NUM_CLASSES, use_mixup=_SENTINEL):
    """
    Returns (train_ds, val_ds, test_ds, class_names, num_classes).
    Labels are one-hot float32 tensors — use CategoricalCrossentropy.
    Splits: 70 / 15 / 15  stratified.
    use_mixup overrides the USE_MIXUP config value when passed explicitly.
    """
    apply_mixup = USE_MIXUP if use_mixup is _SENTINEL else bool(use_mixup)
    paths, labels, class_names = _get_image_paths_and_labels(data_dir)
    num_classes = len(class_names)
    print(f"Found {len(paths)} images across {num_classes} classes.")

    X_train, X_test, y_train, y_test = train_test_split(
        paths, labels, test_size=TEST_SPLIT, stratify=labels, random_state=RANDOM_SEED
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train,
        test_size=VAL_SPLIT / (1 - TEST_SPLIT),
        stratify=y_train,
        random_state=RANDOM_SEED,
    )

    AUTOTUNE = tf.data.AUTOTUNE

    # tf.data performance options for Apple Silicon
    options = tf.data.Options()
    options.threading.max_intra_op_parallelism = 1
    options.threading.private_threadpool_size  = 8

    def make_ds(x_paths, y_labels, augment: bool, shuffle: bool, use_mixup: bool):
        ds = tf.data.Dataset.from_tensor_slices((x_paths, y_labels))
        if shuffle:
            ds = ds.shuffle(min(len(x_paths), 10_000), seed=RANDOM_SEED, reshuffle_each_iteration=True)
        ds = ds.map(
            lambda p, l: _parse_image(p, l, num_classes, augment),
            num_parallel_calls=AUTOTUNE,
        )
        ds = ds.batch(BATCH_SIZE, drop_remainder=augment)  # drop remainder only for training
        if use_mixup:
            ds = ds.map(
                lambda imgs, lbls: mixup_batch(imgs, lbls, MIXUP_ALPHA),
                num_parallel_calls=AUTOTUNE,
            )
        ds = ds.prefetch(AUTOTUNE).with_options(options)
        return ds

    train_ds = make_ds(X_train, y_train, augment=True,  shuffle=True,  use_mixup=apply_mixup)
    val_ds   = make_ds(X_val,   y_val,   augment=False, shuffle=False, use_mixup=False)
    test_ds  = make_ds(X_test,  y_test,  augment=False, shuffle=False, use_mixup=False)

    print(f"Split → train: {len(X_train)}  val: {len(X_val)}  test: {len(X_test)}")
    print(f"MixUp: {'ON' if USE_MIXUP else 'OFF'}  |  Batch size: {BATCH_SIZE}")
    return train_ds, val_ds, test_ds, class_names, num_classes


def steps_per_epoch(data_dir: str = DATA_DIR):
    total = sum(
        1 for _, _, files in os.walk(data_dir)
        for f in files if f.lower().endswith((".jpg", ".jpeg", ".png"))
    )
    return math.ceil(total * (1 - VAL_SPLIT - TEST_SPLIT) / BATCH_SIZE)

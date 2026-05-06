"""
Advanced augmentation: MixUp and CutMix.

Both operate on already-batched (image, one_hot_label) tensors so they
can be applied as a single .map() step after .batch() in the tf.data pipeline.
"""

import numpy as np
import tensorflow as tf


def _sample_beta(alpha: float) -> float:
    """Sample lambda from Beta(alpha, alpha). Runs in Python, called via tf.py_function."""
    return np.float32(np.random.beta(alpha, alpha))


def mixup_batch(images, labels, alpha: float = 0.2):
    """
    MixUp: linearly interpolate pairs of images and their labels.
    labels must already be one-hot float tensors.
    """
    batch_size = tf.shape(images)[0]
    lam = tf.py_function(lambda: _sample_beta(alpha), [], tf.float32)
    lam.set_shape([])
    # Ensure lambda >= 0.5 so the primary image always dominates
    lam = tf.maximum(lam, 1.0 - lam)

    indices = tf.random.shuffle(tf.range(batch_size))
    images2 = tf.gather(images, indices)
    labels2 = tf.gather(labels, indices)

    mixed_images = lam * images + (1.0 - lam) * images2
    mixed_labels = lam * labels + (1.0 - lam) * labels2
    return mixed_images, mixed_labels


def cutmix_batch(images, labels, alpha: float = 1.0):
    """
    CutMix: replace a random rectangular patch from one image with a patch
    from another, scaling labels proportionally to the patch area.
    labels must already be one-hot float tensors.
    """
    batch_size = tf.shape(images)[0]
    h = tf.shape(images)[1]
    w = tf.shape(images)[2]

    lam = tf.py_function(lambda: _sample_beta(alpha), [], tf.float32)
    lam.set_shape([])

    # Random box: sample cut ratio then a centre point
    cut_ratio = tf.sqrt(1.0 - lam)
    cut_h = tf.cast(tf.cast(h, tf.float32) * cut_ratio, tf.int32)
    cut_w = tf.cast(tf.cast(w, tf.float32) * cut_ratio, tf.int32)

    cx = tf.random.uniform([], 0, w, dtype=tf.int32)
    cy = tf.random.uniform([], 0, h, dtype=tf.int32)

    x1 = tf.clip_by_value(cx - cut_w // 2, 0, w)
    y1 = tf.clip_by_value(cy - cut_h // 2, 0, h)
    x2 = tf.clip_by_value(cx + cut_w // 2, 0, w)
    y2 = tf.clip_by_value(cy + cut_h // 2, 0, h)

    # Build a mask of shape (h, w, 1) — 0 inside the box, 1 outside
    rows = tf.range(h)[:, None]
    cols = tf.range(w)[None, :]
    mask = tf.cast(
        ~((rows >= y1) & (rows < y2) & (cols >= x1) & (cols < x2)),
        tf.float32,
    )[:, :, None]  # (H, W, 1)

    # Recompute actual lam from box area
    actual_lam = 1.0 - tf.cast((x2 - x1) * (y2 - y1), tf.float32) / tf.cast(h * w, tf.float32)

    indices = tf.random.shuffle(tf.range(batch_size))
    images2 = tf.gather(images, indices)
    labels2 = tf.gather(labels, indices)

    mixed_images = images * mask + images2 * (1.0 - mask)
    mixed_labels = actual_lam * labels + (1.0 - actual_lam) * labels2
    return mixed_images, mixed_labels

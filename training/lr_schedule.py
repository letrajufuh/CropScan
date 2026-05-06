"""
Cosine decay with linear warmup — version-safe TF implementation.

Why cosine + warmup beats ReduceLROnPlateau:
  • Warmup: prevents early instability when the randomly-initialised head
    pulls large gradients through the pre-trained backbone.
  • Cosine decay: smooth monotonic reduction avoids the abrupt LR drops
    of step/plateau schedules which can lock the model into a suboptimal basin.
"""

import math
import numpy as np
import tensorflow as tf


_register = getattr(tf.keras, "saving", tf.keras.utils).register_keras_serializable

@_register(package="training")
class WarmupCosineDecay(tf.keras.optimizers.schedules.LearningRateSchedule):
    def __init__(self, peak_lr: float, total_steps: int, warmup_steps: int,
                 min_lr: float = 1e-7):
        super().__init__()
        self.peak_lr     = float(peak_lr)
        self.total_steps = float(total_steps)
        self.warmup_steps = float(warmup_steps)
        self.min_lr      = float(min_lr)

    def __call__(self, step):
        step   = tf.cast(step, tf.float32)
        warmup = self.peak_lr * (step / tf.maximum(self.warmup_steps, 1.0))
        progress = (step - self.warmup_steps) / tf.maximum(
            self.total_steps - self.warmup_steps, 1.0
        )
        cosine = self.min_lr + 0.5 * (self.peak_lr - self.min_lr) * (
            1.0 + tf.cos(math.pi * tf.minimum(progress, 1.0))
        )
        return tf.where(step < self.warmup_steps, warmup, cosine)

    def get_config(self):
        return {
            "peak_lr":     self.peak_lr,
            "total_steps": self.total_steps,
            "warmup_steps": self.warmup_steps,
            "min_lr":      self.min_lr,
        }


def make_schedule(peak_lr: float, epochs: int, warmup_epochs: int,
                  steps_per_epoch: int, fine_tune: bool = False) -> WarmupCosineDecay:
    total_steps  = epochs * steps_per_epoch
    warmup_steps = warmup_epochs * steps_per_epoch if not fine_tune else 0
    return WarmupCosineDecay(peak_lr, total_steps, warmup_steps)

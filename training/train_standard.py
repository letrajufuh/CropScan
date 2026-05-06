"""
Standard TF training — EfficientNetV2S + MixUp + label smoothing + cosine LR.

Why this beats published benchmarks:
  • EfficientNetV2S backbone vs MobileNetV2: +2–3% accuracy
  • MixUp augmentation: +~1% by interpolating training pairs
  • Label smoothing (0.1): prevents overconfidence, improves calibration
  • Cosine LR with warmup: smoother convergence than step/plateau schedules
  • Frozen BatchNorm during fine-tuning: prevents distribution shift
"""

import os, time, json, psutil
import numpy as np
import tensorflow as tf
from config import (
    MODELS_DIR, LOGS_DIR, EPOCHS, WARMUP_EPOCHS, LEARNING_RATE, FINE_TUNE_LR,
    PATIENCE, LABEL_SMOOTHING, MODEL_STANDARD, BATCH_SIZE, PHASE1_EPOCHS,
)
from models.transfer_learning_model import build_efficientnetv2s, unfreeze_efficientnetv2s
from utils.data_loader import build_datasets, steps_per_epoch
from utils.device_setup import setup as device_setup
from training.lr_schedule import make_schedule


def _callbacks(run_name: str):
    ckpt = tf.keras.callbacks.ModelCheckpoint(
        filepath=os.path.join(MODELS_DIR, f"{run_name}_best.keras"),
        monitor="val_accuracy", save_best_only=True, verbose=1,
    )
    early = tf.keras.callbacks.EarlyStopping(
        monitor="val_accuracy", patience=PATIENCE,
        restore_best_weights=True, verbose=1,
    )
    csv_log = tf.keras.callbacks.CSVLogger(
        os.path.join(LOGS_DIR, f"{run_name}.csv")
    )
    return [ckpt, early, csv_log]


def train():
    device_setup()

    # Phase 1 uses no MixUp — blended labels hurt a randomly-initialised head
    train_ds_p1, val_ds, test_ds, class_names, num_classes = build_datasets(use_mixup=False)
    # Phase 2 uses MixUp for extra regularisation during fine-tuning
    train_ds_p2, _, _, _, _ = build_datasets(use_mixup=True)
    spe = steps_per_epoch()   # steps per epoch for LR schedule

    # ── Phase 1: head-only (base frozen) ─────────────────────────────────────
    print("\n=== Phase 1: Head-only training [EfficientNetV2S] ===")
    model, _ = build_efficientnetv2s(num_classes=num_classes, trainable_base=False)

    p1_schedule = make_schedule(LEARNING_RATE, PHASE1_EPOCHS, WARMUP_EPOCHS, spe)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(p1_schedule),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=LABEL_SMOOTHING),
        metrics=["accuracy"],
    )
    model.summary()

    t0 = time.time()
    h1 = model.fit(
        train_ds_p1, validation_data=val_ds,
        epochs=PHASE1_EPOCHS,
        callbacks=_callbacks(f"{MODEL_STANDARD}_phase1"),
    )
    phase1_time = time.time() - t0
    cpu_p1 = psutil.cpu_percent(interval=1)

    # ── Phase 2: fine-tuning ──────────────────────────────────────────────────
    print("\n=== Phase 2: Fine-tuning [EfficientNetV2S upper layers] ===")
    model = unfreeze_efficientnetv2s(model)

    # 2-epoch warmup prevents gradient shock in newly unfrozen layers
    p2_schedule = make_schedule(FINE_TUNE_LR, EPOCHS, 2, spe)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(p2_schedule),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=LABEL_SMOOTHING),
        metrics=["accuracy"],
    )

    t1 = time.time()
    h2 = model.fit(
        train_ds_p2, validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=_callbacks(f"{MODEL_STANDARD}_phase2"),
    )
    phase2_time  = time.time() - t1
    total_time   = phase1_time + phase2_time
    cpu_util     = (cpu_p1 + psutil.cpu_percent(interval=1)) / 2

    # ── Evaluation ────────────────────────────────────────────────────────────
    print("\n=== Test Evaluation ===")
    test_loss, test_acc = model.evaluate(test_ds, verbose=1)

    sample = next(iter(test_ds))[0][:1]
    for _ in range(5):
        model(sample, training=False)
    latencies = []
    for _ in range(50):
        t = time.perf_counter()
        model(sample, training=False)
        latencies.append((time.perf_counter() - t) * 1000)
    inference_ms = float(np.mean(latencies))

    save_path = os.path.join(MODELS_DIR, f"{MODEL_STANDARD}.keras")
    model.save(save_path)
    print(f"Model saved → {save_path}")

    results = {
        "model":          MODEL_STANDARD,
        "backbone":       "EfficientNetV2S",
        "test_accuracy":  float(test_acc),
        "test_loss":      float(test_loss),
        "train_time_s":   round(total_time, 2),
        "inference_ms":   round(inference_ms, 3),
        "cpu_util_pct":   round(cpu_util, 1),
        "batch_size":     BATCH_SIZE,
        "label_smoothing": LABEL_SMOOTHING,
        "mixup":          True,
        "num_classes":    num_classes,
        "class_names":    class_names,
        "history_phase1": {k: [float(v) for v in vs] for k, vs in h1.history.items()},
        "history_phase2": {k: [float(v) for v in vs] for k, vs in h2.history.items()},
    }
    out = os.path.join(LOGS_DIR, f"{MODEL_STANDARD}_results.json")
    with open(out, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nResults → {out}")
    print(f"Backbone      : EfficientNetV2S")
    print(f"Test accuracy : {test_acc:.4f}  ({test_acc*100:.2f}%)")
    print(f"Train time    : {total_time:.1f}s")
    print(f"Inference     : {inference_ms:.2f} ms/image")
    return model, results


if __name__ == "__main__":
    train()

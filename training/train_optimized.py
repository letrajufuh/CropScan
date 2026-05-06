"""
Optimized TF training — EfficientNetV2S + mixed precision + Metal GPU.

Optimizations layered on top of train_standard.py:
  • Mixed precision (float16 compute / float32 weights) via tensorflow-metal
  • XLA JIT disabled on Metal GPU (not supported; Metal does its own fusion)
  • TFLite INT8 post-training quantization for edge/mobile deployment
"""

import os, time, json, psutil
import numpy as np
import tensorflow as tf
from config import (
    MODELS_DIR, LOGS_DIR, EPOCHS, WARMUP_EPOCHS, LEARNING_RATE, FINE_TUNE_LR,
    PATIENCE, LABEL_SMOOTHING, MODEL_OPTIMIZED, BATCH_SIZE, PHASE1_EPOCHS,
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


def _make_predict_fn(model, use_xla: bool):
    @tf.function(jit_compile=use_xla)
    def predict_fn(x):
        return model(x, training=False)
    return predict_fn


def train():
    dev      = device_setup()
    use_xla  = dev["xla_available"]
    has_metal = dev["has_metal_gpu"]

    # Mixed precision: works on Metal GPU and CPU
    tf.keras.mixed_precision.set_global_policy("mixed_float16")

    # Phase 1 uses no MixUp — blended labels hurt a randomly-initialised head
    train_ds_p1, val_ds, test_ds, class_names, num_classes = build_datasets(use_mixup=False)
    # Phase 2 uses MixUp for extra regularisation during fine-tuning
    train_ds_p2, _, _, _, _ = build_datasets(use_mixup=True)
    spe = steps_per_epoch()

    # ── Phase 1 ───────────────────────────────────────────────────────────────
    label = "mixed precision + Metal GPU" if has_metal else "mixed precision"
    print(f"\n=== Phase 1: Head-only [{label}] ===")
    model, _ = build_efficientnetv2s(num_classes=num_classes, trainable_base=False)

    p1_schedule = make_schedule(LEARNING_RATE, PHASE1_EPOCHS, WARMUP_EPOCHS, spe)
    opt1 = tf.keras.mixed_precision.LossScaleOptimizer(
        tf.keras.optimizers.Adam(p1_schedule)
    )
    model.compile(
        optimizer=opt1,
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=LABEL_SMOOTHING),
        metrics=["accuracy"],
    )
    model.summary()

    t0 = time.time()
    h1 = model.fit(
        train_ds_p1, validation_data=val_ds,
        epochs=PHASE1_EPOCHS,
        callbacks=_callbacks(f"{MODEL_OPTIMIZED}_phase1"),
    )
    phase1_time = time.time() - t0
    cpu_p1 = psutil.cpu_percent(interval=1)

    # ── Phase 2 ───────────────────────────────────────────────────────────────
    xla_label = "" if has_metal else " + XLA"
    print(f"\n=== Phase 2: Fine-tuning [mixed precision{xla_label}] ===")
    model = unfreeze_efficientnetv2s(model)

    # 2-epoch warmup prevents gradient shock in newly unfrozen layers
    p2_schedule = make_schedule(FINE_TUNE_LR, EPOCHS, 2, spe)
    opt2 = tf.keras.mixed_precision.LossScaleOptimizer(
        tf.keras.optimizers.Adam(p2_schedule)
    )
    model.compile(
        optimizer=opt2,
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=LABEL_SMOOTHING),
        metrics=["accuracy"],
        jit_compile=use_xla,
    )

    t1 = time.time()
    h2 = model.fit(
        train_ds_p2, validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=_callbacks(f"{MODEL_OPTIMIZED}_phase2"),
    )
    phase2_time = time.time() - t1
    total_time  = phase1_time + phase2_time
    cpu_util    = (cpu_p1 + psutil.cpu_percent(interval=1)) / 2

    # ── Evaluation ────────────────────────────────────────────────────────────
    print("\n=== Test Evaluation ===")
    test_loss, test_acc = model.evaluate(test_ds, verbose=1)

    predict_fn  = _make_predict_fn(model, use_xla=use_xla)
    sample      = next(iter(test_ds))[0][:1]
    for _ in range(5):
        predict_fn(sample)
    latencies = []
    for _ in range(50):
        t = time.perf_counter()
        predict_fn(sample)
        latencies.append((time.perf_counter() - t) * 1000)
    inference_ms = float(np.mean(latencies))

    save_path = os.path.join(MODELS_DIR, f"{MODEL_OPTIMIZED}.keras")
    model.save(save_path)
    print(f"Model saved → {save_path}")

    # ── TFLite INT8 (reload as float32 first) ────────────────────────────────
    print("\nConverting to TFLite INT8 ...")
    tf.keras.mixed_precision.set_global_policy("float32")
    float32_model = tf.keras.models.load_model(save_path)

    def representative_data_gen():
        for images, _ in test_ds.take(50):
            for img in images:
                yield [tf.expand_dims(tf.cast(img, tf.float32), 0)]

    converter = tf.lite.TFLiteConverter.from_keras_model(float32_model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = representative_data_gen
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type  = tf.uint8
    converter.inference_output_type = tf.uint8
    tflite_model = converter.convert()

    tflite_path = os.path.join(MODELS_DIR, f"{MODEL_OPTIMIZED}_int8.tflite")
    with open(tflite_path, "wb") as f:
        f.write(tflite_model)
    print(f"TFLite INT8 model → {tflite_path}")

    interp = tf.lite.Interpreter(model_path=tflite_path)
    interp.allocate_tensors()
    in_det  = interp.get_input_details()[0]
    out_det = interp.get_output_details()[0]
    sample_uint8 = (next(iter(test_ds))[0][:1].numpy() * 255).astype(np.uint8)

    tflite_lat = []
    for _ in range(50):
        interp.set_tensor(in_det["index"], sample_uint8)
        t = time.perf_counter()
        interp.invoke()
        tflite_lat.append((time.perf_counter() - t) * 1000)
    tflite_ms = float(np.mean(tflite_lat))
    print(f"TFLite INT8 inference: {tflite_ms:.2f} ms/image")

    results = {
        "model":           MODEL_OPTIMIZED,
        "backbone":        "EfficientNetV2S",
        "test_accuracy":   float(test_acc),
        "test_loss":       float(test_loss),
        "train_time_s":    round(total_time, 2),
        "inference_ms":    round(inference_ms, 3),
        "tflite_inference_ms": round(tflite_ms, 3),
        "cpu_util_pct":    round(cpu_util, 1),
        "batch_size":      BATCH_SIZE,
        "label_smoothing": LABEL_SMOOTHING,
        "mixup":           True,
        "metal_gpu":       has_metal,
        "num_classes":     num_classes,
        "class_names":     class_names,
        "history_phase1":  {k: [float(v) for v in vs] for k, vs in h1.history.items()},
        "history_phase2":  {k: [float(v) for v in vs] for k, vs in h2.history.items()},
    }
    out = os.path.join(LOGS_DIR, f"{MODEL_OPTIMIZED}_results.json")
    with open(out, "w") as f:
        json.dump(results, f, indent=2)

    infer_label = "Metal GPU" if has_metal else "XLA"
    print(f"\nResults → {out}")
    print(f"Backbone           : EfficientNetV2S")
    print(f"Test accuracy      : {test_acc:.4f}  ({test_acc*100:.2f}%)")
    print(f"Train time         : {total_time:.1f}s")
    print(f"Inference ({infer_label}): {inference_ms:.2f} ms/image")
    print(f"Inference (INT8)   : {tflite_ms:.2f} ms/image")
    return model, results


if __name__ == "__main__":
    train()

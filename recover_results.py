"""
Evaluates already-trained EfficientNetV2S models and regenerates results JSON files.
Loads models directly — no preprocessing wrapper needed since Rescaling(2,-1) is
baked into each model's graph.
"""

import os, json, time, csv
import numpy as np
import tensorflow as tf

from config import MODELS_DIR, LOGS_DIR, MODEL_OPTIMIZED, MODEL_STANDARD


def fix_and_evaluate(model_name: str):
    from utils.data_loader import build_datasets

    model_path = os.path.join(MODELS_DIR, f"{model_name}.keras")
    if not os.path.exists(model_path):
        print(f"Skipping {model_name} — model file not found.")
        return

    print(f"\n{'='*55}")
    print(f"Processing: {model_name}")
    print(f"{'='*55}")

    # Reset to float32 before loading — handles models saved under mixed_float16
    tf.keras.mixed_precision.set_global_policy("float32")

    model = tf.keras.models.load_model(model_path, compile=False)
    model.compile(
        optimizer="adam",
        loss=tf.keras.losses.CategoricalCrossentropy(),
        metrics=["accuracy"],
    )

    _, _, test_ds, class_names, num_classes = build_datasets()

    print("Evaluating ...")
    test_loss, test_acc = model.evaluate(test_ds, verbose=1)

    # Inference latency
    sample = next(iter(test_ds))[0][:1]
    for _ in range(5):
        model(sample, training=False)
    latencies = []
    for _ in range(50):
        t = time.perf_counter()
        model(sample, training=False)
        latencies.append((time.perf_counter() - t) * 1000)
    inference_ms = float(np.mean(latencies))

    # Read training history from CSV logs
    def read_csv(path):
        if not os.path.exists(path):
            return {}
        with open(path) as f:
            rows = list(csv.DictReader(f))
        if not rows:
            return {}
        return {k: [float(r[k]) for r in rows] for k in rows[0] if k != "epoch"}

    h1 = read_csv(os.path.join(LOGS_DIR, f"{model_name}_phase1.csv"))
    h2 = read_csv(os.path.join(LOGS_DIR, f"{model_name}_phase2.csv"))

    results = {
        "model":               model_name,
        "backbone":            "EfficientNetV2S",
        "test_accuracy":       float(test_acc),
        "test_loss":           float(test_loss),
        "train_time_s":        0.0,
        "inference_ms":        round(inference_ms, 3),
        "tflite_inference_ms": 0.0,
        "cpu_util_pct":        0.0,
        "batch_size":          64,
        "label_smoothing":     0.1,
        "mixup":               True,
        "num_classes":         num_classes,
        "class_names":         class_names,
        "history_phase1":      h1,
        "history_phase2":      h2,
    }
    out = os.path.join(LOGS_DIR, f"{model_name}_results.json")
    with open(out, "w") as f:
        json.dump(results, f, indent=2)

    print(f"Results saved  → {out}")
    print(f"Test accuracy  : {test_acc:.4f}  ({test_acc*100:.2f}%)")
    print(f"Inference      : {inference_ms:.2f} ms/image")
    return test_acc


if __name__ == "__main__":
    acc_std = fix_and_evaluate(MODEL_STANDARD)
    acc_opt = fix_and_evaluate(MODEL_OPTIMIZED)

    print("\n" + "="*55)
    print("SUMMARY")
    print("="*55)
    if acc_std: print(f"Standard  : {acc_std*100:.2f}%")
    if acc_opt: print(f"Optimized : {acc_opt*100:.2f}%")
    print("\nNow run:  python3 main.py benchmark")

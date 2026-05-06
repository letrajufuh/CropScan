"""
Benchmark runner — loads saved results from both runs and produces
a side-by-side comparison table + plots.
"""

import os, json
import numpy as np
from config import LOGS_DIR, MODEL_STANDARD, MODEL_OPTIMIZED
from utils.visualization import plot_performance_comparison, plot_training_history


def load_results(model_name: str) -> dict:
    path = os.path.join(LOGS_DIR, f"{model_name}_results.json")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Results not found: {path}\nRun training first.")
    with open(path) as f:
        return json.load(f)


def compare():
    std  = load_results(MODEL_STANDARD)
    opt  = load_results(MODEL_OPTIMIZED)

    # Combine phase1 + phase2 histories for plotting
    def merge_history(r):
        h = {}
        for phase in ("history_phase1", "history_phase2"):
            if phase in r:
                for k, v in r[phase].items():
                    h.setdefault(k, []).extend(v)
        return h

    plot_training_history(merge_history(std),  "Standard TF Training",  f"{MODEL_STANDARD}_history")
    plot_training_history(merge_history(opt),  "Optimized TF Training", f"{MODEL_OPTIMIZED}_history")

    comparison = {
        "Standard TF": {
            "accuracy":      std["test_accuracy"],
            "train_time_s":  std["train_time_s"],
            "inference_ms":  std["inference_ms"],
            "cpu_%":         std["cpu_util_pct"],
        },
        "Optimized TF\n(MP+XLA)": {
            "accuracy":      opt["test_accuracy"],
            "train_time_s":  opt["train_time_s"],
            "inference_ms":  opt["inference_ms"],
            "cpu_%":         opt["cpu_util_pct"],
        },
    }
    plot_performance_comparison(comparison)

    # Print table
    header = f"{'Metric':<28} {'Standard TF':>14} {'Optimized TF':>14} {'Δ (%)':>10}"
    sep    = "-" * len(header)
    print(f"\n{sep}\n{header}\n{sep}")

    metrics = [
        ("Test Accuracy",       "test_accuracy",  False),
        ("Train Time (s)",      "train_time_s",   True),
        ("Inference (ms/img)",  "inference_ms",   True),
        ("CPU Util (%)",        "cpu_util_pct",   False),
    ]

    for label, key, lower_is_better in metrics:
        sv, ov = std[key], opt[key]
        if sv != 0:
            delta = ((ov - sv) / sv) * 100
            sign  = "↓" if (delta < 0 and lower_is_better) else ("↑" if delta > 0 else "–")
            delta_str = f"{sign} {abs(delta):.1f}%"
        else:
            delta_str = "N/A"
        print(f"{label:<28} {sv:>14.3f} {ov:>14.3f} {delta_str:>10}")

    print(sep)

    tflite_ms = opt.get("tflite_inference_ms")
    if tflite_ms:
        print(f"\nTFLite INT8 inference: {tflite_ms:.2f} ms/image")
        if std["inference_ms"]:
            reduction = (1 - tflite_ms / std["inference_ms"]) * 100
            print(f"Inference reduction vs standard: {reduction:.1f}%")


if __name__ == "__main__":
    compare()

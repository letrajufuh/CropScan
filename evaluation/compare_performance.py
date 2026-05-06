"""
Full performance comparison report — calls evaluate_model on both checkpoints
then delegates to training/benchmark.py for the training-time comparison.
"""

import json, os
from config import LOGS_DIR, MODEL_STANDARD, MODEL_OPTIMIZED
from evaluation.metrics import evaluate_model
from training.benchmark import compare as training_compare


def full_report():
    print("\n" + "=" * 60)
    print("FULL PERFORMANCE COMPARISON REPORT")
    print("=" * 60)

    results = {}
    for name in [MODEL_STANDARD, MODEL_OPTIMIZED]:
        try:
            results[name] = evaluate_model(name)
        except FileNotFoundError as e:
            print(f"WARNING: {e}")

    # Accuracy / F1 table
    if len(results) == 2:
        std = results[MODEL_STANDARD]
        opt = results[MODEL_OPTIMIZED]
        header = f"\n{'Metric':<22} {'Standard':>12} {'Optimized':>12} {'Δ':>10}"
        sep    = "-" * len(header)
        print(header)
        print(sep)
        for key, label in [("accuracy", "Accuracy"), ("f1_weighted", "F1 (weighted)"),
                            ("precision", "Precision"), ("recall", "Recall")]:
            sv, ov = std[key], opt[key]
            delta  = ov - sv
            print(f"{label:<22} {sv:>12.4f} {ov:>12.4f} {delta:>+10.4f}")

    # Training-time comparison
    print("\n")
    try:
        training_compare()
    except FileNotFoundError as e:
        print(f"WARNING: {e}")

    print("\nComparison complete. See results/plots/ for visualizations.")


if __name__ == "__main__":
    full_report()

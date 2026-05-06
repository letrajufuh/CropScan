"""
Generates all training and evaluation plots from existing CSV logs and results JSONs.

Usage:
    python3 generate_plots.py

Outputs (saved to results/plots/):
  training_history_<model>.png  — Phase1 + Phase2 accuracy/loss curves
  model_comparison.png          — accuracy / inference / train-time bar chart
  phase_comparison_<model>.png  — per-phase accuracy breakdown
"""

import os, json, csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

from config import LOGS_DIR, PLOTS_DIR, MODEL_STANDARD, MODEL_OPTIMIZED

# ── colour palette ─────────────────────────────────────────────────────────────
BLUE   = "#4C72B0"
GREEN  = "#55A868"
ORANGE = "#DD8452"
PURPLE = "#8172B3"
GRAY   = "#8c8c8c"

sns.set_theme(style="whitegrid", palette="muted")


# ── helpers ────────────────────────────────────────────────────────────────────

def read_csv(path: str) -> dict:
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return {}
    return {k: [float(r[k]) for r in rows] for k in rows[0] if k != "epoch"}


def load_results(model_name: str) -> dict:
    path = os.path.join(LOGS_DIR, f"{model_name}_results.json")
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return json.load(f)


def stitch_history(h1: dict, h2: dict) -> dict:
    """Concatenate Phase 1 and Phase 2 history into one timeline."""
    if not h1 and not h2:
        return {}
    merged = {}
    keys = set(h1) | set(h2)
    for k in keys:
        merged[k] = list(h1.get(k, [])) + list(h2.get(k, []))
    merged["phase_boundary"] = len(h1.get("accuracy", []))
    return merged


def save(fig, name: str):
    path = os.path.join(PLOTS_DIR, f"{name}.png")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved → {path}")


# ── 1. Training history (per model) ───────────────────────────────────────────

def plot_training_history(model_name: str, display_name: str):
    h1 = read_csv(os.path.join(LOGS_DIR, f"{model_name}_phase1.csv"))
    h2 = read_csv(os.path.join(LOGS_DIR, f"{model_name}_phase2.csv"))

    if not h1 and not h2:
        print(f"  No CSV logs for {model_name}, skipping.")
        return

    hist = stitch_history(h1, h2)
    epochs = list(range(1, len(hist["accuracy"]) + 1))
    boundary = hist.get("phase_boundary", 0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f"{display_name} — Training History", fontsize=14, fontweight="bold")

    # Accuracy
    ax1.plot(epochs, hist["accuracy"],     color=BLUE,   lw=2, label="Train Acc")
    ax1.plot(epochs, hist["val_accuracy"], color=ORANGE, lw=2, label="Val Acc", linestyle="--")
    if boundary and boundary < len(epochs):
        ax1.axvline(boundary + 0.5, color=GRAY, lw=1.5, linestyle=":", label="Phase 1→2")
        ax1.text(boundary + 0.8, 0.02, "Fine-tune\nstart", fontsize=8, color=GRAY)
    ax1.set_title("Accuracy", fontsize=12)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Accuracy")
    ax1.set_ylim(0, 1.05)
    ax1.legend()

    # Loss
    ax2.plot(epochs, hist["loss"],     color=BLUE,   lw=2, label="Train Loss")
    ax2.plot(epochs, hist["val_loss"], color=ORANGE, lw=2, label="Val Loss", linestyle="--")
    if boundary and boundary < len(epochs):
        ax2.axvline(boundary + 0.5, color=GRAY, lw=1.5, linestyle=":")
    ax2.set_title("Loss", fontsize=12)
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Loss")
    ax2.legend()

    best_val = max(hist["val_accuracy"])
    ax1.axhline(best_val, color=GREEN, lw=1, linestyle="--", alpha=0.6)
    ax1.text(len(epochs) * 0.6, best_val + 0.01,
             f"Best val: {best_val*100:.1f}%", color=GREEN, fontsize=9)

    save(fig, f"training_history_{model_name}")


# ── 2. Phase comparison (per model) ───────────────────────────────────────────

def plot_phase_comparison(model_name: str, display_name: str):
    h1 = read_csv(os.path.join(LOGS_DIR, f"{model_name}_phase1.csv"))
    h2 = read_csv(os.path.join(LOGS_DIR, f"{model_name}_phase2.csv"))

    if not h1 and not h2:
        return

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle(f"{display_name} — Phase 1 vs Phase 2 Accuracy", fontsize=13, fontweight="bold")

    for ax, h, title, color in zip(
        axes,
        [h1, h2],
        ["Phase 1: Head-only (base frozen)", "Phase 2: Fine-tuning"],
        [BLUE, GREEN],
    ):
        if not h:
            ax.set_visible(False)
            continue
        ep = list(range(1, len(h["accuracy"]) + 1))
        ax.plot(ep, h["accuracy"],     color=color,  lw=2, label="Train")
        ax.plot(ep, h["val_accuracy"], color=ORANGE, lw=2, label="Val", linestyle="--")
        best = max(h["val_accuracy"])
        ax.axhline(best, color=GRAY, lw=1, linestyle=":")
        ax.text(ep[-1] * 0.55, best + 0.01, f"Best: {best*100:.1f}%", fontsize=8, color=GRAY)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Accuracy")
        ax.set_ylim(0, 1.05)
        ax.legend(fontsize=8)

    save(fig, f"phase_comparison_{model_name}")


# ── 3. Model comparison bar chart ─────────────────────────────────────────────

def plot_model_comparison():
    model_configs = [
        ("MobileNetV2\n(Standard)",  "mobilenetv2_standard"),
        ("EfficientNetV2S\n(Standard)",  MODEL_STANDARD),
        ("EfficientNetV2S\n(Optimized)", MODEL_OPTIMIZED),
    ]

    rows = []
    for label, name in model_configs:
        r = load_results(name)
        if r:
            rows.append({
                "label":    label,
                "accuracy": r.get("test_accuracy", 0) * 100,
                "infer_ms": r.get("inference_ms", 0),
                "train_s":  r.get("train_time_s", 0) / 60,  # convert to minutes
            })

    if not rows:
        print("  No results JSONs found, skipping model comparison.")
        return

    labels      = [r["label"]    for r in rows]
    accuracies  = [r["accuracy"] for r in rows]
    infer_ms    = [r["infer_ms"] for r in rows]
    train_mins  = [r["train_s"]  for r in rows]
    colors      = [BLUE, GREEN, ORANGE][:len(rows)]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("Model Comparison", fontsize=14, fontweight="bold")

    def bar_panel(ax, vals, title, ylabel, fmt=".1f", color_list=None):
        cl = color_list or colors
        bars = ax.bar(labels, vals, color=cl[:len(labels)], edgecolor="black", width=0.5, zorder=3)
        ax.set_title(title, fontsize=11)
        ax.set_ylabel(ylabel)
        ax.set_ylim(0, max(vals) * 1.25 if max(vals) > 0 else 1)
        ax.yaxis.grid(True, zorder=0)
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + max(vals) * 0.02,
                f"{v:{fmt}}",
                ha="center", va="bottom", fontsize=10, fontweight="bold",
            )
        ax.tick_params(axis="x", labelsize=9)

    bar_panel(axes[0], accuracies,  "Test Accuracy (%)",     "%",    ".1f")
    bar_panel(axes[1], infer_ms,    "Inference Latency",     "ms / image", ".1f")
    bar_panel(axes[2], train_mins,  "Training Time",         "minutes",    ".0f")

    save(fig, "model_comparison")


# ── 4. Val accuracy overlay (all models on one chart) ─────────────────────────

def plot_val_accuracy_overlay():
    entries = [
        ("MobileNetV2 Standard",       "mobilenetv2_standard",       BLUE),
        ("EfficientNetV2S Standard",   MODEL_STANDARD,               GREEN),
        ("EfficientNetV2S Optimized",  MODEL_OPTIMIZED,              ORANGE),
    ]

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.set_title("Validation Accuracy — All Models", fontsize=13, fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Val Accuracy")

    plotted = False
    for display, name, color in entries:
        h1 = read_csv(os.path.join(LOGS_DIR, f"{name}_phase1.csv"))
        h2 = read_csv(os.path.join(LOGS_DIR, f"{name}_phase2.csv"))
        hist = stitch_history(h1, h2)
        if not hist:
            continue
        ep = list(range(1, len(hist["val_accuracy"]) + 1))
        boundary = hist.get("phase_boundary", 0)
        ax.plot(ep, hist["val_accuracy"], color=color, lw=2, label=display)
        if boundary and boundary < len(ep):
            ax.axvline(boundary + 0.5, color=color, lw=0.8, linestyle=":", alpha=0.5)
        plotted = True

    if not plotted:
        print("  No CSV logs found for overlay, skipping.")
        plt.close(fig)
        return

    ax.set_ylim(0, 1.05)
    ax.legend()
    save(fig, "val_accuracy_overlay")


# ── main ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Generating plots ...")

    model_configs = [
        (MODEL_STANDARD,  "EfficientNetV2S Standard"),
        (MODEL_OPTIMIZED, "EfficientNetV2S Optimized"),
        ("mobilenetv2_standard", "MobileNetV2 Standard"),
    ]

    for name, display in model_configs:
        print(f"\n[{display}]")
        plot_training_history(name, display)
        plot_phase_comparison(name, display)

    print("\n[Comparison charts]")
    plot_model_comparison()
    plot_val_accuracy_overlay()

    print(f"\nAll plots saved to {PLOTS_DIR}/")

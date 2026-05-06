"""Plotting utilities for training history, confusion matrix, and comparisons."""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
from config import PLOTS_DIR


def plot_training_history(history, title: str, save_name: str):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(title, fontsize=14)

    axes[0].plot(history["accuracy"], label="Train Acc")
    axes[0].plot(history["val_accuracy"], label="Val Acc")
    axes[0].set_title("Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[0].grid(True)

    axes[1].plot(history["loss"], label="Train Loss")
    axes[1].plot(history["val_loss"], label="Val Loss")
    axes[1].set_title("Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    axes[1].grid(True)

    path = os.path.join(PLOTS_DIR, f"{save_name}.png")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved training plot → {path}")


def plot_confusion_matrix(y_true, y_pred, class_names: list, save_name: str):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(max(10, len(class_names)), max(8, len(class_names) - 2)))
    sns.heatmap(
        cm,
        annot=len(class_names) <= 20,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix")
    plt.xticks(rotation=45, ha="right", fontsize=7)
    plt.yticks(rotation=0, fontsize=7)
    path = os.path.join(PLOTS_DIR, f"{save_name}.png")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved confusion matrix → {path}")


def plot_performance_comparison(results: dict, save_name: str = "performance_comparison"):
    """
    results = {
        "Standard TF":  {"accuracy": 0.94, "train_time_s": 300, "inference_ms": 45, "cpu_%": 70},
        "Optimized TF": {"accuracy": 0.94, "train_time_s": 210, "inference_ms": 28, "cpu_%": 85},
    }
    """
    models  = list(results.keys())
    metrics = ["accuracy", "train_time_s", "inference_ms", "cpu_%"]
    labels  = ["Accuracy", "Train Time (s)", "Inference (ms/img)", "CPU Util (%)"]
    colors  = ["#4C72B0", "#55A868"]

    fig, axes = plt.subplots(1, 4, figsize=(18, 5))
    fig.suptitle("Standard TF vs Optimized TF (Mixed Precision + XLA)", fontsize=13)

    for ax, metric, label in zip(axes, metrics, labels):
        vals = [results[m].get(metric, 0) for m in models]
        bars = ax.bar(models, vals, color=colors[:len(models)], edgecolor="black", width=0.5)
        ax.set_title(label)
        ax.set_ylim(0, max(vals) * 1.25)
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + max(vals) * 0.02,
                f"{v:.2f}",
                ha="center", va="bottom", fontsize=10,
            )
        ax.tick_params(axis="x", rotation=15)

    path = os.path.join(PLOTS_DIR, f"{save_name}.png")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved comparison plot → {path}")


def plot_sample_predictions(images, true_labels, pred_labels, class_names, save_name: str, n=12):
    cols = 4
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3, rows * 3))
    axes = axes.flatten()

    for i in range(n):
        ax = axes[i]
        ax.imshow(images[i])
        true_name = class_names[true_labels[i]].split("___")[-1].replace("_", " ")
        pred_name = class_names[pred_labels[i]].split("___")[-1].replace("_", " ")
        color = "green" if true_labels[i] == pred_labels[i] else "red"
        ax.set_title(f"T: {true_name}\nP: {pred_name}", fontsize=7, color=color)
        ax.axis("off")

    for ax in axes[n:]:
        ax.axis("off")

    path = os.path.join(PLOTS_DIR, f"{save_name}.png")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved sample predictions → {path}")

"""
Model evaluation — generates accuracy, F1, confusion matrix, and sample predictions.
"""

import os, json
import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score, classification_report,
)
from config import MODELS_DIR, LOGS_DIR, PLOTS_DIR
from utils.data_loader import build_datasets
from utils.visualization import (
    plot_confusion_matrix, plot_sample_predictions, plot_training_history,
)


def evaluate_model(model_name: str):
    """
    Loads a saved .keras model and evaluates it on the held-out test set.
    Saves confusion matrix, sample predictions, and a JSON metrics report.
    """
    model_path = os.path.join(MODELS_DIR, f"{model_name}.keras")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}")

    print(f"\nEvaluating {model_name} ...")
    model = tf.keras.models.load_model(model_path)

    _, _, test_ds, class_names, num_classes = build_datasets()

    all_preds, all_true, all_images = [], [], []

    for images, labels in test_ds:
        preds = model(images, training=False).numpy()
        all_preds.extend(np.argmax(preds, axis=1))
        # labels are one-hot float32 — convert back to integer class indices
        lbl = labels.numpy()
        if lbl.ndim == 2:
            lbl = np.argmax(lbl, axis=1)
        all_true.extend(lbl)
        if len(all_images) < 12:
            all_images.extend(images.numpy())

    y_true = np.array(all_true)
    y_pred = np.array(all_preds)

    acc  = accuracy_score(y_true, y_pred)
    f1   = f1_score(y_true, y_pred, average="weighted")
    prec = precision_score(y_true, y_pred, average="weighted", zero_division=0)
    rec  = recall_score(y_true, y_pred, average="weighted", zero_division=0)

    print(f"\nTest Accuracy : {acc:.4f}")
    print(f"Weighted F1   : {f1:.4f}")
    print(f"Precision     : {prec:.4f}")
    print(f"Recall        : {rec:.4f}")
    print("\nPer-class report:")
    print(classification_report(y_true, y_pred, target_names=class_names, zero_division=0))

    # Plots
    plot_confusion_matrix(y_true, y_pred, class_names, save_name=f"{model_name}_cm")
    plot_sample_predictions(
        all_images[:12], y_true[:12], y_pred[:12], class_names,
        save_name=f"{model_name}_samples",
    )

    # Save metrics
    metrics = {
        "model":     model_name,
        "accuracy":  round(float(acc), 4),
        "f1_weighted": round(float(f1), 4),
        "precision": round(float(prec), 4),
        "recall":    round(float(rec), 4),
        "num_classes": num_classes,
        "num_test_samples": len(y_true),
    }
    out = os.path.join(LOGS_DIR, f"{model_name}_eval.json")
    with open(out, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Metrics saved → {out}")
    return metrics

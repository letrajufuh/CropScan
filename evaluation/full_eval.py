"""
Comprehensive model evaluation.

Metrics : accuracy, top-5 accuracy, precision, recall, F1 (weighted + macro),
          ROC-AUC (OvR macro), Cohen's kappa, per-class breakdown.

Plots   : confusion matrix (normalised), ROC curves, Precision-Recall curves,
          per-class F1 bar chart, accuracy/loss training history,
          sample predictions (correct + wrong).

Usage:
    python3 evaluation/full_eval.py                          # all saved models
    python3 evaluation/full_eval.py efficientnetv2s_standard # specific model
"""

import os, sys, json, csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

import tensorflow as tf
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    roc_auc_score, roc_curve, auc,
    precision_recall_curve, average_precision_score,
    confusion_matrix, classification_report, cohen_kappa_score,
)

# project root on path when running as script
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import MODELS_DIR, LOGS_DIR, PLOTS_DIR
from utils.data_loader import build_datasets

sns.set_theme(style="whitegrid")
PALETTE = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3",
           "#937860", "#DA8BC3", "#8C8C8C", "#CCB974", "#64B5CD"]


# ── helpers ────────────────────────────────────────────────────────────────────

def _short(cls: str) -> str:
    """Apple___Apple_scab  →  Apple scab"""
    parts = cls.split("___")
    return parts[-1].replace("_", " ") if len(parts) > 1 else cls.replace("_", " ")


def _read_csv(path: str) -> dict:
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return {}
    return {k: [float(r[k]) for r in rows] for k in rows[0] if k != "epoch"}


def _save(fig, name: str):
    path = os.path.join(PLOTS_DIR, f"{name}.png")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"    saved → {path}")


# ── inference ──────────────────────────────────────────────────────────────────

def _run_inference(model, test_ds, num_classes: int):
    # Retry up to 3 times: macOS Metal driver sends EINTR signals that can
    # interrupt parallel tf.data file reads — restarting the iterator clears it.
    for attempt in range(3):
        try:
            y_true, y_prob, images = [], [], []
            for imgs, labels in test_ds:
                probs = tf.nn.softmax(model(imgs, training=False)).numpy()
                y_prob.extend(probs)
                lbl = labels.numpy()
                if lbl.ndim == 2:
                    lbl = np.argmax(lbl, axis=1)
                y_true.extend(lbl)
                if len(images) < 32:
                    images.extend(imgs.numpy())
            return np.array(y_true), np.array(y_prob), images
        except (tf.errors.InternalError, tf.errors.UnavailableError) as e:
            if attempt < 2:
                print(f"  Transient IO error (macOS EINTR), retrying {attempt + 2}/3 ...")
            else:
                raise


# ── metrics ────────────────────────────────────────────────────────────────────

def compute_metrics(y_true, y_prob, class_names) -> dict:
    n = len(class_names)
    y_pred = np.argmax(y_prob, axis=1)

    acc    = accuracy_score(y_true, y_pred)
    top5   = float(np.mean([y_true[i] in np.argsort(y_prob[i])[-5:] for i in range(len(y_true))]))
    prec_w = precision_score(y_true, y_pred, average="weighted", zero_division=0)
    rec_w  = recall_score(y_true, y_pred, average="weighted",  zero_division=0)
    f1_w   = f1_score(y_true, y_pred, average="weighted",      zero_division=0)
    f1_m   = f1_score(y_true, y_pred, average="macro",         zero_division=0)
    kappa  = cohen_kappa_score(y_true, y_pred)

    y_oh   = np.eye(n)[y_true]
    roc_auc = roc_auc_score(y_oh, y_prob, multi_class="ovr", average="macro")
    ap_macro = average_precision_score(y_oh, y_prob, average="macro")

    f1_pc  = f1_score(y_true, y_pred, average=None, zero_division=0)
    prec_pc = precision_score(y_true, y_pred, average=None, zero_division=0)
    rec_pc  = recall_score(y_true, y_pred, average=None,  zero_division=0)

    return {
        "accuracy":           round(float(acc),     4),
        "top5_accuracy":      round(float(top5),    4),
        "precision_weighted": round(float(prec_w),  4),
        "recall_weighted":    round(float(rec_w),   4),
        "f1_weighted":        round(float(f1_w),    4),
        "f1_macro":           round(float(f1_m),    4),
        "roc_auc_macro_ovr":  round(float(roc_auc), 4),
        "avg_precision_macro":round(float(ap_macro),4),
        "cohen_kappa":        round(float(kappa),   4),
        "f1_per_class":       [round(v, 4) for v in f1_pc.tolist()],
        "precision_per_class":[round(v, 4) for v in prec_pc.tolist()],
        "recall_per_class":   [round(v, 4) for v in rec_pc.tolist()],
    }


def print_metrics(m: dict, class_names):
    print(f"\n  {'Accuracy':<30} {m['accuracy']*100:.2f}%")
    print(f"  {'Top-5 Accuracy':<30} {m['top5_accuracy']*100:.2f}%")
    print(f"  {'Precision (weighted)':<30} {m['precision_weighted']:.4f}")
    print(f"  {'Recall (weighted)':<30} {m['recall_weighted']:.4f}")
    print(f"  {'F1 (weighted)':<30} {m['f1_weighted']:.4f}")
    print(f"  {'F1 (macro)':<30} {m['f1_macro']:.4f}")
    print(f"  {'ROC-AUC (macro OvR)':<30} {m['roc_auc_macro_ovr']:.4f}")
    print(f"  {'Avg Precision (macro)':<30} {m['avg_precision_macro']:.4f}")
    print(f"  {'Cohen Kappa':<30} {m['cohen_kappa']:.4f}")

    # Worst and best classes by F1
    f1s   = list(zip(class_names, m["f1_per_class"]))
    worst = sorted(f1s, key=lambda x: x[1])[:5]
    best  = sorted(f1s, key=lambda x: x[1], reverse=True)[:5]
    print(f"\n  Top-5 classes by F1:")
    for cls, v in best:
        print(f"    {_short(cls):<35} {v:.4f}")
    print(f"\n  Bottom-5 classes by F1:")
    for cls, v in worst:
        print(f"    {_short(cls):<35} {v:.4f}")


# ── plots ──────────────────────────────────────────────────────────────────────

def plot_confusion_matrix(y_true, y_pred, class_names, tag: str):
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    short = [_short(c) for c in class_names]
    n = len(class_names)
    fs = max(5, 9 - n // 10)

    fig, ax = plt.subplots(figsize=(n * 0.55 + 2, n * 0.5 + 2))
    sns.heatmap(
        cm_norm, ax=ax,
        cmap="Blues", vmin=0, vmax=1,
        xticklabels=short, yticklabels=short,
        linewidths=0.3, linecolor="#dddddd",
        annot=(n <= 20), fmt=".2f",
    )
    ax.set_title(f"Normalised Confusion Matrix — {tag}", fontsize=11, fontweight="bold")
    ax.set_xlabel("Predicted", fontsize=9)
    ax.set_ylabel("True", fontsize=9)
    plt.xticks(rotation=45, ha="right", fontsize=fs)
    plt.yticks(rotation=0, fontsize=fs)
    _save(fig, f"confusion_matrix_{tag}")


def plot_roc_curves(y_true, y_prob, class_names, tag: str):
    n = len(class_names)
    y_oh = np.eye(n)[y_true]

    # macro-average ROC
    fpr_grid = np.linspace(0, 1, 500)
    tprs = []
    aucs = []
    for i in range(n):
        fpr, tpr, _ = roc_curve(y_oh[:, i], y_prob[:, i])
        tprs.append(np.interp(fpr_grid, fpr, tpr))
        aucs.append(auc(fpr, tpr))
    mean_tpr = np.mean(tprs, axis=0)
    macro_auc = np.mean(aucs)

    # 5 hardest classes (lowest AUC)
    worst_idx = np.argsort(aucs)[:5]

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.plot(fpr_grid, mean_tpr, color="#4C72B0", lw=2.5,
            label=f"Macro-average (AUC = {macro_auc:.3f})")
    ax.fill_between(fpr_grid, mean_tpr - np.std(tprs, axis=0),
                    mean_tpr + np.std(tprs, axis=0), alpha=0.15, color="#4C72B0")
    for k, i in enumerate(worst_idx):
        fpr, tpr, _ = roc_curve(y_oh[:, i], y_prob[:, i])
        ax.plot(fpr, tpr, lw=1.5, linestyle="--", color=PALETTE[k + 1],
                label=f"{_short(class_names[i])} (AUC={aucs[i]:.3f})")
    ax.plot([0, 1], [0, 1], "k:", lw=1, label="Random")
    ax.set_title(f"ROC Curves — {tag}", fontsize=12, fontweight="bold")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(fontsize=8, loc="lower right")
    _save(fig, f"roc_curves_{tag}")


def plot_precision_recall(y_true, y_prob, class_names, tag: str):
    n = len(class_names)
    y_oh = np.eye(n)[y_true]

    rec_grid = np.linspace(0, 1, 500)
    precs_interp = []
    aps = []
    for i in range(n):
        prec, rec, _ = precision_recall_curve(y_oh[:, i], y_prob[:, i])
        precs_interp.append(np.interp(rec_grid, rec[::-1], prec[::-1]))
        aps.append(average_precision_score(y_oh[:, i], y_prob[:, i]))
    mean_prec = np.mean(precs_interp, axis=0)
    macro_ap  = np.mean(aps)

    worst_idx = np.argsort(aps)[:5]

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.plot(rec_grid, mean_prec, color="#55A868", lw=2.5,
            label=f"Macro-average (AP = {macro_ap:.3f})")
    ax.fill_between(rec_grid, mean_prec - np.std(precs_interp, axis=0),
                    mean_prec + np.std(precs_interp, axis=0), alpha=0.15, color="#55A868")
    for k, i in enumerate(worst_idx):
        prec, rec, _ = precision_recall_curve(y_oh[:, i], y_prob[:, i])
        ax.plot(rec, prec, lw=1.5, linestyle="--", color=PALETTE[k + 1],
                label=f"{_short(class_names[i])} (AP={aps[i]:.3f})")
    ax.set_title(f"Precision-Recall Curves — {tag}", fontsize=12, fontweight="bold")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.legend(fontsize=8, loc="upper right")
    _save(fig, f"pr_curves_{tag}")


def plot_per_class_f1(f1_pc, class_names, tag: str):
    short = [_short(c) for c in class_names]
    idx   = np.argsort(f1_pc)
    vals  = np.array(f1_pc)[idx]
    labs  = [short[i] for i in idx]
    colors = ["#C44E52" if v < 0.7 else "#DD8452" if v < 0.9 else "#55A868" for v in vals]

    fig, ax = plt.subplots(figsize=(7, max(8, len(class_names) * 0.28)))
    bars = ax.barh(labs, vals, color=colors, edgecolor="white", height=0.7)
    ax.set_xlim(0, 1.08)
    ax.axvline(np.mean(f1_pc), color="#4C72B0", lw=1.5, linestyle="--",
               label=f"Mean F1 = {np.mean(f1_pc):.3f}")
    for bar, v in zip(bars, vals):
        ax.text(v + 0.01, bar.get_y() + bar.get_height() / 2,
                f"{v:.2f}", va="center", fontsize=7)
    ax.set_title(f"Per-class F1 Score — {tag}", fontsize=11, fontweight="bold")
    ax.set_xlabel("F1 Score")
    ax.legend(fontsize=9)
    _save(fig, f"per_class_f1_{tag}")


def plot_training_history(model_name: str, tag: str):
    h1 = _read_csv(os.path.join(LOGS_DIR, f"{model_name}_phase1.csv"))
    h2 = _read_csv(os.path.join(LOGS_DIR, f"{model_name}_phase2.csv"))
    if not h1 and not h2:
        return

    acc  = list(h1.get("accuracy", [])) + list(h2.get("accuracy", []))
    vacc = list(h1.get("val_accuracy", [])) + list(h2.get("val_accuracy", []))
    loss = list(h1.get("loss", [])) + list(h2.get("loss", []))
    vloss= list(h1.get("val_loss", [])) + list(h2.get("val_loss", []))
    ep   = list(range(1, len(acc) + 1))
    bdry = len(h1.get("accuracy", []))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle(f"Training History — {tag}", fontsize=13, fontweight="bold")

    for ax, train, val, title, ylabel in [
        (ax1, acc,  vacc,  "Accuracy", "Accuracy"),
        (ax2, loss, vloss, "Loss",     "Loss"),
    ]:
        ax.plot(ep, train, color="#4C72B0", lw=2,   label="Train")
        ax.plot(ep, val,   color="#DD8452", lw=2,   label="Val", linestyle="--")
        if bdry and bdry < len(ep):
            ax.axvline(bdry + 0.5, color="#8c8c8c", lw=1.5, linestyle=":",
                       label="Phase 1→2")
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.legend()

    best = max(vacc)
    ax1.axhline(best, color="#55A868", lw=1, linestyle="--", alpha=0.7)
    ax1.text(len(ep) * 0.55, best + 0.005, f"Best val: {best*100:.1f}%",
             color="#55A868", fontsize=9)
    _save(fig, f"training_history_{tag}")


def plot_sample_predictions(images, y_true, y_pred, y_prob, class_names, tag: str, n=16):
    correct_idx = [i for i in range(len(y_true)) if y_true[i] == y_pred[i]][:n // 2]
    wrong_idx   = [i for i in range(len(y_true)) if y_true[i] != y_pred[i]][:n // 2]
    chosen = correct_idx + wrong_idx
    if not chosen:
        return

    cols = 4
    rows = (len(chosen) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.2, rows * 3.4))
    axes = axes.flatten()
    fig.suptitle(f"Sample Predictions — {tag}\n(green = correct, red = wrong)",
                 fontsize=11, fontweight="bold")

    for k, i in enumerate(chosen):
        ax = axes[k]
        img = np.clip(images[i], 0, 1)
        ax.imshow(img)
        conf = y_prob[i][y_pred[i]] * 100
        true_s = _short(class_names[y_true[i]])
        pred_s = _short(class_names[y_pred[i]])
        color  = "#2ca02c" if y_true[i] == y_pred[i] else "#d62728"
        ax.set_title(
            f"True: {true_s}\nPred: {pred_s} ({conf:.0f}%)",
            fontsize=7, color=color, pad=3,
        )
        ax.axis("off")

    for ax in axes[len(chosen):]:
        ax.axis("off")

    _save(fig, f"sample_predictions_{tag}")


def plot_metrics_summary(metrics_list: list):
    """Grouped bar chart comparing all evaluated models."""
    if len(metrics_list) < 2:
        return
    labels  = [m["model"] for m in metrics_list]
    short_l = [l.replace("efficientnetv2s_", "EffNet-").replace("mobilenetv2_", "MNv2-") for l in labels]
    keys    = ["accuracy", "f1_weighted", "roc_auc_macro_ovr", "cohen_kappa"]
    titles  = ["Accuracy", "F1 (weighted)", "ROC-AUC", "Cohen Kappa"]

    x   = np.arange(len(keys))
    w   = 0.8 / len(labels)
    fig, ax = plt.subplots(figsize=(11, 5))
    fig.suptitle("Metric Comparison — All Models", fontsize=13, fontweight="bold")

    for j, (lbl, m) in enumerate(zip(short_l, metrics_list)):
        vals = [m[k] for k in keys]
        bars = ax.bar(x + j * w, vals, width=w, label=lbl,
                      color=PALETTE[j], edgecolor="white")
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.005,
                    f"{v:.3f}", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x + w * (len(labels) - 1) / 2)
    ax.set_xticklabels(titles, fontsize=10)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score")
    ax.legend(fontsize=9)
    ax.yaxis.grid(True, alpha=0.4, zorder=0)
    _save(fig, "metrics_summary_all_models")


# ── main evaluation ────────────────────────────────────────────────────────────

def evaluate(model_name: str) -> dict:
    model_path = os.path.join(MODELS_DIR, f"{model_name}.keras")
    if not os.path.exists(model_path):
        print(f"  Model not found: {model_path}")
        return {}

    print(f"\n{'='*60}")
    print(f"  {model_name}")
    print(f"{'='*60}")

    tf.keras.mixed_precision.set_global_policy("float32")
    model = tf.keras.models.load_model(model_path, compile=False)

    _, _, test_ds, class_names, num_classes = build_datasets()
    y_true, y_prob, images = _run_inference(model, test_ds, num_classes)
    y_pred = np.argmax(y_prob, axis=1)

    m = compute_metrics(y_true, y_prob, class_names)
    m["model"] = model_name
    print_metrics(m, class_names)

    tag = model_name
    print(f"\n  Generating plots ...")
    plot_confusion_matrix(y_true, y_pred, class_names, tag)
    plot_roc_curves(y_true, y_prob, class_names, tag)
    plot_precision_recall(y_true, y_prob, class_names, tag)
    plot_per_class_f1(m["f1_per_class"], class_names, tag)
    plot_training_history(model_name, tag)
    plot_sample_predictions(images, y_true, y_pred, y_prob, class_names, tag)

    # Save JSON report
    out = os.path.join(LOGS_DIR, f"{model_name}_full_eval.json")
    with open(out, "w") as f:
        json.dump(m, f, indent=2)
    print(f"  Metrics JSON → {out}")

    return m


if __name__ == "__main__":
    targets = sys.argv[1:] if len(sys.argv) > 1 else [
        "efficientnetv2s_standard",
        "efficientnetv2s_optimized",
        "mobilenetv2_standard",
    ]

    all_metrics = []
    for name in targets:
        result = evaluate(name)
        if result:
            all_metrics.append(result)

    if len(all_metrics) > 1:
        print("\n[Cross-model summary chart]")
        plot_metrics_summary(all_metrics)

    print(f"\nDone. All plots in {PLOTS_DIR}/")

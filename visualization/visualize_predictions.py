"""
visualization/visualize_predictions.py
========================================
Visualisation utilities for DR detection results.

Functions:
  - Plot confusion matrix (normalised and raw counts)
  - Plot class distribution (train / val comparison)
  - Plot training history curves (loss, QWK, LR)
  - Plot sample predictions with Grad-CAM overlays
  - Plot per-class probability distributions (calibration)
  - Plot ROC curves (one-vs-rest)
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import seaborn as sns
from sklearn.metrics import roc_curve, auc
from sklearn.preprocessing import label_binarize

matplotlib.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size":   11,
    "axes.spines.top":   False,
    "axes.spines.right": False,
})

DR_CLASS_NAMES  = ["No DR", "Mild DR", "Moderate DR", "Severe DR", "Proliferative DR"]
PALETTE         = sns.color_palette("husl", 5)


# ── Confusion Matrix ──────────────────────────────────────────────────────────

def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    normalise: bool = True,
    title: str = "Confusion Matrix",
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (8, 7),
) -> plt.Figure:
    """
    Plot a confusion matrix for DR severity predictions.

    Args:
        y_true:     Ground truth labels.
        y_pred:     Predicted labels.
        normalise:  If True, normalise rows to show recall per class.
        title:      Plot title.
        save_path:  If provided, save figure to this path.
        figsize:    Figure size (width, height) in inches.

    Returns:
        matplotlib Figure object.
    """
    from sklearn.metrics import confusion_matrix as _cm

    cm = _cm(y_true, y_pred)

    if normalise:
        row_sums = cm.sum(axis=1, keepdims=True)
        cm_display = np.divide(
            cm.astype(float),
            row_sums,
            where=(row_sums != 0),
        )
        fmt   = ".2f"
        vmax  = 1.0
        clabel = "Recall (row-normalised)"
    else:
        cm_display = cm
        fmt   = "d"
        vmax  = cm.max()
        clabel = "Count"

    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(
        cm_display,
        annot     = True,
        fmt       = fmt,
        cmap      = "Blues",
        vmin      = 0,
        vmax      = vmax,
        xticklabels = DR_CLASS_NAMES,
        yticklabels = DR_CLASS_NAMES,
        linewidths  = 0.5,
        linecolor   = "white",
        ax          = ax,
        cbar_kws    = {"label": clabel},
    )
    ax.set_title(title, fontsize=14, fontweight="bold", pad=15)
    ax.set_xlabel("Predicted Grade", fontsize=12)
    ax.set_ylabel("True Grade",      fontsize=12)
    ax.tick_params(axis="x", rotation=30)
    ax.tick_params(axis="y", rotation=0)

    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved: {save_path}")

    return fig


# ── Class Distribution ────────────────────────────────────────────────────────

def plot_class_distribution(
    train_labels: List[int],
    val_labels: Optional[List[int]] = None,
    title: str = "DR Class Distribution",
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (9, 5),
) -> plt.Figure:
    """
    Bar chart of class frequencies in train (and optionally val) splits.

    Args:
        train_labels: Training set integer labels.
        val_labels:   Optional validation set labels.
        title:        Plot title.
        save_path:    Save path.
        figsize:      Figure dimensions.

    Returns:
        matplotlib Figure.
    """
    train_counts = np.bincount(train_labels, minlength=5)

    fig, ax = plt.subplots(figsize=figsize)
    x = np.arange(5)
    width = 0.35 if val_labels is not None else 0.6

    bars = ax.bar(
        x - (width / 2 if val_labels else 0),
        train_counts,
        width,
        label="Train",
        color=[c for c in PALETTE],
        edgecolor="white",
        linewidth=0.8,
    )

    if val_labels is not None:
        val_counts = np.bincount(val_labels, minlength=5)
        ax.bar(
            x + width / 2,
            val_counts,
            width,
            label="Validation",
            color=[c for c in PALETTE],
            alpha=0.5,
            edgecolor="white",
        )
        ax.legend(fontsize=11)

    # Annotate with counts
    for bar in bars:
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            h + train_counts.max() * 0.01,
            f"{int(h):,}",
            ha="center", va="bottom", fontsize=9,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(DR_CLASS_NAMES, rotation=15, ha="right")
    ax.set_ylabel("Number of Images")
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.yaxis.grid(True, alpha=0.3)
    ax.set_axisbelow(True)

    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig


# ── Training History ──────────────────────────────────────────────────────────

def plot_training_history(
    history: Dict[str, list],
    title: str = "Training History",
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (14, 5),
) -> plt.Figure:
    """
    Plot training curves: loss, QWK, and learning rate over epochs.

    Args:
        history:   Dict with keys 'train_loss', 'val_loss', 'train_qwk',
                   'val_qwk', 'lr' (lists indexed by epoch).
        title:     Figure title.
        save_path: Save path.
        figsize:   Figure dimensions.

    Returns:
        matplotlib Figure.
    """
    epochs = range(1, len(history.get("train_loss", [])) + 1)

    fig = plt.figure(figsize=figsize)
    gs  = gridspec.GridSpec(1, 3, figure=fig, wspace=0.35)

    # ── Loss ──────────────────────────────────────────────────────────────
    ax1 = fig.add_subplot(gs[0])
    if "train_loss" in history:
        ax1.plot(epochs, history["train_loss"], "b-",  linewidth=2, label="Train")
    if "val_loss" in history:
        ax1.plot(epochs, history["val_loss"],   "r--", linewidth=2, label="Val")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title("Cross-Entropy Loss", fontweight="bold")
    ax1.legend()
    ax1.yaxis.grid(True, alpha=0.3)

    # ── QWK ───────────────────────────────────────────────────────────────
    ax2 = fig.add_subplot(gs[1])
    if "train_qwk" in history:
        ax2.plot(epochs, history["train_qwk"], "b-",  linewidth=2, label="Train")
    if "val_qwk" in history:
        ax2.plot(epochs, history["val_qwk"],   "r--", linewidth=2, label="Val")
        # Mark best epoch
        best_epoch = int(np.argmax(history["val_qwk"])) + 1
        best_qwk   = max(history["val_qwk"])
        ax2.scatter([best_epoch], [best_qwk], color="gold", s=100, zorder=5,
                    label=f"Best: {best_qwk:.3f}")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Quadratic Weighted Kappa")
    ax2.set_title("Validation QWK", fontweight="bold")
    ax2.legend()
    ax2.yaxis.grid(True, alpha=0.3)
    ax2.set_ylim(0, 1)

    # ── Learning Rate ─────────────────────────────────────────────────────
    ax3 = fig.add_subplot(gs[2])
    if "lr" in history:
        ax3.semilogy(epochs, history["lr"], "g-", linewidth=2)
    ax3.set_xlabel("Epoch")
    ax3.set_ylabel("Learning Rate (log scale)")
    ax3.set_title("Learning Rate Schedule", fontweight="bold")
    ax3.yaxis.grid(True, alpha=0.3)

    fig.suptitle(title, fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig


# ── Sample Predictions Grid ───────────────────────────────────────────────────

def plot_prediction_grid(
    images: List[np.ndarray],
    true_labels: List[int],
    pred_labels: List[int],
    probabilities: Optional[List[np.ndarray]] = None,
    gradcam_overlays: Optional[List[np.ndarray]] = None,
    n_samples: int = 8,
    title: str = "Sample Predictions",
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Display a grid of fundus images with their true and predicted DR grades.

    Optionally shows Grad-CAM overlays alongside each image.

    Args:
        images:           List of RGB uint8 numpy arrays (preprocessed images).
        true_labels:      List of ground truth DR grade integers.
        pred_labels:      List of predicted DR grade integers.
        probabilities:    Optional list of (5,) probability arrays per image.
        gradcam_overlays: Optional list of Grad-CAM overlay images.
        n_samples:        Number of samples to display (max 16).
        title:            Figure title.
        save_path:        Save path.

    Returns:
        matplotlib Figure.
    """
    n         = min(n_samples, len(images), 16)
    has_gradcam = gradcam_overlays is not None
    n_cols     = 4
    n_rows     = (n + n_cols - 1) // n_cols
    if has_gradcam:
        n_rows *= 2  # Double rows for side-by-side gradcam

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4 * n_cols, 4 * n_rows))
    axes = axes.flatten() if n_rows * n_cols > 1 else [axes]

    fig.suptitle(title, fontsize=14, fontweight="bold", y=1.01)

    for i in range(n):
        ax     = axes[i] if not has_gradcam else axes[i * 2]
        img    = images[i]
        true_l = true_labels[i]
        pred_l = pred_labels[i]

        ax.imshow(img)
        ax.axis("off")

        correct = (true_l == pred_l)
        colour  = "green" if correct else "red"

        title_str = f"True: {DR_CLASS_NAMES[true_l]}\nPred: {DR_CLASS_NAMES[pred_l]}"
        if probabilities is not None:
            conf = probabilities[i][pred_l]
            title_str += f"\nConf: {conf*100:.1f}%"

        ax.set_title(title_str, fontsize=9, color=colour, pad=3)

        # Add coloured border
        for spine in ax.spines.values():
            spine.set_edgecolor(colour)
            spine.set_linewidth(2)

        # Grad-CAM alongside
        if has_gradcam:
            ax_gc = axes[i * 2 + 1]
            ax_gc.imshow(gradcam_overlays[i])
            ax_gc.axis("off")
            ax_gc.set_title("Grad-CAM", fontsize=9, pad=3)

    # Hide unused axes
    for j in range(n * (2 if has_gradcam else 1), len(axes)):
        axes[j].axis("off")

    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig


# ── ROC Curves ────────────────────────────────────────────────────────────────

def plot_roc_curves(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    title: str = "ROC Curves (One-vs-Rest)",
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (8, 7),
) -> plt.Figure:
    """
    Plot one-vs-rest ROC curves for all 5 DR severity classes.

    Args:
        y_true:    Ground truth labels (N,).
        y_prob:    Predicted probabilities (N, 5).
        title:     Plot title.
        save_path: Save path.
        figsize:   Figure dimensions.

    Returns:
        matplotlib Figure.
    """
    y_bin = label_binarize(y_true, classes=list(range(5)))

    fig, ax = plt.subplots(figsize=figsize)

    for i, (cls_name, colour) in enumerate(zip(DR_CLASS_NAMES, PALETTE)):
        fpr, tpr, _ = roc_curve(y_bin[:, i], y_prob[:, i])
        roc_auc     = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=colour, linewidth=2,
                label=f"{cls_name} (AUC = {roc_auc:.3f})")

    ax.plot([0, 1], [0, 1], "k--", linewidth=1, alpha=0.5, label="Chance")
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.02])
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate",  fontsize=12)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.legend(loc="lower right", fontsize=10)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig


# ── Probability Calibration ───────────────────────────────────────────────────

def plot_confidence_histogram(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    confidences: np.ndarray,
    title: str = "Confidence Distribution",
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (9, 5),
) -> plt.Figure:
    """
    Histogram of prediction confidences, separated by correct/incorrect.

    High-confidence correct predictions indicate good calibration.
    High-confidence incorrect predictions indicate overconfidence.

    Args:
        y_true:      True labels.
        y_pred:      Predicted labels.
        confidences: Max softmax probabilities.
        title:       Plot title.
        save_path:   Save path.
        figsize:     Figure dimensions.

    Returns:
        matplotlib Figure.
    """
    correct   = confidences[y_true == y_pred]
    incorrect = confidences[y_true != y_pred]

    fig, ax = plt.subplots(figsize=figsize)
    bins = np.linspace(0, 1, 25)

    ax.hist(correct,   bins=bins, alpha=0.7, color="steelblue",  label=f"Correct (n={len(correct):,})")
    ax.hist(incorrect, bins=bins, alpha=0.7, color="tomato",     label=f"Incorrect (n={len(incorrect):,})")

    ax.axvline(x=0.5, color="gray", linestyle="--", alpha=0.6, label="50% threshold")
    ax.set_xlabel("Prediction Confidence (max softmax)", fontsize=12)
    ax.set_ylabel("Count", fontsize=12)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.legend(fontsize=11)
    ax.yaxis.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig


# ── Ensemble Comparison ───────────────────────────────────────────────────────

def plot_model_comparison(
    model_results: Dict[str, Dict[str, float]],
    metrics: Optional[List[str]] = None,
    title: str = "Model Performance Comparison",
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (10, 5),
) -> plt.Figure:
    """
    Bar chart comparing key metrics across models (single models + ensemble).

    Args:
        model_results: Dict mapping model_name → {metric_name: value}.
        metrics:       List of metrics to plot (default: qwk, accuracy, f1_macro).
        title:         Plot title.
        save_path:     Save path.
        figsize:       Figure dimensions.

    Returns:
        matplotlib Figure.
    """
    if metrics is None:
        metrics = ["qwk", "accuracy", "f1_macro"]

    model_names = list(model_results.keys())
    n_models    = len(model_names)
    n_metrics   = len(metrics)

    x      = np.arange(n_metrics)
    width  = 0.8 / n_models

    fig, ax = plt.subplots(figsize=figsize)
    colours = sns.color_palette("Set2", n_models)

    for i, (name, results) in enumerate(model_results.items()):
        values = [results.get(m, 0) for m in metrics]
        offset = (i - n_models / 2 + 0.5) * width
        bars = ax.bar(x + offset, values, width, label=name,
                      color=colours[i], edgecolor="white")

        for bar, val in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.005,
                f"{val:.3f}",
                ha="center", va="bottom", fontsize=8.5,
            )

    ax.set_xticks(x)
    ax.set_xticklabels([m.upper().replace("_", " ") for m in metrics], fontsize=11)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.legend(loc="lower right", fontsize=10)
    ax.set_ylim(0, 1.1)
    ax.yaxis.grid(True, alpha=0.3)
    ax.set_axisbelow(True)

    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig

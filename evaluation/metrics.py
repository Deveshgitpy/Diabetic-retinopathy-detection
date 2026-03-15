"""
evaluation/metrics.py
======================
Evaluation metrics for diabetic retinopathy grading.

Primary metric:
    Quadratic Weighted Kappa (QWK) — the official APTOS competition metric.
    QWK is ideal for ordinal classification tasks like DR grading because it
    accounts for partial credit: predicting grade 2 when the true grade is 3
    is a smaller error than predicting grade 0. A κ ≥ 0.81 indicates
    'almost perfect agreement' (Landis & Koch, 1977).

Secondary metrics:
    Accuracy, precision, recall, F1 (macro + weighted), ROC-AUC (OVR).
"""

from __future__ import annotations

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from typing import Dict, List, Optional, Tuple


# ── DR class metadata ─────────────────────────────────────────────────────────
DR_CLASS_NAMES = ["No DR", "Mild DR", "Moderate DR", "Severe DR", "Proliferative DR"]


# ── Core Metric Functions ─────────────────────────────────────────────────────

def quadratic_weighted_kappa(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: int = 5,
) -> float:
    """
    Compute Quadratic Weighted Kappa (QWK) for ordinal classification.

    QWK penalises predictions proportionally to the squared difference
    between predicted and true class. This is the standard evaluation
    metric for DR grading and the official Kaggle competition metric.

    Formula:
        κ_w = 1 − (Σ w_ij × O_ij) / (Σ w_ij × E_ij)

        w_ij = (i − j)² / (N − 1)²   (quadratic weight matrix)
        O_ij = observed agreement matrix
        E_ij = expected agreement matrix (outer product of marginals)

    Args:
        y_true:      Ground truth labels, shape (N,).
        y_pred:      Predicted labels, shape (N,).
        num_classes: Number of ordinal classes.

    Returns:
        QWK score in [-1, 1]. 1 = perfect agreement, 0 = random chance.
    """
    return float(
        cohen_kappa_score(y_true, y_pred, weights="quadratic")
    )


def compute_all_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: Optional[np.ndarray] = None,
    num_classes: int = 5,
) -> Dict[str, float]:
    """
    Compute the full suite of DR grading evaluation metrics.

    Args:
        y_true:      Ground truth integer labels (N,).
        y_pred:      Predicted integer labels (N,).
        y_prob:      Predicted probabilities (N, C). Required for AUC.
        num_classes: Number of DR severity classes.

    Returns:
        Dictionary of metric names → values.
    """
    results: Dict[str, float] = {}

    # ── Classification metrics ────────────────────────────────────────────
    results["accuracy"]         = float(accuracy_score(y_true, y_pred))
    results["precision_macro"]  = float(precision_score(y_true, y_pred, average="macro",    zero_division=0))
    results["precision_weighted"] = float(precision_score(y_true, y_pred, average="weighted", zero_division=0))
    results["recall_macro"]     = float(recall_score(y_true, y_pred,    average="macro",    zero_division=0))
    results["recall_weighted"]  = float(recall_score(y_true, y_pred,    average="weighted", zero_division=0))
    results["f1_macro"]         = float(f1_score(y_true, y_pred,        average="macro",    zero_division=0))
    results["f1_weighted"]      = float(f1_score(y_true, y_pred,        average="weighted", zero_division=0))

    # ── Primary metric: QWK ───────────────────────────────────────────────
    results["qwk"] = quadratic_weighted_kappa(y_true, y_pred, num_classes)

    # ── Per-class F1 ─────────────────────────────────────────────────────
    per_class_f1 = f1_score(y_true, y_pred, average=None, zero_division=0)
    for i, (cls_name, f1_val) in enumerate(zip(DR_CLASS_NAMES, per_class_f1)):
        results[f"f1_{cls_name.lower().replace(' ', '_')}"] = float(f1_val)

    # ── ROC-AUC (One-vs-Rest) ─────────────────────────────────────────────
    if y_prob is not None:
        try:
            results["auc_ovr"] = float(
                roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro")
            )
        except ValueError:
            # AUC undefined if some classes not in y_true (small val sets)
            results["auc_ovr"] = float("nan")

    return results


def compute_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    normalise: bool = False,
) -> np.ndarray:
    """
    Compute confusion matrix for DR severity predictions.

    Args:
        y_true:    Ground truth labels (N,).
        y_pred:    Predicted labels (N,).
        normalise: If True, normalise each row to sum to 1.

    Returns:
        Confusion matrix of shape (num_classes, num_classes).
        cm[i, j] = number of samples with true class i predicted as class j.
    """
    cm = confusion_matrix(y_true, y_pred)
    if normalise:
        cm = cm.astype(float)
        row_sums = cm.sum(axis=1, keepdims=True)
        cm = np.divide(cm, row_sums, where=(row_sums != 0))
    return cm


def classification_report_str(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> str:
    """
    Return a formatted per-class classification report.

    Args:
        y_true: Ground truth labels.
        y_pred: Predicted labels.

    Returns:
        Multi-line report string (precision, recall, F1, support per class).
    """
    return classification_report(
        y_true,
        y_pred,
        target_names=DR_CLASS_NAMES,
        digits=4,
        zero_division=0,
    )


# ── Batch-level accumulator for training loop ─────────────────────────────────

class MetricTracker:
    """
    Accumulates predictions and labels across batches for epoch-level evaluation.

    This avoids recomputing metrics on each mini-batch and ensures all metrics
    are computed on the full epoch-level distribution.

    Example:
        >>> tracker = MetricTracker()
        >>> for batch_logits, batch_labels in val_loader:
        ...     tracker.update(batch_logits, batch_labels)
        >>> metrics = tracker.compute()
    """

    def __init__(self) -> None:
        self._all_preds:  List[np.ndarray] = []
        self._all_labels: List[np.ndarray] = []
        self._all_probs:  List[np.ndarray] = []
        self._total_loss: float = 0.0
        self._n_batches:  int   = 0

    def update(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
        loss: Optional[float] = None,
    ) -> None:
        """
        Accumulate predictions from one batch.

        Args:
            logits: (B, C) raw model output on any device.
            labels: (B,) ground truth integer labels.
            loss:   Optional scalar batch loss for averaging.
        """
        with torch.no_grad():
            probs  = torch.softmax(logits, dim=1)       # (B, C)
            preds  = torch.argmax(probs, dim=1)          # (B,)

        self._all_probs.append(probs.cpu().numpy())
        self._all_preds.append(preds.cpu().numpy())
        self._all_labels.append(labels.cpu().numpy())

        if loss is not None:
            self._total_loss += loss
            self._n_batches  += 1

    def compute(self) -> Dict[str, float]:
        """
        Compute all metrics over accumulated predictions.

        Returns:
            Dict mapping metric name → value.
        """
        y_true = np.concatenate(self._all_labels)
        y_pred = np.concatenate(self._all_preds)
        y_prob = np.concatenate(self._all_probs) if self._all_probs else None

        metrics = compute_all_metrics(y_true, y_pred, y_prob)

        if self._n_batches > 0:
            metrics["loss"] = self._total_loss / self._n_batches

        return metrics

    def reset(self) -> None:
        """Clear all accumulated state."""
        self._all_preds.clear()
        self._all_labels.clear()
        self._all_probs.clear()
        self._total_loss = 0.0
        self._n_batches  = 0

    def get_predictions(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Return raw accumulated arrays.

        Returns:
            (y_true, y_pred, y_prob)
        """
        y_true = np.concatenate(self._all_labels)
        y_pred = np.concatenate(self._all_preds)
        y_prob = np.concatenate(self._all_probs) if self._all_probs else np.array([])
        return y_true, y_pred, y_prob


def format_metrics_string(metrics: Dict[str, float]) -> str:
    """
    Format metric dict as a concise single-line log string.

    Example output:
        Loss: 0.4213 | Acc: 82.4% | F1: 0.734 | QWK: 0.831

    Args:
        metrics: Dict of metric names → values.

    Returns:
        Formatted string for logging.
    """
    parts = []
    if "loss" in metrics:
        parts.append(f"Loss: {metrics['loss']:.4f}")
    if "accuracy" in metrics:
        parts.append(f"Acc: {metrics['accuracy']*100:.1f}%")
    if "f1_macro" in metrics:
        parts.append(f"F1: {metrics['f1_macro']:.4f}")
    if "qwk" in metrics:
        parts.append(f"QWK: {metrics['qwk']:.4f}")
    if "auc_ovr" in metrics:
        parts.append(f"AUC: {metrics['auc_ovr']:.4f}")

    return " | ".join(parts)

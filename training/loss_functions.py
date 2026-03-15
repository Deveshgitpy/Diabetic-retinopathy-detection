"""
training/loss_functions.py
===========================
Loss functions for multi-class diabetic retinopathy grading.

Three losses are implemented:
  1. WeightedCrossEntropyLoss  — Standard CE with inverse-frequency class weights.
  2. LabelSmoothingLoss         — CE with label smoothing (regularises overconfidence).
  3. FocalLoss                  — Down-weights easy examples, focuses on hard ones.

All losses inherit from nn.Module for seamless PyTorch integration.

Class imbalance context:
    APTOS 2019 training set:  No DR (49%), Moderate (27%), Mild (10%),
    Proliferative (8%), Severe (5%).
    Weighted CE inversely proportional to frequency addresses this imbalance.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class WeightedCrossEntropyLoss(nn.Module):
    """
    Cross-entropy loss with per-class weights to handle class imbalance.

    The weight for class k is w_k = N / (K × n_k) where:
      - N = total training samples
      - K = number of classes
      - n_k = number of samples in class k

    This ensures that each class contributes equally to the loss on average,
    preventing the majority class (No DR, 49%) from dominating training.

    Args:
        class_weights: Pre-computed tensor of class weights (K,).
                       If None, uses equal weights (standard CE).
        reduction:     'mean' (default), 'sum', or 'none'.

    Example:
        >>> loss_fn = WeightedCrossEntropyLoss(class_weights=weights)
        >>> loss = loss_fn(logits, targets)
    """

    def __init__(
        self,
        class_weights: Optional[torch.Tensor] = None,
        reduction: str = "mean",
    ) -> None:
        super().__init__()
        self.register_buffer("class_weights", class_weights)
        self.reduction = reduction

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute weighted cross-entropy loss.

        Args:
            logits:  Model output (B, C) — raw, un-normalised scores.
            targets: Ground truth class indices (B,) — integers in [0, C).

        Returns:
            Scalar loss value.
        """
        # Move weights to same device as logits
        weights = self.class_weights
        if weights is not None:
            weights = weights.to(logits.device)

        return F.cross_entropy(
            logits,
            targets,
            weight=weights,
            reduction=self.reduction,
        )


class LabelSmoothingLoss(nn.Module):
    """
    Cross-entropy loss with label smoothing.

    Label smoothing prevents overconfident predictions by replacing the
    hard one-hot target y=1 with a softened target y = 1 - ε + ε/K,
    and assigns ε/K to all other classes.

    This acts as a regulariser and has been shown to improve calibration —
    important in medical applications where well-calibrated probability
    outputs affect clinical decision-making.

    Args:
        num_classes:    Number of output classes.
        smoothing:      Label smoothing factor ε (typically 0.1).
        class_weights:  Optional per-class weights (same as WeightedCE).

    Reference:
        Szegedy et al. (2016). Rethinking the Inception Architecture. CVPR.
    """

    def __init__(
        self,
        num_classes: int = 5,
        smoothing: float = 0.1,
        class_weights: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.smoothing = smoothing
        self.register_buffer("class_weights", class_weights)

        if not (0.0 <= smoothing < 1.0):
            raise ValueError(f"smoothing must be in [0, 1), got {smoothing}")

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute label-smoothed cross-entropy loss.

        Args:
            logits:  (B, C) raw model output.
            targets: (B,) integer class labels.

        Returns:
            Scalar loss.
        """
        # Compute log-softmax over logits
        log_probs = F.log_softmax(logits, dim=1)  # (B, C)

        # Build smoothed target distribution
        # All classes get smoothing / num_classes; true class gets 1 - smoothing + smoothing/K
        smooth_val = self.smoothing / self.num_classes
        with torch.no_grad():
            smooth_targets = torch.full_like(log_probs, smooth_val)
            smooth_targets.scatter_(
                1,
                targets.unsqueeze(1),
                1.0 - self.smoothing + smooth_val,
            )

        # Negative log-likelihood: -sum(target * log_prob) per sample
        loss = -(smooth_targets * log_probs).sum(dim=1)  # (B,)

        # Apply optional class weights
        if self.class_weights is not None:
            weights = self.class_weights.to(logits.device)
            sample_weights = weights[targets]
            loss = loss * sample_weights

        return loss.mean()


class FocalLoss(nn.Module):
    """
    Focal Loss for handling class imbalance in DR grading.

    Focal loss down-weights easy, well-classified examples and focuses
    training on hard misclassified examples. This is particularly useful
    when the model learns No DR (majority class) trivially but struggles
    with rare Severe / Proliferative DR cases.

    FL(p_t) = -alpha_t × (1 - p_t)^gamma × log(p_t)

    Where:
      - p_t = predicted probability of the true class
      - gamma = focusing parameter (γ=2 is standard)
      - alpha_t = optional class-balance weight

    Args:
        gamma:         Focusing parameter (0 = standard CE, 2 = typical focal).
        alpha:         Per-class weight tensor. If None, uniform weighting.
        reduction:     'mean', 'sum', or 'none'.

    Reference:
        Lin et al. (2017). Focal Loss for Dense Object Detection. ICCV.
    """

    def __init__(
        self,
        gamma: float = 2.0,
        alpha: Optional[torch.Tensor] = None,
        reduction: str = "mean",
    ) -> None:
        super().__init__()
        self.gamma = gamma
        self.reduction = reduction
        self.register_buffer("alpha", alpha)

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute focal loss.

        Args:
            logits:  (B, C) raw model output.
            targets: (B,) integer class labels.

        Returns:
            Scalar loss.
        """
        # Standard CE gives -log(p_t)
        ce_loss = F.cross_entropy(logits, targets, reduction="none")  # (B,)

        # Compute p_t = probability of the correct class
        p_t = torch.exp(-ce_loss)

        # Focal weight: (1 - p_t)^gamma
        focal_weight = (1.0 - p_t) ** self.gamma

        # Optional alpha weighting
        if self.alpha is not None:
            alpha_t = self.alpha.to(logits.device)[targets]
            focal_loss = alpha_t * focal_weight * ce_loss
        else:
            focal_loss = focal_weight * ce_loss

        if self.reduction == "mean":
            return focal_loss.mean()
        elif self.reduction == "sum":
            return focal_loss.sum()
        return focal_loss


# ── Factory function ─────────────────────────────────────────────────────────

def build_loss_function(
    config: dict,
    class_counts: Optional[torch.Tensor] = None,
    device: str = "cpu",
) -> nn.Module:
    """
    Build the appropriate loss function from config.

    Args:
        config:        The 'loss' sub-dict from training_config.yaml.
        class_counts:  Tensor of per-class sample counts (used to compute weights).
        device:        Device string for weight tensor placement.

    Returns:
        nn.Module loss function.
    """
    loss_name   = config.get("name", "weighted_cross_entropy")
    num_classes = 5

    # ── Compute class weights from counts ─────────────────────────────────
    class_weights = None
    if class_counts is not None:
        # Inverse frequency weighting, normalised so weights sum to num_classes
        counts  = class_counts.float()
        total   = counts.sum()
        weights = total / (num_classes * counts)
        weights = weights / weights.sum() * num_classes
        class_weights = weights.to(device)
    elif config.get("class_weights") is not None:
        class_weights = torch.tensor(
            config["class_weights"],
            dtype=torch.float32,
            device=device,
        )

    if loss_name == "weighted_cross_entropy":
        return WeightedCrossEntropyLoss(class_weights=class_weights)

    elif loss_name == "label_smoothing":
        return LabelSmoothingLoss(
            num_classes=num_classes,
            smoothing=config.get("label_smoothing", 0.1),
            class_weights=class_weights,
        )

    elif loss_name == "focal":
        alpha = class_weights
        return FocalLoss(
            gamma=config.get("focal_gamma", 2.0),
            alpha=alpha,
        )

    else:
        raise ValueError(f"Unknown loss function: '{loss_name}'")


def compute_class_counts(labels: list) -> torch.Tensor:
    """
    Count samples per class from a list of integer labels.

    Args:
        labels: List of integer class labels.

    Returns:
        Tensor of shape (num_classes,) with per-class counts.
    """
    import torch
    counts = torch.zeros(5, dtype=torch.long)
    for label in labels:
        counts[int(label)] += 1
    return counts

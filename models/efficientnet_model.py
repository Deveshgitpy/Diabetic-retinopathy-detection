"""
models/efficientnet_model.py
=============================
EfficientNet-B4 with a custom multi-class classification head for
diabetic retinopathy grading (5 severity stages).

Architecture:
    EfficientNet-B4 backbone (pretrained on ImageNet)
    → Global Average Pooling  (1792-dim feature vector)
    → Dropout(p=0.4)
    → BatchNorm1d(1792)
    → Linear(1792 → 512) + ReLU
    → Dropout(p=0.3)
    → Linear(512 → 5)

Model selection rationale:
    EfficientNet-B4 uses compound scaling (depth × width × resolution) to
    achieve state-of-the-art accuracy with fewer parameters than VGG/ResNet.
    B4 variant (380×380 input) provides a good accuracy/compute tradeoff for
    high-resolution fundus images containing fine microaneurysm features.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from timm import create_model
from typing import Optional


class EfficientNetDR(nn.Module):
    """
    EfficientNet-B4 adapted for diabetic retinopathy severity grading.

    This model:
      - Loads pretrained ImageNet weights for the EfficientNet-B4 backbone.
      - Replaces the original 1000-class classification head with a custom
        head designed for 5-class DR grading.
      - Adds dropout and batch normalisation for regularisation.
      - Supports optional backbone freezing (useful during warm-up phase).

    Args:
        num_classes:      Number of output classes (5 for DR grading).
        pretrained:       Load ImageNet pretrained weights.
        dropout_backbone: Dropout probability applied after GAP.
        dropout_head:     Dropout probability in the classification head.
        hidden_dim:       Dimension of the intermediate linear layer.
        freeze_backbone:  If True, freeze all backbone parameters on init.

    Example:
        >>> model = EfficientNetDR(num_classes=5, pretrained=True)
        >>> x = torch.randn(2, 3, 380, 380)
        >>> logits = model(x)          # (2, 5)
        >>> probs   = model.predict(x) # (2, 5) — after softmax
    """

    MODEL_NAME = "efficientnet_b4"
    FEATURE_DIM = 1792   # EfficientNet-B4 GAP output dimension

    def __init__(
        self,
        num_classes: int = 5,
        pretrained: bool = True,
        dropout_backbone: float = 0.4,
        dropout_head: float = 0.3,
        hidden_dim: int = 512,
        freeze_backbone: bool = False,
    ) -> None:
        super().__init__()

        # ── Load pretrained EfficientNet-B4 backbone ───────────────────────
        # timm provides unified access to pretrained vision models.
        # num_classes=0 removes the original classification head,
        # giving us raw feature output after global average pooling.
        self.backbone = create_model(
            self.MODEL_NAME,
            pretrained=pretrained,
            num_classes=0,          # Remove original head
            global_pool="avg",      # Global average pooling built-in
            drop_rate=dropout_backbone,
        )

        # ── Custom classification head ──────────────────────────────────────
        self.classifier = nn.Sequential(
            nn.BatchNorm1d(self.FEATURE_DIM),
            nn.Dropout(p=dropout_backbone),
            nn.Linear(self.FEATURE_DIM, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_head),
            nn.Linear(hidden_dim, num_classes),
        )

        # ── Initialise head weights ─────────────────────────────────────────
        self._init_head_weights()

        # ── Optionally freeze backbone ──────────────────────────────────────
        if freeze_backbone:
            self.freeze_backbone()

    def _init_head_weights(self) -> None:
        """Initialise classification head with He/Kaiming initialisation."""
        for module in self.classifier.modules():
            if isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0.0)
            elif isinstance(module, nn.BatchNorm1d):
                nn.init.constant_(module.weight, 1.0)
                nn.init.constant_(module.bias, 0.0)

    def freeze_backbone(self) -> None:
        """
        Freeze all backbone parameters.

        Used during the warm-up phase to first train only the head,
        before fine-tuning the entire network.
        """
        for param in self.backbone.parameters():
            param.requires_grad = False

    def unfreeze_backbone(self) -> None:
        """Unfreeze all backbone parameters for full fine-tuning."""
        for param in self.backbone.parameters():
            param.requires_grad = True

    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extract feature vector from backbone (before classification head).

        Useful for ensemble feature combination or visualisation.

        Args:
            x: Input tensor of shape (B, C, H, W).

        Returns:
            Feature tensor of shape (B, FEATURE_DIM).
        """
        return self.backbone(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input tensor (B, 3, H, W). Expected size: (B, 3, 380, 380).

        Returns:
            Logits tensor (B, num_classes). Raw, unnormalised scores.
        """
        features = self.backbone(x)        # (B, 1792)
        logits   = self.classifier(features)  # (B, 5)
        return logits

    @torch.no_grad()
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """
        Inference-mode forward with softmax probabilities.

        Args:
            x: Input tensor (B, 3, H, W).

        Returns:
            Probability tensor (B, num_classes), sums to 1 per sample.
        """
        self.eval()
        logits = self.forward(x)
        return torch.softmax(logits, dim=1)

    def get_num_parameters(self) -> dict:
        """Return counts of total and trainable parameters."""
        total    = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total": total, "trainable": trainable}


# ── Factory function ─────────────────────────────────────────────────────────

def build_efficientnet(config: dict) -> EfficientNetDR:
    """
    Build EfficientNetDR from a config dictionary.

    Args:
        config: The 'model' sub-dict from training_config.yaml.

    Returns:
        Configured EfficientNetDR instance.
    """
    return EfficientNetDR(
        num_classes=config.get("num_classes", 5),
        pretrained=config.get("pretrained", True),
        dropout_backbone=config.get("dropout_backbone", 0.4),
        dropout_head=config.get("dropout_head", 0.3),
        hidden_dim=config.get("hidden_dim", 512),
    )

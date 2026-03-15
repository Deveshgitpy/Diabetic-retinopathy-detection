"""
models/densenet_model.py
=========================
DenseNet121 with a custom DR grading head for the ensemble.

DenseNet121 uses dense connectivity (each layer connected to all subsequent
layers), enabling feature reuse and compact representations. It performs
particularly well on texture-heavy medical images because it can aggregate
multi-scale features from different network depths simultaneously.

Architecture:
    DenseNet121 backbone (pretrained on ImageNet)
    → Global Average Pooling  (1024-dim)
    → Dropout(p=0.4)
    → BatchNorm1d(1024)
    → Linear(1024 → 512) + ReLU
    → Dropout(p=0.3)
    → Linear(512 → 5)
"""

from __future__ import annotations

import torch
import torch.nn as nn
from timm import create_model


class DenseNet121DR(nn.Module):
    """
    DenseNet121 adapted for diabetic retinopathy severity grading.

    Args:
        num_classes:      Number of output classes (default: 5 for DR grading).
        pretrained:       Load ImageNet pretrained weights.
        dropout_backbone: Dropout probability after GAP.
        dropout_head:     Dropout probability in FC head.
        hidden_dim:       Hidden dimension of the intermediate FC layer.
        freeze_backbone:  Freeze backbone weights at init.

    Example:
        >>> model = DenseNet121DR(num_classes=5, pretrained=True)
        >>> logits = model(torch.randn(2, 3, 224, 224))  # (2, 5)
    """

    MODEL_NAME  = "densenet121"
    FEATURE_DIM = 1024   # DenseNet121 GAP output dimension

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

        # ── Load pretrained DenseNet121 backbone ───────────────────────────
        self.backbone = create_model(
            self.MODEL_NAME,
            pretrained=pretrained,
            num_classes=0,
            global_pool="avg",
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

        self._init_weights()

        if freeze_backbone:
            self.freeze_backbone()

    def _init_weights(self) -> None:
        for m in self.classifier.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1.0)
                nn.init.constant_(m.bias, 0.0)

    def freeze_backbone(self) -> None:
        """Freeze backbone parameters."""
        for param in self.backbone.parameters():
            param.requires_grad = False

    def unfreeze_backbone(self) -> None:
        """Unfreeze all backbone parameters for fine-tuning."""
        for param in self.backbone.parameters():
            param.requires_grad = True

    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        """Return backbone feature vector without classification head."""
        return self.backbone(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input tensor (B, 3, H, W).

        Returns:
            Logits (B, num_classes).
        """
        features = self.backbone(x)
        return self.classifier(features)

    @torch.no_grad()
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """Return class probabilities."""
        self.eval()
        return torch.softmax(self.forward(x), dim=1)

    def get_num_parameters(self) -> dict:
        total     = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total": total, "trainable": trainable}


# ── Factory function ─────────────────────────────────────────────────────────

def build_densenet121(config: dict) -> DenseNet121DR:
    """
    Build DenseNet121DR from config dict.

    Args:
        config: The 'model' sub-dict from training_config.yaml.

    Returns:
        Configured DenseNet121DR instance.
    """
    return DenseNet121DR(
        num_classes=config.get("num_classes", 5),
        pretrained=config.get("pretrained", True),
        dropout_backbone=config.get("dropout_backbone", 0.4),
        dropout_head=config.get("dropout_head", 0.3),
        hidden_dim=config.get("hidden_dim", 512),
    )

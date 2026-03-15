"""
models/resnet_model.py
=======================
ResNet50 with a custom DR grading head for the ensemble.

ResNet50 is included in the ensemble for its complementary feature
representations — residual connections model long-range dependencies
differently from EfficientNet's mobile inverted bottleneck blocks.

Architecture:
    ResNet50 backbone (pretrained on ImageNet)
    → Global Average Pooling  (2048-dim)
    → Dropout(p=0.4)
    → BatchNorm1d(2048)
    → Linear(2048 → 512) + ReLU
    → Dropout(p=0.3)
    → Linear(512 → 5)
"""

from __future__ import annotations

import torch
import torch.nn as nn
from timm import create_model


class ResNet50DR(nn.Module):
    """
    ResNet50 adapted for diabetic retinopathy severity grading.

    Args:
        num_classes:      Number of output DR severity classes (default: 5).
        pretrained:       Load ImageNet pretrained weights.
        dropout_backbone: Dropout probability after GAP.
        dropout_head:     Dropout probability in the fully-connected head.
        hidden_dim:       Hidden dimension of intermediate FC layer.
        freeze_backbone:  Freeze backbone weights at initialisation.

    Example:
        >>> model = ResNet50DR(num_classes=5, pretrained=True)
        >>> x = torch.randn(4, 3, 224, 224)
        >>> logits = model(x)      # (4, 5)
    """

    MODEL_NAME  = "resnet50"
    FEATURE_DIM = 2048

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

        # ── Load pretrained ResNet50 backbone ─────────────────────────────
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
        """Unfreeze all backbone parameters."""
        for param in self.backbone.parameters():
            param.requires_grad = True

    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        """Return backbone feature vector (2048-dim) without classification."""
        return self.backbone(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input tensor (B, 3, H, W). Recommended: (B, 3, 224, 224).

        Returns:
            Logits (B, num_classes).
        """
        features = self.backbone(x)
        return self.classifier(features)

    @torch.no_grad()
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """Return class probabilities (softmax over logits)."""
        self.eval()
        return torch.softmax(self.forward(x), dim=1)

    def get_num_parameters(self) -> dict:
        total     = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total": total, "trainable": trainable}


# ── Factory function ─────────────────────────────────────────────────────────

def build_resnet50(config: dict) -> ResNet50DR:
    """
    Build ResNet50DR from a config dictionary.

    Args:
        config: The 'model' sub-dict from training_config.yaml.

    Returns:
        Configured ResNet50DR instance.
    """
    return ResNet50DR(
        num_classes=config.get("num_classes", 5),
        pretrained=config.get("pretrained", True),
        dropout_backbone=config.get("dropout_backbone", 0.4),
        dropout_head=config.get("dropout_head", 0.3),
        hidden_dim=config.get("hidden_dim", 512),
    )

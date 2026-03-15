"""
ensemble/ensemble_inference.py
================================
Model ensemble for diabetic retinopathy detection using soft probability voting.

The ensemble combines predictions from three independently trained CNNs:
  1. EfficientNet-B4  (primary, weight=0.5)
  2. ResNet50         (weight=0.25)
  3. DenseNet121      (weight=0.25)

Expected improvement over single model: QWK ≈ +0.01–0.03

Soft voting formula:
    P_ensemble(k) = Σ_m w_m × P_m(k)  /  Σ_m w_m

where P_m(k) is model m's predicted probability for class k.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.densenet_model import DenseNet121DR
from models.efficientnet_model import EfficientNetDR
from models.resnet_model import ResNet50DR

logger = logging.getLogger(__name__)

# ── DR class mapping ──────────────────────────────────────────────────────────
DR_CLASS_NAMES = ["No DR", "Mild DR", "Moderate DR", "Severe DR", "Proliferative DR"]


# ── Model Loader ─────────────────────────────────────────────────────────────

def load_model_from_checkpoint(
    model: nn.Module,
    checkpoint_path: str,
    device: torch.device,
) -> nn.Module:
    """
    Load trained weights from a checkpoint file into a model.

    Args:
        model:            Instantiated model with correct architecture.
        checkpoint_path:  Path to .pth checkpoint file.
        device:           Device to map loaded tensors.

    Returns:
        Model with loaded weights, in eval mode.

    Raises:
        FileNotFoundError: If checkpoint file does not exist.
    """
    if not Path(checkpoint_path).exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    state = torch.load(checkpoint_path, map_location=device)

    # Handle checkpoint formats: raw state dict or wrapped dict
    if "model_state" in state:
        state_dict = state["model_state"]
    elif "state_dict" in state:
        state_dict = state["state_dict"]
    else:
        state_dict = state

    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    checkpoint_epoch = state.get("epoch", "?")
    checkpoint_qwk   = state.get("val_qwk", "?")
    logger.info(
        f"  Loaded {Path(checkpoint_path).name} "
        f"(epoch={checkpoint_epoch}, val_qwk={checkpoint_qwk})"
    )
    return model


# ── Ensemble Class ────────────────────────────────────────────────────────────

class DRModelEnsemble:
    """
    Soft-voting ensemble of EfficientNet-B4, ResNet50, and DenseNet121.

    Each model's predicted probabilities are weighted and averaged to produce
    the final ensemble prediction. This reduces variance and handles cases
    where individual models disagree on borderline DR grades.

    Args:
        efficientnet_ckpt: Path to EfficientNet-B4 checkpoint.
        resnet_ckpt:       Path to ResNet50 checkpoint.
        densenet_ckpt:     Path to DenseNet121 checkpoint.
        weights:           List of per-model weights [eff, res, den].
        device:            Compute device.
        num_classes:       Number of DR severity classes.

    Example:
        >>> ensemble = DRModelEnsemble(
        ...     efficientnet_ckpt="outputs/checkpoints/best_efficientnet.pth",
        ...     resnet_ckpt="outputs/checkpoints/best_resnet50.pth",
        ...     densenet_ckpt="outputs/checkpoints/best_densenet121.pth",
        ... )
        >>> probs = ensemble.predict_proba(image_tensor)  # (1, 5)
        >>> grade = probs.argmax(dim=1).item()             # 0-4
    """

    def __init__(
        self,
        efficientnet_ckpt: Optional[str] = None,
        resnet_ckpt: Optional[str] = None,
        densenet_ckpt: Optional[str] = None,
        weights: Optional[List[float]] = None,
        device: Optional[torch.device] = None,
        num_classes: int = 5,
        model_config: Optional[dict] = None,
    ) -> None:
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device      = device
        self.num_classes = num_classes
        self.models:   List[nn.Module] = []
        self.weights:  List[float]     = []
        self.model_names: List[str]    = []

        cfg = model_config or {}

        # ── Load models ───────────────────────────────────────────────────
        if efficientnet_ckpt is not None:
            logger.info("Loading EfficientNet-B4...")
            eff_model = EfficientNetDR(
                num_classes      = num_classes,
                pretrained       = False,       # Loading trained weights
                dropout_backbone = cfg.get("dropout_backbone", 0.4),
                dropout_head     = cfg.get("dropout_head", 0.3),
                hidden_dim       = cfg.get("hidden_dim", 512),
            )
            eff_model = load_model_from_checkpoint(eff_model, efficientnet_ckpt, device)
            self.models.append(eff_model)
            self.model_names.append("efficientnet_b4")

        if resnet_ckpt is not None:
            logger.info("Loading ResNet50...")
            res_model = ResNet50DR(
                num_classes      = num_classes,
                pretrained       = False,
                dropout_backbone = cfg.get("dropout_backbone", 0.4),
                dropout_head     = cfg.get("dropout_head", 0.3),
                hidden_dim       = cfg.get("hidden_dim", 512),
            )
            res_model = load_model_from_checkpoint(res_model, resnet_ckpt, device)
            self.models.append(res_model)
            self.model_names.append("resnet50")

        if densenet_ckpt is not None:
            logger.info("Loading DenseNet121...")
            den_model = DenseNet121DR(
                num_classes      = num_classes,
                pretrained       = False,
                dropout_backbone = cfg.get("dropout_backbone", 0.4),
                dropout_head     = cfg.get("dropout_head", 0.3),
                hidden_dim       = cfg.get("hidden_dim", 512),
            )
            den_model = load_model_from_checkpoint(den_model, densenet_ckpt, device)
            self.models.append(den_model)
            self.model_names.append("densenet121")

        if not self.models:
            raise ValueError("No model checkpoints provided.")

        # ── Set weights ───────────────────────────────────────────────────
        if weights is not None:
            if len(weights) != len(self.models):
                raise ValueError(
                    f"Weights length ({len(weights)}) must match "
                    f"number of loaded models ({len(self.models)})."
                )
            self.weights = [w / sum(weights) for w in weights]  # Normalise
        else:
            # Equal weighting if not specified
            n = len(self.models)
            self.weights = [1.0 / n] * n

        logger.info(
            f"Ensemble ready: {self.model_names} | "
            f"Weights: {[f'{w:.3f}' for w in self.weights]}"
        )

    @torch.no_grad()
    def predict_proba(
        self,
        image_tensor: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute soft-voted ensemble probability distribution.

        Args:
            image_tensor: Input tensor (B, C, H, W) on any device.

        Returns:
            Probability tensor (B, num_classes) — normalised, sums to 1.
        """
        image_tensor = image_tensor.to(self.device)
        batch_size   = image_tensor.shape[0]

        # Accumulate weighted probabilities
        ensemble_probs = torch.zeros(
            batch_size, self.num_classes, device=self.device
        )

        for model, weight in zip(self.models, self.weights):
            model.eval()
            logits = model(image_tensor)              # (B, num_classes)
            probs  = F.softmax(logits, dim=1)         # (B, num_classes)
            ensemble_probs += weight * probs

        # Probabilities already sum to 1 (weighted sum of probability distributions)
        return ensemble_probs

    @torch.no_grad()
    def predict(
        self,
        image_tensor: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Return predicted class and confidence for each image.

        Args:
            image_tensor: Input tensor (B, C, H, W).

        Returns:
            (predicted_classes, confidences)
              - predicted_classes: (B,) int64 tensor of DR grade indices.
              - confidences:       (B,) float tensor of max probability.
        """
        probs      = self.predict_proba(image_tensor)
        confidence, predicted = probs.max(dim=1)
        return predicted, confidence

    def predict_single(
        self,
        image_tensor: torch.Tensor,
    ) -> Dict:
        """
        Full prediction output for a single fundus image (for API use).

        Args:
            image_tensor: Tensor (1, C, H, W) or (C, H, W).

        Returns:
            Dict with:
              - 'predicted_class':  int DR grade (0–4)
              - 'predicted_label':  str class name
              - 'confidence':       float max probability
              - 'probabilities':    dict of class_name → probability
              - 'all_probs':        numpy array (num_classes,)
        """
        if image_tensor.dim() == 3:
            image_tensor = image_tensor.unsqueeze(0)

        probs = self.predict_proba(image_tensor)   # (1, 5)
        probs_np = probs.cpu().numpy()[0]           # (5,)

        predicted_class = int(probs_np.argmax())
        confidence      = float(probs_np.max())

        return {
            "predicted_class":  predicted_class,
            "predicted_label":  DR_CLASS_NAMES[predicted_class],
            "confidence":       confidence,
            "probabilities":    {
                name: float(prob)
                for name, prob in zip(DR_CLASS_NAMES, probs_np)
            },
            "all_probs": probs_np,
        }

    def individual_predictions(
        self,
        image_tensor: torch.Tensor,
    ) -> List[Dict]:
        """
        Return individual model predictions (useful for debugging ensemble).

        Args:
            image_tensor: Tensor (B, C, H, W).

        Returns:
            List of dicts, one per model, each with 'name' and 'probs'.
        """
        image_tensor = image_tensor.to(self.device)
        results = []

        with torch.no_grad():
            for model, name in zip(self.models, self.model_names):
                model.eval()
                logits = model(image_tensor)
                probs  = F.softmax(logits, dim=1).cpu().numpy()
                results.append({"name": name, "probs": probs})

        return results


# ── TTA Wrapper ───────────────────────────────────────────────────────────────

class TTAEnsemble:
    """
    Test-Time Augmentation (TTA) wrapper for any single model or ensemble.

    Applies multiple augmentations to each test image, averages predictions,
    and returns the consensus. TTA reduces variance from random preprocessing
    artifacts and typically improves QWK by 0.01–0.02.

    Augmentations applied:
      - Original image (no augmentation)
      - Horizontal flip
      - Small rotations (±10°, ±15°)
      - Brightness scaling (×0.9, ×1.1)

    Args:
        model:         A model with .predict_proba() method (single or ensemble).
        tta_config:    Dict with TTA settings from training_config.yaml.

    Example:
        >>> tta = TTAEnsemble(ensemble_model)
        >>> probs = tta.predict_proba(image_tensor)
    """

    def __init__(
        self,
        model,
        tta_config: Optional[dict] = None,
    ) -> None:
        self.model      = model
        self.tta_config = tta_config or {}

    def _get_augmented_inputs(
        self,
        image_tensor: torch.Tensor,
    ) -> List[torch.Tensor]:
        """
        Generate augmented versions of the input tensor.

        Args:
            image_tensor: Original tensor (B, C, H, W).

        Returns:
            List of augmented tensors, all shape (B, C, H, W).
        """
        augmented = [image_tensor]   # Always include original

        cfg = self.tta_config

        # ── Horizontal flip ───────────────────────────────────────────────
        if cfg.get("horizontal_flip", True):
            augmented.append(torch.flip(image_tensor, dims=[3]))

        # ── Rotations ─────────────────────────────────────────────────────
        rotations = cfg.get("rotations", [-15, -10, 10, 15])
        for angle in rotations:
            rotated = self._rotate_tensor(image_tensor, angle)
            augmented.append(rotated)

        # ── Brightness scaling ────────────────────────────────────────────
        brightness_factors = cfg.get("brightness_factors", [0.9, 1.1])
        for factor in brightness_factors:
            scaled = torch.clamp(image_tensor * factor, -3.0, 3.0)
            augmented.append(scaled)

        return augmented

    @staticmethod
    def _rotate_tensor(
        tensor: torch.Tensor,
        angle_degrees: float,
    ) -> torch.Tensor:
        """
        Rotate image tensor by angle_degrees using affine transformation.

        Args:
            tensor:        Image tensor (B, C, H, W).
            angle_degrees: Rotation angle in degrees.

        Returns:
            Rotated tensor (B, C, H, W).
        """
        import math
        angle_rad = math.radians(angle_degrees)
        cos_a = math.cos(angle_rad)
        sin_a = math.sin(angle_rad)

        # Build 2×3 rotation matrix
        theta = torch.tensor(
            [[cos_a, -sin_a, 0.0],
             [sin_a,  cos_a, 0.0]],
            dtype=tensor.dtype,
            device=tensor.device,
        ).unsqueeze(0).expand(tensor.shape[0], -1, -1)

        grid = F.affine_grid(theta, tensor.shape, align_corners=False)
        return F.grid_sample(tensor, grid, align_corners=False, padding_mode="zeros")

    @torch.no_grad()
    def predict_proba(
        self,
        image_tensor: torch.Tensor,
    ) -> torch.Tensor:
        """
        Predict with TTA: average probabilities over all augmentations.

        Args:
            image_tensor: Input tensor (B, C, H, W).

        Returns:
            Averaged probability tensor (B, num_classes).
        """
        augmented_inputs = self._get_augmented_inputs(image_tensor)
        all_probs = []

        for aug_tensor in augmented_inputs:
            probs = self.model.predict_proba(aug_tensor)
            all_probs.append(probs)

        # Stack and average: (n_tta, B, C) → (B, C)
        stacked = torch.stack(all_probs, dim=0)   # (n_tta, B, C)
        return stacked.mean(dim=0)                 # (B, C)


# ── Factory function ─────────────────────────────────────────────────────────

def build_ensemble_from_config(
    config: dict,
    device: Optional[torch.device] = None,
) -> DRModelEnsemble:
    """
    Build a DRModelEnsemble from the 'ensemble' section of training_config.yaml.

    Args:
        config: Full training config dict.
        device: Device to load models on.

    Returns:
        Configured DRModelEnsemble.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ensemble_cfg = config.get("ensemble", {})
    model_cfgs   = ensemble_cfg.get("models", [])

    checkpoints = {"efficientnet": None, "resnet50": None, "densenet121": None}
    weights     = {"efficientnet": 0.5,  "resnet50": 0.25, "densenet121": 0.25}

    for m in model_cfgs:
        name = m.get("name", "")
        ckpt = m.get("checkpoint")
        w    = m.get("weight", 1.0 / len(model_cfgs))

        if "efficientnet" in name:
            checkpoints["efficientnet"] = ckpt
            weights["efficientnet"]     = w
        elif "resnet" in name:
            checkpoints["resnet50"] = ckpt
            weights["resnet50"]     = w
        elif "densenet" in name:
            checkpoints["densenet121"] = ckpt
            weights["densenet121"]     = w

    eff_ckpt = checkpoints["efficientnet"]
    res_ckpt = checkpoints["resnet50"]
    den_ckpt = checkpoints["densenet121"]

    # Only load models that have checkpoints
    weight_list = []
    if eff_ckpt:
        weight_list.append(weights["efficientnet"])
    if res_ckpt:
        weight_list.append(weights["resnet50"])
    if den_ckpt:
        weight_list.append(weights["densenet121"])

    return DRModelEnsemble(
        efficientnet_ckpt = eff_ckpt,
        resnet_ckpt       = res_ckpt,
        densenet_ckpt     = den_ckpt,
        weights           = weight_list,
        device            = device,
        model_config      = config.get("model", {}),
    )

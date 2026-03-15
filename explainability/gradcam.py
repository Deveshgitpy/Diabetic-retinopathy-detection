"""
explainability/gradcam.py
==========================
Gradient-weighted Class Activation Mapping (Grad-CAM) for visual explanation
of DR grading predictions on retinal fundus images.

Grad-CAM highlights the regions of a fundus image that most strongly
activated the network for a given prediction class. In the context of DR:
  - Grade 0 (No DR):        Uniform activation, no focal pathology
  - Grade 1–2 (Mild/Mod):   Activation at microaneurysm / haemorrhage sites
  - Grade 3–4 (Severe/Prol):Diffuse activation at neovascularisation regions

Reference:
    Selvaraju et al. (2017). Grad-CAM: Visual Explanations from Deep Networks
    via Gradient-based Localization. ICCV 2017.
    https://arxiv.org/abs/1610.02391
"""

from __future__ import annotations

import warnings
from typing import Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ── Grad-CAM Implementation ───────────────────────────────────────────────────

class GradCAM:
    """
    Grad-CAM: Gradient-weighted Class Activation Maps.

    Uses gradients flowing into the target convolutional layer to produce
    a coarse localisation map highlighting class-discriminative regions.

    How it works:
      1. Register forward hook to capture feature maps at target layer.
      2. Register backward hook to capture gradients of the target layer.
      3. Forward pass → get prediction.
      4. Zero gradients, backward pass for target class.
      5. Global-average-pool the gradients → neuron importance weights α.
      6. Weighted sum: heatmap = ReLU(Σ α_k × A_k)  (A_k = feature map k)
      7. Upsample heatmap to input image size.

    Args:
        model:        PyTorch model. Must be in eval mode.
        target_layer: The convolutional layer to hook into.
                      Typically the last conv block of the backbone.

    Example:
        >>> gradcam = GradCAM(model, target_layer=model.backbone.blocks[-1])
        >>> heatmap = gradcam.generate(image_tensor, target_class=2)
        >>> overlay = gradcam.overlay_heatmap(original_rgb_image, heatmap)
    """

    def __init__(
        self,
        model: nn.Module,
        target_layer: nn.Module,
    ) -> None:
        self.model        = model
        self.target_layer = target_layer

        # Storage for hooks
        self._feature_maps: Optional[torch.Tensor] = None
        self._gradients:    Optional[torch.Tensor] = None

        # Register hooks
        self._fwd_hook = target_layer.register_forward_hook(self._save_features)
        self._bwd_hook = target_layer.register_full_backward_hook(self._save_gradients)

    def _save_features(
        self,
        module: nn.Module,
        input: Tuple,
        output: torch.Tensor,
    ) -> None:
        """Forward hook: save feature map activations."""
        self._feature_maps = output.detach()

    def _save_gradients(
        self,
        module: nn.Module,
        grad_input: Tuple,
        grad_output: Tuple,
    ) -> None:
        """Backward hook: save gradients flowing through target layer."""
        self._gradients = grad_output[0].detach()

    def generate(
        self,
        image_tensor: torch.Tensor,
        target_class: Optional[int] = None,
        smooth: bool = True,
    ) -> np.ndarray:
        """
        Generate Grad-CAM heatmap for a single image.

        Args:
            image_tensor:  Preprocessed image tensor (1, C, H, W) on correct device.
            target_class:  Class index to explain. If None, uses predicted class.
            smooth:        Apply bilateral filter to smooth the heatmap.

        Returns:
            Heatmap as float32 numpy array in [0, 1], shape (H, W).
            H, W correspond to the original image_tensor spatial dimensions.
        """
        self.model.eval()

        # Ensure we have a batch dimension
        if image_tensor.dim() == 3:
            image_tensor = image_tensor.unsqueeze(0)

        image_tensor.requires_grad_(True)
        image_tensor = image_tensor.to(next(self.model.parameters()).device)

        # ── Forward pass ──────────────────────────────────────────────────
        self.model.zero_grad()
        logits = self.model(image_tensor)    # (1, num_classes)

        # Determine target class
        if target_class is None:
            target_class = int(logits.argmax(dim=1).item())

        # ── Backward pass for target class ────────────────────────────────
        # Create a one-hot-ish target that zeros out all other class scores
        score = logits[0, target_class]
        score.backward()

        # ── Compute Grad-CAM ──────────────────────────────────────────────
        if self._feature_maps is None or self._gradients is None:
            warnings.warn("Hooks did not fire. Check target_layer argument.")
            return np.zeros(
                (image_tensor.shape[2], image_tensor.shape[3]),
                dtype=np.float32
            )

        # Gradients: (1, C, h, w) → global average pool → (C,)
        # These are the neuron importance weights α_k
        alpha = self._gradients.mean(dim=(2, 3), keepdim=True)   # (1, C, 1, 1)

        # Weighted combination of forward activation maps
        weighted = (alpha * self._feature_maps).sum(dim=1, keepdim=True)  # (1, 1, h, w)

        # Apply ReLU to keep only positive influences
        cam = F.relu(weighted).squeeze().cpu().numpy()   # (h, w)

        # ── Normalise to [0, 1] ───────────────────────────────────────────
        cam_min, cam_max = cam.min(), cam.max()
        if cam_max - cam_min > 1e-8:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = np.zeros_like(cam)

        # ── Upsample to input resolution ─────────────────────────────────
        input_h = image_tensor.shape[2]
        input_w = image_tensor.shape[3]
        cam = cv2.resize(cam, (input_w, input_h), interpolation=cv2.INTER_LINEAR)

        # ── Optional smoothing ────────────────────────────────────────────
        if smooth:
            # Gaussian blur to smooth blocky heatmap edges
            cam = cv2.GaussianBlur(cam, (11, 11), 0)
            cam = np.clip(cam, 0.0, 1.0)

        return cam.astype(np.float32)

    def overlay_heatmap(
        self,
        original_image: np.ndarray,
        heatmap: np.ndarray,
        alpha: float = 0.4,
        colormap: int = cv2.COLORMAP_JET,
    ) -> np.ndarray:
        """
        Overlay Grad-CAM heatmap on the original fundus image.

        The heatmap is colourised using a jet colormap and blended with the
        original image. Red/yellow regions indicate the areas that most
        influenced the DR grade prediction.

        Args:
            original_image: RGB uint8 image (H, W, 3).
            heatmap:        Float32 array in [0, 1] (H, W).
            alpha:          Opacity of the heatmap overlay (0 = invisible, 1 = opaque).
            colormap:       OpenCV colormap code.

        Returns:
            Blended RGB uint8 image of shape (H, W, 3).
        """
        # Resize heatmap to match image if needed
        if heatmap.shape != original_image.shape[:2]:
            heatmap = cv2.resize(
                heatmap,
                (original_image.shape[1], original_image.shape[0]),
                interpolation=cv2.INTER_LINEAR,
            )

        # Convert float [0, 1] heatmap to uint8 [0, 255]
        heatmap_uint8 = (heatmap * 255).astype(np.uint8)

        # Apply colour map (jet: blue→green→red, red = most activated)
        heatmap_colored = cv2.applyColorMap(heatmap_uint8, colormap)
        heatmap_rgb     = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)

        # Blend original image and heatmap
        overlaid = cv2.addWeighted(
            original_image.astype(np.uint8), 1.0 - alpha,
            heatmap_rgb,                     alpha,
            0,
        )

        return overlaid.astype(np.uint8)

    def remove_hooks(self) -> None:
        """Remove forward and backward hooks to avoid memory leaks."""
        self._fwd_hook.remove()
        self._bwd_hook.remove()

    def __del__(self) -> None:
        """Ensure hooks are removed on garbage collection."""
        try:
            self.remove_hooks()
        except Exception:
            pass


# ── GradCAM++ (improved localisation) ────────────────────────────────────────

class GradCAMPlusPlus(GradCAM):
    """
    Grad-CAM++: Improved gradient weighting for better object localisation.

    Compared to standard Grad-CAM, Grad-CAM++ uses second-order derivatives
    to compute importance weights, providing better coverage of multiple
    discriminative regions (e.g., multiple haemorrhage sites in moderate DR).

    Reference:
        Chattopadhay et al. (2018). Grad-CAM++: Generalized gradient-based
        visual explanations. WACV 2018.
    """

    def generate(
        self,
        image_tensor: torch.Tensor,
        target_class: Optional[int] = None,
        smooth: bool = True,
    ) -> np.ndarray:
        """
        Generate Grad-CAM++ heatmap.

        Uses second-order gradient weighting for improved localisation.

        Args:
            image_tensor:  Preprocessed image tensor (1, C, H, W).
            target_class:  Class index. If None, uses predicted class.
            smooth:        Apply Gaussian smoothing to final heatmap.

        Returns:
            Heatmap float32 array in [0, 1] of shape (H, W).
        """
        self.model.eval()

        if image_tensor.dim() == 3:
            image_tensor = image_tensor.unsqueeze(0)
        image_tensor = image_tensor.to(next(self.model.parameters()).device)

        # Forward pass
        self.model.zero_grad()
        logits = self.model(image_tensor)

        if target_class is None:
            target_class = int(logits.argmax(dim=1).item())

        score = logits[0, target_class]
        score.backward()

        if self._feature_maps is None or self._gradients is None:
            return np.zeros(
                (image_tensor.shape[2], image_tensor.shape[3]),
                dtype=np.float32,
            )

        grads = self._gradients   # (1, C, h, w)
        acts  = self._feature_maps  # (1, C, h, w)

        # ── Grad-CAM++ weights ────────────────────────────────────────────
        # α = grad² / (2*grad² + Σ(acts * grad³) + ε)
        grads_sq   = grads ** 2
        grads_cube = grads ** 3
        denominator = 2.0 * grads_sq + (acts * grads_cube).sum(dim=(2, 3), keepdim=True)
        denominator = torch.where(denominator != 0, denominator, torch.ones_like(denominator))

        alpha_weights = grads_sq / (denominator + 1e-7)

        # Importance weights: sum over spatial dimensions of (α × ReLU(grad))
        importance = (alpha_weights * F.relu(grads)).sum(dim=(2, 3), keepdim=True)

        # Weighted feature maps
        cam = (importance * acts).sum(dim=1, keepdim=True)
        cam = F.relu(cam).squeeze().cpu().numpy()

        # Normalise
        if cam.max() - cam.min() > 1e-8:
            cam = (cam - cam.min()) / (cam.max() - cam.min())
        else:
            cam = np.zeros_like(cam)

        # Upsample
        cam = cv2.resize(
            cam,
            (image_tensor.shape[3], image_tensor.shape[2]),
            interpolation=cv2.INTER_LINEAR,
        )

        if smooth:
            cam = cv2.GaussianBlur(cam, (11, 11), 0)
            cam = np.clip(cam, 0.0, 1.0)

        return cam.astype(np.float32)


# ── Layer auto-detection ──────────────────────────────────────────────────────

def get_target_layer(model: nn.Module, model_name: str) -> nn.Module:
    """
    Automatically select the appropriate last convolutional layer for Grad-CAM.

    The last convolutional block produces the most semantically rich feature
    maps while retaining enough spatial resolution for meaningful localisation.

    Args:
        model:      The DR grading model.
        model_name: Architecture identifier string.

    Returns:
        The target convolutional layer module.
    """
    name_lower = model_name.lower()

    if "efficientnet" in name_lower:
        # EfficientNet-B4: last MBConv block
        return model.backbone.blocks[-1]

    elif "resnet" in name_lower:
        # ResNet50: last residual block of layer4
        return model.backbone.layer4[-1]

    elif "densenet" in name_lower:
        # DenseNet121: last dense block
        return model.backbone.features.denseblock4

    else:
        # Generic fallback: find last Conv2d layer
        last_conv = None
        for module in model.modules():
            if isinstance(module, nn.Conv2d):
                last_conv = module
        if last_conv is None:
            raise ValueError(f"No Conv2d layer found in model: {model_name}")
        return last_conv


# ── Batch Grad-CAM generation ─────────────────────────────────────────────────

def generate_gradcam_batch(
    model: nn.Module,
    image_tensors: torch.Tensor,
    target_layer: nn.Module,
    target_classes: Optional[list] = None,
    use_plusplus: bool = False,
) -> list:
    """
    Generate Grad-CAM heatmaps for a batch of images.

    Processes each image individually (Grad-CAM is not trivially batched
    due to the single-class backward pass).

    Args:
        model:          DR grading model.
        image_tensors:  Batch tensor (B, C, H, W).
        target_layer:   Target convolutional layer.
        target_classes: List of class indices for each image. None = predicted.
        use_plusplus:   Use Grad-CAM++ instead of standard Grad-CAM.

    Returns:
        List of heatmap arrays (H, W float32 in [0,1]), one per image.
    """
    CAMClass = GradCAMPlusPlus if use_plusplus else GradCAM
    gradcam = CAMClass(model, target_layer)

    heatmaps = []
    for i in range(image_tensors.shape[0]):
        img_tensor = image_tensors[i]   # (C, H, W)
        target_cls = target_classes[i] if target_classes is not None else None
        heatmap = gradcam.generate(img_tensor, target_class=target_cls)
        heatmaps.append(heatmap)

    gradcam.remove_hooks()
    return heatmaps

"""
preprocessing/fundus_preprocessing.py
======================================
Domain-specific preprocessing pipeline for retinal fundus photographs.

Pipeline steps:
    1. Circular crop  — isolate the retinal disc, remove black border artifacts
    2. Background removal — mask pixels outside the fundus circle
    3. Ben Graham enhancement — subtract blurred local average to normalise illumination
    4. CLAHE            — Contrast Limited Adaptive Histogram Equalization (per channel)
    5. Resize           — to model input size
    6. Normalise        — ImageNet mean/std for pretrained model compatibility

References:
    - Ben Graham (2015). Kaggle DR Detection competition notes.
    - Gargeya & Leng (2017). Automated identification of DR using DL. Ophthalmology.
"""

from __future__ import annotations

import cv2
import numpy as np
from typing import Optional, Tuple


# ── Constants ─────────────────────────────────────────────────────────────────
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)

DR_CLASS_NAMES = {
    0: "No DR",
    1: "Mild DR",
    2: "Moderate DR",
    3: "Severe DR",
    4: "Proliferative DR",
}


# ── Low-level Utilities ───────────────────────────────────────────────────────

def load_image(image_path: str) -> np.ndarray:
    """
    Load a fundus image from disk and convert from BGR → RGB.

    Args:
        image_path: Path to image file (.png / .jpg / .tiff).

    Returns:
        RGB numpy array of shape (H, W, 3), dtype=uint8.

    Raises:
        FileNotFoundError: If the image file does not exist.
        ValueError: If the file cannot be decoded as an image.
    """
    import os
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")

    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Cannot decode image: {image_path}")

    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def find_fundus_circle(
    image: np.ndarray,
    threshold: int = 15,
) -> Tuple[int, int, int]:
    """
    Detect the fundus disc boundary using thresholding on the green channel.

    The green channel is most discriminative for retinal structures.

    Args:
        image:     RGB image as numpy array.
        threshold: Minimum pixel intensity to be considered 'in' the fundus.

    Returns:
        Tuple (cx, cy, radius) — centre coordinates and radius of the detected circle.
    """
    # Use green channel (index 1) — best contrast for retinal structures
    gray = image[:, :, 1]

    # Threshold to create binary mask of the illuminated fundus disc
    _, mask = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)

    # Morphological closing: fill small holes in the mask
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    # Find the largest connected component (the retinal disc)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        # Fallback: use full image
        h, w = image.shape[:2]
        return w // 2, h // 2, min(w, h) // 2

    # Select the largest contour by area
    largest = max(contours, key=cv2.contourArea)
    (cx, cy), radius = cv2.minEnclosingCircle(largest)

    return int(cx), int(cy), int(radius)


def circular_crop(
    image: np.ndarray,
    padding: float = 0.0,
) -> np.ndarray:
    """
    Crop the image to a square bounding box around the detected fundus circle.

    This removes dark borders produced by fundus camera alignment — borders that
    would otherwise confuse the CNN with uninformative black regions.

    Args:
        image:   RGB image.
        padding: Extra fractional padding around the detected radius (0.0 = tight).

    Returns:
        Cropped square RGB image.
    """
    cx, cy, radius = find_fundus_circle(image)
    radius = int(radius * (1.0 + padding))

    h, w = image.shape[:2]
    x1 = max(0, cx - radius)
    y1 = max(0, cy - radius)
    x2 = min(w, cx + radius)
    y2 = min(h, cy + radius)

    cropped = image[y1:y2, x1:x2]
    return cropped


def remove_background(
    image: np.ndarray,
    threshold: int = 15,
    fill_value: int = 0,
) -> np.ndarray:
    """
    Zero-out pixels outside the detected fundus disc to create a clean mask.

    The fundus occupies a roughly circular region; non-retinal pixels (corners,
    camera artifacts) are set to black to reduce irrelevant signal for the CNN.

    Args:
        image:      RGB image.
        threshold:  Brightness threshold to detect retinal region.
        fill_value: Value to assign to masked-out pixels.

    Returns:
        RGB image with background pixels zeroed.
    """
    gray = image[:, :, 1]  # green channel
    _, mask = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)

    # Dilate mask slightly to include disc edges
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    mask = cv2.dilate(mask, kernel, iterations=1)

    result = image.copy()
    result[mask == 0] = fill_value
    return result


def ben_graham_enhancement(
    image: np.ndarray,
    sigma: int = 10,
    weight: float = 4.0,
    subtract_weight: float = 4.0,
    add_value: int = 128,
) -> np.ndarray:
    """
    Apply Ben Graham's retinal image enhancement.

    This technique subtracts a large-sigma Gaussian blur from the original,
    then adds a constant. The result reveals high-frequency local structures
    (microaneurysms, haemorrhages, exudates) by removing low-frequency
    illumination gradients caused by the curved retinal surface.

    Formula:  enhanced = weight * img − subtract_weight * blur(img, σ) + add_value

    Reference:
        Ben Graham, Kaggle DR competition 2015 winner notes.
        https://www.kaggle.com/c/diabetic-retinopathy-detection/discussion/15801

    Args:
        image:            RGB image, uint8.
        sigma:            Gaussian blur sigma (large value ≈ local illumination estimate).
        weight:           Weight on the original image.
        subtract_weight:  Weight on the blurred (illumination) image.
        add_value:        Constant offset to keep pixel values in [0, 255].

    Returns:
        Enhanced RGB image, uint8.
    """
    # Compute local average using large Gaussian blur
    blur_sigma = sigma * (image.shape[0] / 512)  # scale sigma with image size
    blurred = cv2.GaussianBlur(
        image,
        (0, 0),                    # kernel size auto-computed from sigma
        blur_sigma,
    )

    # Subtract local illumination estimate
    enhanced = cv2.addWeighted(
        image, weight,
        blurred, -subtract_weight,
        add_value,
    )

    return np.clip(enhanced, 0, 255).astype(np.uint8)


def apply_clahe(
    image: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: Tuple[int, int] = (8, 8),
) -> np.ndarray:
    """
    Apply CLAHE (Contrast Limited Adaptive Histogram Equalization) to each channel.

    CLAHE is critical for fundus images because:
    - The retinal surface is curved, creating uneven illumination.
    - Faint early-DR lesions (microaneurysms) have low contrast.
    - Standard histogram equalization would over-amplify noise.

    Process: Convert to LAB → apply CLAHE to L channel only → convert back.
    This preserves colour relationships while enhancing luminance contrast.

    Args:
        image:          RGB image, uint8.
        clip_limit:     Contrast limit — tiles with gradients above this are clipped.
        tile_grid_size: Divide image into grid for local histogram equalisation.

    Returns:
        CLAHE-enhanced RGB image, uint8.
    """
    # Convert RGB → LAB colour space
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)

    # Apply CLAHE to luminance channel only
    clahe = cv2.createCLAHE(
        clipLimit=clip_limit,
        tileGridSize=tile_grid_size,
    )
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])

    # Convert back to RGB
    enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    return enhanced


def resize_image(
    image: np.ndarray,
    target_size: int = 380,
    interpolation: int = cv2.INTER_LANCZOS4,
) -> np.ndarray:
    """
    Resize image to a square of target_size × target_size.

    LANCZOS4 interpolation is used — it produces sharper results than bilinear
    and is preferable for downsampling fundus images where fine details matter.

    Args:
        image:         RGB image.
        target_size:   Output side length in pixels.
        interpolation: OpenCV interpolation flag.

    Returns:
        Resized RGB image of shape (target_size, target_size, 3).
    """
    return cv2.resize(image, (target_size, target_size), interpolation=interpolation)


def normalize_image(
    image: np.ndarray,
    mean: Optional[np.ndarray] = None,
    std: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Normalise pixel values to zero-mean / unit-variance using ImageNet statistics.

    Using ImageNet statistics is standard practice when fine-tuning models
    pretrained on ImageNet, as it keeps the input distribution within the
    range the backbone was trained on.

    Args:
        image: RGB image as uint8 or float32 in [0, 255].
        mean:  Per-channel mean array (defaults to ImageNet mean).
        std:   Per-channel std array (defaults to ImageNet std).

    Returns:
        Normalised float32 array in approximately [-2.5, 2.5].
    """
    if mean is None:
        mean = IMAGENET_MEAN
    if std is None:
        std = IMAGENET_STD

    img_float = image.astype(np.float32) / 255.0
    return (img_float - mean) / std


# ── Main Preprocessing Pipeline ───────────────────────────────────────────────

class FundusPreprocessor:
    """
    Complete preprocessing pipeline for retinal fundus images.

    This class encapsulates all preprocessing steps into a single callable
    object that can be used consistently across training, validation,
    and deployment.

    Example usage:
        preprocessor = FundusPreprocessor(image_size=380, apply_clahe=True)
        tensor = preprocessor("path/to/fundus.jpg")
        # tensor.shape == (3, 380, 380)
    """

    def __init__(
        self,
        image_size: int = 380,
        apply_circular_crop: bool = True,
        apply_background_removal: bool = True,
        apply_ben_graham: bool = True,
        ben_graham_sigma: int = 10,
        apply_clahe: bool = True,
        clahe_clip_limit: float = 2.0,
        clahe_tile_grid_size: Tuple[int, int] = (8, 8),
        mean: Optional[np.ndarray] = None,
        std: Optional[np.ndarray] = None,
        return_tensor: bool = True,
    ) -> None:
        """
        Initialise the preprocessor.

        Args:
            image_size:               Target square size for resizing.
            apply_circular_crop:      Crop to retinal disc bounding box.
            apply_background_removal: Zero non-retinal background pixels.
            apply_ben_graham:         Ben Graham local illumination correction.
            ben_graham_sigma:         Gaussian sigma for Ben Graham enhancement.
            apply_clahe:              Apply CLAHE contrast enhancement.
            clahe_clip_limit:         CLAHE contrast clip limit.
            clahe_tile_grid_size:     CLAHE tile grid dimensions.
            mean:                     Normalisation mean (default: ImageNet).
            std:                      Normalisation std (default: ImageNet).
            return_tensor:            If True, return PyTorch tensor; else numpy array.
        """
        self.image_size = image_size
        self.apply_circular_crop = apply_circular_crop
        self.apply_background_removal = apply_background_removal
        self.apply_ben_graham = apply_ben_graham
        self.ben_graham_sigma = ben_graham_sigma
        self.apply_clahe_flag = apply_clahe
        self.clahe_clip_limit = clahe_clip_limit
        self.clahe_tile_grid_size = clahe_tile_grid_size
        self.mean = mean if mean is not None else IMAGENET_MEAN
        self.std = std if std is not None else IMAGENET_STD
        self.return_tensor = return_tensor

    def __call__(self, image_input) -> "torch.Tensor | np.ndarray":
        """
        Run the full preprocessing pipeline on an image.

        Args:
            image_input: Either a file path (str) or an RGB numpy array.

        Returns:
            Preprocessed image as PyTorch tensor (C, H, W) or numpy (H, W, C).
        """
        # Step 1: Load image
        if isinstance(image_input, str):
            image = load_image(image_input)
        elif isinstance(image_input, np.ndarray):
            image = image_input.copy()
        else:
            raise TypeError(f"Expected str or np.ndarray, got {type(image_input)}")

        # Step 2: Circular crop — remove black camera borders
        if self.apply_circular_crop:
            image = circular_crop(image, padding=0.02)

        # Step 3: Background removal — zero non-retinal pixels
        if self.apply_background_removal:
            image = remove_background(image)

        # Step 4: Ben Graham enhancement — remove low-frequency illumination gradient
        if self.apply_ben_graham:
            image = ben_graham_enhancement(image, sigma=self.ben_graham_sigma)

        # Step 5: CLAHE — local contrast enhancement
        if self.apply_clahe_flag:
            image = apply_clahe(
                image,
                clip_limit=self.clahe_clip_limit,
                tile_grid_size=self.clahe_tile_grid_size,
            )

        # Step 6: Resize to model input size
        image = resize_image(image, target_size=self.image_size)

        # Step 7: Normalise
        image_norm = normalize_image(image, mean=self.mean, std=self.std)

        # Step 8: Optionally convert to PyTorch tensor
        if self.return_tensor:
            import torch
            # Rearrange from (H, W, C) to (C, H, W) and convert to float tensor
            tensor = torch.from_numpy(image_norm.transpose(2, 0, 1)).float()
            return tensor

        return image_norm

    def preprocess_for_display(self, image_input) -> np.ndarray:
        """
        Run preprocessing but return uint8 RGB numpy array for visualisation.

        This is useful for Grad-CAM overlays and qualitative inspection.

        Args:
            image_input: File path or RGB numpy array.

        Returns:
            Preprocessed uint8 RGB image of shape (image_size, image_size, 3).
        """
        if isinstance(image_input, str):
            image = load_image(image_input)
        else:
            image = image_input.copy()

        if self.apply_circular_crop:
            image = circular_crop(image, padding=0.02)
        if self.apply_background_removal:
            image = remove_background(image)
        if self.apply_ben_graham:
            image = ben_graham_enhancement(image, sigma=self.ben_graham_sigma)
        if self.apply_clahe_flag:
            image = apply_clahe(image, self.clahe_clip_limit, self.clahe_tile_grid_size)

        image = resize_image(image, target_size=self.image_size)
        return image  # uint8, (H, W, 3), RGB


# ── Factory Function ─────────────────────────────────────────────────────────

def build_preprocessor(config: dict) -> FundusPreprocessor:
    """
    Build a FundusPreprocessor from a configuration dictionary.

    Args:
        config: Preprocessing sub-dict from training_config.yaml.

    Returns:
        Configured FundusPreprocessor instance.
    """
    return FundusPreprocessor(
        image_size=config.get("image_size", 380),
        apply_circular_crop=config.get("circular_crop", True),
        apply_ben_graham=config.get("apply_ben_graham", True),
        ben_graham_sigma=config.get("ben_graham_sigma", 10),
        apply_clahe=config.get("apply_clahe", True),
        clahe_clip_limit=config.get("clahe_clip_limit", 2.0),
        clahe_tile_grid_size=tuple(config.get("clahe_tile_grid_size", [8, 8])),
        mean=np.array(config.get("normalize_mean", IMAGENET_MEAN.tolist())),
        std=np.array(config.get("normalize_std", IMAGENET_STD.tolist())),
    )

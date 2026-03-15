"""
datasets/fundus_dataset.py
===========================
PyTorch Dataset classes and DataLoader factory functions for the
APTOS / Kaggle Diabetic Retinopathy fundus image datasets.

Key design decisions:
  - Albumentations for augmentation (faster than torchvision transforms on numpy)
  - Stratified train/validation split via sklearn to maintain class ratios
  - Weighted random sampling option to handle class imbalance during training
  - Separate augmentation pipelines for train vs val/test
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import albumentations as A
import cv2
import numpy as np
import pandas as pd
import torch
from albumentations.pytorch import ToTensorV2
from sklearn.model_selection import StratifiedKFold, train_test_split
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from preprocessing.fundus_preprocessing import (
    FundusPreprocessor,
    apply_clahe,
    ben_graham_enhancement,
    circular_crop,
    load_image,
    remove_background,
    resize_image,
)

# ── Class configuration ────────────────────────────────────────────────────────
DR_CLASSES = {
    0: "No DR",
    1: "Mild DR",
    2: "Moderate DR",
    3: "Severe DR",
    4: "Proliferative DR",
}
NUM_CLASSES = 5


# ── Augmentation Pipelines ───────────────────────────────────────────────────

def get_train_transforms(
    image_size: int = 380,
    mean: Tuple[float, ...] = (0.485, 0.456, 0.406),
    std: Tuple[float, ...] = (0.229, 0.224, 0.225),
) -> A.Compose:
    """
    Albumentations augmentation pipeline for training.

    Augmentations are carefully chosen for fundus images:
      - Full 360° rotation: retinal images have no canonical orientation.
      - Horizontal/vertical flips: valid — fundus is symmetric.
      - Brightness/contrast: camera settings vary across acquisition sites.
      - Gaussian noise: simulate sensor noise in low-light acquisitions.
      - Coarse dropout: simulate occluded regions / media opacity.

    Args:
        image_size: Target output size (square).
        mean:       ImageNet normalisation mean.
        std:        ImageNet normalisation std.

    Returns:
        Albumentations Compose pipeline.
    """
    return A.Compose([
        # ── Geometric augmentations ───────────────────────────────────────
        A.Resize(image_size, image_size),
        A.RandomRotate90(p=0.5),
        A.Rotate(limit=360, p=0.8, border_mode=cv2.BORDER_CONSTANT, value=0),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.ShiftScaleRotate(
            shift_limit=0.05,
            scale_limit=0.1,
            rotate_limit=15,
            border_mode=cv2.BORDER_CONSTANT,
            value=0,
            p=0.4,
        ),

        # ── Colour/photometric augmentations ─────────────────────────────
        A.RandomBrightnessContrast(
            brightness_limit=0.2,
            contrast_limit=0.2,
            p=0.6,
        ),
        A.HueSaturationValue(
            hue_shift_limit=10,
            sat_shift_limit=20,
            val_shift_limit=10,
            p=0.3,
        ),

        # ── Noise augmentations ──────────────────────────────────────────
        A.GaussNoise(var_limit=(10.0, 50.0), p=0.3),
        A.GaussianBlur(blur_limit=(3, 5), p=0.2),

        # ── Regularisation ───────────────────────────────────────────────
        # CoarseDropout simulates retinal artifacts and tests model robustness
        A.CoarseDropout(
            max_holes=8,
            max_height=20,
            max_width=20,
            fill_value=0,
            p=0.2,
        ),

        # ── Normalisation & tensor conversion ────────────────────────────
        A.Normalize(mean=mean, std=std),
        ToTensorV2(),
    ])


def get_val_transforms(
    image_size: int = 380,
    mean: Tuple[float, ...] = (0.485, 0.456, 0.406),
    std: Tuple[float, ...] = (0.229, 0.224, 0.225),
) -> A.Compose:
    """
    Minimal validation/test augmentation pipeline.

    Only resize and normalise — no random augmentation to ensure
    deterministic evaluation.

    Args:
        image_size: Target output size.
        mean:       ImageNet normalisation mean.
        std:        ImageNet normalisation std.

    Returns:
        Albumentations Compose pipeline.
    """
    return A.Compose([
        A.Resize(image_size, image_size),
        A.Normalize(mean=mean, std=std),
        ToTensorV2(),
    ])


# ── Dataset Class ─────────────────────────────────────────────────────────────

class FundusDataset(Dataset):
    """
    PyTorch Dataset for retinal fundus images with DR grading labels.

    Applies domain-specific preprocessing (CLAHE, Ben Graham, circular crop)
    before Albumentations augmentations, allowing the augmentation pipeline
    to work on already-enhanced images.

    Args:
        image_paths:  List of absolute paths to fundus image files.
        labels:       Optional list of integer DR grades (0–4).
                      If None, dataset returns images only (inference mode).
        transform:    Albumentations Compose pipeline.
        preprocessor: FundusPreprocessor for domain-specific steps.
                      If None, only Albumentations transforms are applied.
        cache_size:   Number of preprocessed images to cache in memory.
                      Set to 0 to disable caching (for large datasets).

    Example:
        >>> dataset = FundusDataset(paths, labels, transform=get_train_transforms())
        >>> img, label = dataset[0]
        >>> img.shape   # (3, 380, 380)
    """

    def __init__(
        self,
        image_paths: List[str],
        labels: Optional[List[int]] = None,
        transform: Optional[A.Compose] = None,
        preprocessor: Optional[FundusPreprocessor] = None,
        cache_size: int = 0,
    ) -> None:
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform
        self.preprocessor = preprocessor
        self.cache_size = cache_size
        self._cache: Dict[int, np.ndarray] = {}

        # Validate
        if labels is not None and len(image_paths) != len(labels):
            raise ValueError(
                f"Mismatch: {len(image_paths)} images vs {len(labels)} labels"
            )

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> Tuple:
        """
        Load and preprocess a single sample.

        Returns:
            If labels provided: (image_tensor, label_int)
            If no labels:       image_tensor
        """
        # ── Load raw image (with optional in-memory cache) ────────────────
        if idx in self._cache:
            image = self._cache[idx].copy()
        else:
            image = load_image(self.image_paths[idx])

            # Apply domain-specific preprocessing (before augmentation)
            if self.preprocessor is not None:
                image = self.preprocessor.preprocess_for_display(image)

            # Cache if within limit
            if self.cache_size > 0 and len(self._cache) < self.cache_size:
                self._cache[idx] = image.copy()

        # ── Apply Albumentations pipeline ─────────────────────────────────
        if self.transform is not None:
            augmented = self.transform(image=image)
            image = augmented["image"]           # Returns torch.Tensor (C, H, W)
        else:
            # Manual conversion to tensor if no transform provided
            image = torch.from_numpy(
                image.transpose(2, 0, 1).astype(np.float32) / 255.0
            )

        if self.labels is not None:
            label = torch.tensor(self.labels[idx], dtype=torch.long)
            return image, label

        return image

    def get_class_weights(self) -> torch.Tensor:
        """
        Compute inverse-frequency class weights to handle class imbalance.

        Returns:
            Tensor of shape (NUM_CLASSES,) with per-class weights.
        """
        if self.labels is None:
            raise ValueError("Cannot compute class weights without labels.")

        labels_array = np.array(self.labels)
        counts = np.bincount(labels_array, minlength=NUM_CLASSES).astype(float)
        weights = 1.0 / np.maximum(counts, 1.0)      # Inverse frequency
        weights = weights / weights.sum() * NUM_CLASSES  # Normalise
        return torch.tensor(weights, dtype=torch.float32)


# ── DataLoader Factory ────────────────────────────────────────────────────────

def build_dataframes(
    train_csv: str,
    image_dir: str,
    image_col: str = "id_code",
    label_col: str = "diagnosis",
    val_split: float = 0.2,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load CSV labels, build full image paths, and perform a stratified split.

    Stratified splitting ensures class distribution is preserved in both
    train and validation splits — critical given the severe class imbalance.

    Args:
        train_csv:  Path to CSV with image IDs and DR labels.
        image_dir:  Directory containing the training images.
        image_col:  Column name for image ID.
        label_col:  Column name for DR grade.
        val_split:  Fraction of data to use for validation.
        seed:       Random seed for reproducibility.

    Returns:
        (train_df, val_df) — DataFrames with 'path' and 'label' columns.
    """
    df = pd.read_csv(train_csv)

    # Build absolute image paths — try both .png and .jpg extensions
    def resolve_path(img_id: str) -> str:
        for ext in [".png", ".jpg", ".jpeg"]:
            p = os.path.join(image_dir, img_id + ext)
            if os.path.exists(p):
                return p
        return os.path.join(image_dir, img_id + ".png")  # Default

    df["path"] = df[image_col].apply(resolve_path)
    df["label"] = df[label_col].astype(int)

    train_df, val_df = train_test_split(
        df,
        test_size=val_split,
        stratify=df["label"],
        random_state=seed,
    )

    return train_df.reset_index(drop=True), val_df.reset_index(drop=True)


def build_dataloaders(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    config: dict,
    preprocessor: Optional[FundusPreprocessor] = None,
    use_weighted_sampler: bool = True,
) -> Tuple[DataLoader, DataLoader]:
    """
    Build training and validation DataLoaders.

    For training:
      - Augmented pipeline (rotation, flip, colour jitter, etc.)
      - Optional WeightedRandomSampler to oversample minority classes
    For validation:
      - Resize + normalise only for deterministic evaluation

    Args:
        train_df:             Training DataFrame with 'path' and 'label' columns.
        val_df:               Validation DataFrame.
        config:               Full training config dict.
        preprocessor:         FundusPreprocessor instance (optional).
        use_weighted_sampler: If True, use WeightedRandomSampler for training.

    Returns:
        (train_loader, val_loader)
    """
    prep_cfg = config.get("preprocessing", {})
    img_size = prep_cfg.get("image_size", 380)
    mean = tuple(prep_cfg.get("normalize_mean", [0.485, 0.456, 0.406]))
    std  = tuple(prep_cfg.get("normalize_std",  [0.229, 0.224, 0.225]))

    data_cfg = config.get("data", {})
    train_cfg = config.get("training", {})

    batch_size  = train_cfg.get("batch_size", 32)
    num_workers = data_cfg.get("num_workers", 4)
    pin_memory  = data_cfg.get("pin_memory", True)

    # ── Datasets ──────────────────────────────────────────────────────────
    train_dataset = FundusDataset(
        image_paths=train_df["path"].tolist(),
        labels=train_df["label"].tolist(),
        transform=get_train_transforms(img_size, mean, std),
        preprocessor=preprocessor,
    )
    val_dataset = FundusDataset(
        image_paths=val_df["path"].tolist(),
        labels=val_df["label"].tolist(),
        transform=get_val_transforms(img_size, mean, std),
        preprocessor=preprocessor,
    )

    # ── Weighted sampler for class imbalance ──────────────────────────────
    sampler = None
    if use_weighted_sampler:
        class_weights = train_dataset.get_class_weights()
        sample_weights = class_weights[train_df["label"].tolist()]
        sampler = WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(train_dataset),
            replacement=True,
        )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        sampler=sampler,
        shuffle=(sampler is None),  # Don't shuffle if using sampler
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True,             # Drop last incomplete batch
        persistent_workers=(num_workers > 0),
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size * 2,  # Can use larger batch for val (no gradient)
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=(num_workers > 0),
    )

    return train_loader, val_loader


def build_test_dataloader(
    test_csv: str,
    image_dir: str,
    config: dict,
    preprocessor: Optional[FundusPreprocessor] = None,
    image_col: str = "id_code",
) -> Tuple[DataLoader, List[str]]:
    """
    Build test DataLoader (no labels).

    Args:
        test_csv:   Path to test CSV (image IDs only).
        image_dir:  Directory with test images.
        config:     Full config dict.
        preprocessor: Preprocessing pipeline.
        image_col:  Column with image identifiers.

    Returns:
        (test_loader, image_ids)
    """
    df = pd.read_csv(test_csv)
    prep_cfg = config.get("preprocessing", {})
    img_size = prep_cfg.get("image_size", 380)
    mean = tuple(prep_cfg.get("normalize_mean", [0.485, 0.456, 0.406]))
    std  = tuple(prep_cfg.get("normalize_std",  [0.229, 0.224, 0.225]))

    def resolve_path(img_id: str) -> str:
        for ext in [".png", ".jpg", ".jpeg"]:
            p = os.path.join(image_dir, img_id + ext)
            if os.path.exists(p):
                return p
        return os.path.join(image_dir, img_id + ".png")

    image_paths = df[image_col].apply(resolve_path).tolist()
    image_ids   = df[image_col].tolist()

    test_dataset = FundusDataset(
        image_paths=image_paths,
        labels=None,
        transform=get_val_transforms(img_size, mean, std),
        preprocessor=preprocessor,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=config.get("training", {}).get("batch_size", 32) * 2,
        shuffle=False,
        num_workers=config.get("data", {}).get("num_workers", 4),
        pin_memory=True,
    )

    return test_loader, image_ids


def get_k_fold_splits(
    train_csv: str,
    image_dir: str,
    n_splits: int = 5,
    seed: int = 42,
    image_col: str = "id_code",
    label_col: str = "diagnosis",
) -> List[Tuple[pd.DataFrame, pd.DataFrame]]:
    """
    Generate stratified K-fold splits for cross-validation.

    Args:
        train_csv: Path to training CSV.
        image_dir: Image directory.
        n_splits:  Number of folds.
        seed:      Random seed.
        image_col: Image ID column name.
        label_col: Label column name.

    Returns:
        List of (train_df, val_df) tuples for each fold.
    """
    df = pd.read_csv(train_csv)

    def resolve_path(img_id: str) -> str:
        for ext in [".png", ".jpg", ".jpeg"]:
            p = os.path.join(image_dir, img_id + ext)
            if os.path.exists(p):
                return p
        return os.path.join(image_dir, img_id + ".png")

    df["path"]  = df[image_col].apply(resolve_path)
    df["label"] = df[label_col].astype(int)

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    splits = []
    for train_idx, val_idx in skf.split(df, df["label"]):
        splits.append((
            df.iloc[train_idx].reset_index(drop=True),
            df.iloc[val_idx].reset_index(drop=True),
        ))

    return splits

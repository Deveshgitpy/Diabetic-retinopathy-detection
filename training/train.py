"""
training/train.py
==================
Main training entry point for diabetic retinopathy detection models.

Usage:
    # Train EfficientNet-B4 (default)
    python training/train.py --config configs/training_config.yaml

    # Train specific architecture
    python training/train.py --config configs/training_config.yaml --model resnet50

    # Resume from checkpoint
    python training/train.py --config configs/training_config.yaml \
        --resume outputs/checkpoints/best_efficientnet.pth

    # Override config values
    python training/train.py --config configs/training_config.yaml \
        --batch_size 16 --epochs 30 --lr 5e-5
"""

from __future__ import annotations

import argparse
import logging
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

# Ensure project root is on path
sys.path.insert(0, str(Path(__file__).parent.parent))

from datasets.fundus_dataset import build_dataframes, build_dataloaders
from evaluation.metrics import (
    classification_report_str,
    compute_confusion_matrix,
    format_metrics_string,
)
from models.densenet_model import build_densenet121
from models.efficientnet_model import build_efficientnet
from models.resnet_model import build_resnet50
from preprocessing.fundus_preprocessing import build_preprocessor
from training.loss_functions import build_loss_function, compute_class_counts
from training.trainer import Trainer, build_optimizer, build_scheduler

# ── Logging setup ─────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger(__name__)


# ── Reproducibility ───────────────────────────────────────────────────────────

def set_seed(seed: int) -> None:
    """
    Set all random seeds for reproducibility.

    Sets seeds for Python's random module, NumPy, PyTorch (CPU and GPU).
    Also configures CuDNN for deterministic mode (slight performance cost).

    Args:
        seed: Integer seed value.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # CuDNN determinism — trades some performance for reproducibility
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False
    os.environ["PYTHONHASHSEED"] = str(seed)
    logger.info(f"Random seed set to {seed}")


# ── Device setup ─────────────────────────────────────────────────────────────

def get_device(config: dict) -> torch.device:
    """
    Resolve the compute device from config or environment.

    Priority: 'cuda' > 'mps' (Apple Silicon) > 'cpu'.
    'auto' in config triggers automatic detection.

    Args:
        config: Full training config dict.

    Returns:
        torch.device object.
    """
    hw_cfg = config.get("hardware", {})
    device_str = hw_cfg.get("device", "auto")

    if device_str == "auto":
        if torch.cuda.is_available():
            device_str = "cuda"
        elif torch.backends.mps.is_available():
            device_str = "mps"
        else:
            device_str = "cpu"

    device = torch.device(device_str)
    logger.info(f"Using device: {device}")

    if device.type == "cuda":
        gpu_name = torch.cuda.get_device_name(0)
        logger.info(f"GPU: {gpu_name}")
        if hw_cfg.get("benchmark", True):
            torch.backends.cudnn.benchmark = True  # Fastest cudnn for fixed input sizes

    return device


# ── Model builder ─────────────────────────────────────────────────────────────

def build_model(
    model_name: str,
    config: dict,
    device: torch.device,
) -> torch.nn.Module:
    """
    Instantiate and return the specified model architecture.

    Args:
        model_name: One of 'efficientnet', 'resnet50', 'densenet121'.
        config:     Full training config dict.
        device:     Target device.

    Returns:
        Model on the specified device.
    """
    model_cfg = config.get("model", {})

    builders = {
        "efficientnet":    build_efficientnet,
        "efficientnet_b4": build_efficientnet,
        "resnet50":        build_resnet50,
        "resnet":          build_resnet50,
        "densenet121":     build_densenet121,
        "densenet":        build_densenet121,
    }

    if model_name not in builders:
        raise ValueError(
            f"Unknown model: '{model_name}'. "
            f"Available: {list(builders.keys())}"
        )

    model = builders[model_name](model_cfg).to(device)
    params = model.get_num_parameters()
    logger.info(
        f"Model: {model_name} | "
        f"Total params: {params['total']:,} | "
        f"Trainable: {params['trainable']:,}"
    )

    return model


# ── CLI argument parser ───────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    """Parse command-line arguments with config file as base."""
    parser = argparse.ArgumentParser(
        description="Train DR detection model",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/training_config.yaml",
        help="Path to YAML config file.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Model architecture (overrides config). Options: efficientnet, resnet50, densenet121.",
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default=None,
        help="Root data directory (overrides config).",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Output directory for checkpoints and logs.",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=None,
        help="Training batch size (overrides config).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Number of training epochs (overrides config).",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=None,
        help="Initial learning rate (overrides config).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed (overrides config).",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to checkpoint to resume training from.",
    )
    parser.add_argument(
        "--no_amp",
        action="store_true",
        help="Disable AMP mixed precision training.",
    )
    return parser.parse_args()


# ── Config loader ─────────────────────────────────────────────────────────────

def load_config(config_path: str) -> dict:
    """Load YAML config file into a dictionary."""
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    return config


def apply_overrides(config: dict, args: argparse.Namespace) -> dict:
    """
    Apply CLI argument overrides to the config dict.

    CLI flags always take priority over YAML config values.

    Args:
        config: Base config from YAML.
        args:   Parsed CLI arguments.

    Returns:
        Updated config dict.
    """
    if args.model is not None:
        config.setdefault("model", {})["architecture"] = args.model
    if args.data_dir is not None:
        config.setdefault("data", {})["data_dir"] = args.data_dir
        config["data"]["image_dir"] = os.path.join(args.data_dir, "train_images")
        config["data"]["train_csv"] = os.path.join(args.data_dir, "train.csv")
    if args.output_dir is not None:
        config.setdefault("experiment", {})["output_dir"] = args.output_dir
    if args.batch_size is not None:
        config.setdefault("training", {})["batch_size"] = args.batch_size
    if args.epochs is not None:
        config.setdefault("training", {})["epochs"] = args.epochs
    if args.lr is not None:
        config.setdefault("optimizer", {})["lr"] = args.lr
    if args.seed is not None:
        config.setdefault("experiment", {})["seed"] = args.seed
    if args.no_amp:
        config.setdefault("training", {})["mixed_precision"] = False

    return config


# ── Main training function ────────────────────────────────────────────────────

def train(config: dict, model_name: str, resume: str = None) -> None:
    """
    Full training pipeline:
      1. Seed
      2. Device
      3. Preprocessor
      4. DataLoaders
      5. Model
      6. Loss, Optimizer, Scheduler
      7. Trainer.fit()
      8. Final evaluation on validation set

    Args:
        config:     Full training config dict.
        model_name: Architecture name.
        resume:     Optional checkpoint path to resume from.
    """
    # ── Reproducibility ───────────────────────────────────────────────────
    seed = config.get("experiment", {}).get("seed", 42)
    set_seed(seed)

    # ── Device ────────────────────────────────────────────────────────────
    device = get_device(config)

    # ── Preprocessing pipeline ────────────────────────────────────────────
    preprocessor = build_preprocessor(config.get("preprocessing", {}))

    # ── Build DataFrames with stratified split ────────────────────────────
    data_cfg   = config.get("data", {})
    train_df, val_df = build_dataframes(
        train_csv = data_cfg.get("train_csv", "data/aptos2019/train.csv"),
        image_dir = data_cfg.get("image_dir", "data/aptos2019/train_images"),
        image_col = data_cfg.get("image_col", "id_code"),
        label_col = data_cfg.get("label_col", "diagnosis"),
        val_split = data_cfg.get("val_split", 0.2),
        seed      = seed,
    )

    logger.info(
        f"Dataset splits — Train: {len(train_df)}, Val: {len(val_df)}"
    )

    # ── DataLoaders ───────────────────────────────────────────────────────
    train_loader, val_loader = build_dataloaders(
        train_df     = train_df,
        val_df       = val_df,
        config       = config,
        preprocessor = preprocessor,
        use_weighted_sampler = True,
    )

    # ── Model ────────────────────────────────────────────────────────────
    model = build_model(model_name, config, device)

    # ── Loss function ─────────────────────────────────────────────────────
    class_counts = compute_class_counts(train_df["label"].tolist())
    loss_fn = build_loss_function(
        config       = config.get("loss", {}),
        class_counts = class_counts,
        device       = str(device),
    )
    logger.info(f"Loss: {config.get('loss', {}).get('name', 'weighted_cross_entropy')}")
    logger.info(f"Class counts: {class_counts.tolist()}")

    # ── Optimizer ─────────────────────────────────────────────────────────
    optimizer = build_optimizer(model, config)

    # ── Scheduler ─────────────────────────────────────────────────────────
    scheduler = build_scheduler(optimizer, config)

    # ── Trainer ───────────────────────────────────────────────────────────
    output_dir = config.get("experiment", {}).get("output_dir", "outputs/")
    trainer = Trainer(
        model       = model,
        optimizer   = optimizer,
        scheduler   = scheduler,
        loss_fn     = loss_fn,
        device      = device,
        config      = config,
        output_dir  = output_dir,
        model_name  = model_name,
    )

    # ── Add file handler to logger ────────────────────────────────────────
    log_path = Path(output_dir) / "logs" / f"train_{model_name}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    file_handler = logging.FileHandler(log_path)
    file_handler.setFormatter(logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(message)s"
    ))
    logging.getLogger().addHandler(file_handler)

    # ── Train ─────────────────────────────────────────────────────────────
    epochs = config.get("training", {}).get("epochs", 50)
    history = trainer.fit(
        train_loader = train_loader,
        val_loader   = val_loader,
        epochs       = epochs,
        resume_from  = resume,
    )

    # ── Final evaluation on validation set ───────────────────────────────
    logger.info("\n" + "="*60)
    logger.info("FINAL VALIDATION EVALUATION")
    logger.info("="*60)

    # Load best checkpoint for final eval
    best_ckpt = Path(output_dir) / "checkpoints" / f"best_{model_name}.pth"
    if best_ckpt.exists():
        state = torch.load(best_ckpt, map_location=device)
        model.load_state_dict(state["model_state"])
        logger.info(f"Loaded best checkpoint: {best_ckpt}")

    val_metrics = trainer._validate_one_epoch(val_loader)
    logger.info(f"Best model — {format_metrics_string(val_metrics)}")

    # Collect predictions for detailed report
    from evaluation.metrics import MetricTracker
    model.eval()
    final_tracker = MetricTracker()
    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            labels = labels.to(device)
            logits = model(images)
            final_tracker.update(logits, labels)

    y_true, y_pred, _ = final_tracker.get_predictions()
    logger.info("\nPer-class Classification Report:\n")
    logger.info(classification_report_str(y_true, y_pred))

    cm = compute_confusion_matrix(y_true, y_pred, normalise=True)
    logger.info("\nNormalised Confusion Matrix (rows=true, cols=pred):")
    logger.info("\n" + str(np.round(cm, 3)))

    logger.info("="*60)
    logger.info(f"Training complete. Best QWK: {trainer.best_qwk:.4f}")
    logger.info(f"Checkpoints saved to: {Path(output_dir) / 'checkpoints'}")


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    args   = parse_args()
    config = load_config(args.config)
    config = apply_overrides(config, args)

    model_name = (
        args.model
        or config.get("model", {}).get("architecture", "efficientnet_b4")
    )

    logger.info("=" * 60)
    logger.info("Diabetic Retinopathy Detection — Training")
    logger.info(f"Config: {args.config}")
    logger.info(f"Model:  {model_name}")
    logger.info("=" * 60)

    train(config, model_name, resume=args.resume)

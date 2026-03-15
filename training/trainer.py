"""
training/trainer.py
====================
Training loop engine for diabetic retinopathy detection models.

Features:
  - AMP (Automatic Mixed Precision) for faster GPU training
  - Gradient clipping for training stability
  - Early stopping on QWK plateau
  - Best-model checkpointing
  - TensorBoard logging
  - Backbone freeze / unfreeze schedule
  - Comprehensive per-epoch metric logging
"""

from __future__ import annotations

import os
import time
import logging
from pathlib import Path
from typing import Dict, Optional

import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.optim import Optimizer
from torch.optim.lr_scheduler import _LRScheduler
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from evaluation.metrics import MetricTracker, format_metrics_string

logger = logging.getLogger(__name__)


class EarlyStopping:
    """
    Monitor a validation metric and trigger early stopping.

    Stops training when the metric does not improve by min_delta
    for 'patience' consecutive epochs.

    Args:
        patience:   Number of epochs without improvement before stopping.
        mode:       'max' for metrics like QWK (higher = better),
                    'min' for losses (lower = better).
        min_delta:  Minimum change to qualify as improvement.
    """

    def __init__(
        self,
        patience: int = 7,
        mode: str = "max",
        min_delta: float = 1e-4,
    ) -> None:
        self.patience   = patience
        self.mode       = mode
        self.min_delta  = min_delta
        self.best_value = float("-inf") if mode == "max" else float("inf")
        self.counter    = 0
        self.should_stop = False

    def __call__(self, value: float) -> bool:
        """
        Update tracker with new metric value.

        Returns:
            True if training should stop, False otherwise.
        """
        improved = (
            (self.mode == "max" and value > self.best_value + self.min_delta) or
            (self.mode == "min" and value < self.best_value - self.min_delta)
        )

        if improved:
            self.best_value = value
            self.counter    = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
                logger.info(
                    f"Early stopping triggered after {self.patience} epochs "
                    f"without improvement. Best: {self.best_value:.4f}"
                )

        return self.should_stop


class Trainer:
    """
    Encapsulates the complete train/validate loop for DR grading models.

    Handles:
      - Forward + backward pass with AMP
      - Gradient accumulation (for simulating larger batch sizes on small GPUs)
      - Backbone schedule (freeze for warm-up, then unfreeze for fine-tuning)
      - QWK-based checkpointing
      - TensorBoard + console logging

    Args:
        model:          PyTorch model to train.
        optimizer:      Configured optimiser.
        scheduler:      LR scheduler (stepped per epoch).
        loss_fn:        Loss function module.
        device:         Training device ('cuda', 'mps', 'cpu').
        config:         Full training config dict.
        output_dir:     Directory for checkpoints and logs.
        model_name:     Identifier string for checkpoint filenames.

    Example:
        >>> trainer = Trainer(model, optimizer, scheduler, loss_fn, device, config)
        >>> history  = trainer.fit(train_loader, val_loader, epochs=50)
    """

    def __init__(
        self,
        model: nn.Module,
        optimizer: Optimizer,
        scheduler: _LRScheduler,
        loss_fn: nn.Module,
        device: torch.device,
        config: dict,
        output_dir: str = "outputs/",
        model_name: str = "model",
    ) -> None:
        self.model      = model
        self.optimizer  = optimizer
        self.scheduler  = scheduler
        self.loss_fn    = loss_fn
        self.device     = device
        self.config     = config
        self.model_name = model_name

        # ── Directories ───────────────────────────────────────────────────
        self.checkpoint_dir = Path(output_dir) / "checkpoints"
        self.log_dir        = Path(output_dir) / "logs"
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)

        # ── Config parameters ─────────────────────────────────────────────
        train_cfg = config.get("training", {})
        self.accum_steps       = train_cfg.get("accumulation_steps", 1)
        self.clip_grad_norm    = train_cfg.get("clip_grad_norm", 1.0)
        self.use_amp           = train_cfg.get("mixed_precision", True) and device.type == "cuda"
        self.freeze_epochs     = config.get("model", {}).get("freeze_backbone_epochs", 5)

        es_cfg = config.get("early_stopping", {})
        self.early_stopping = EarlyStopping(
            patience=es_cfg.get("patience", 7),
            mode=es_cfg.get("mode", "max"),
            min_delta=es_cfg.get("min_delta", 1e-4),
        )

        # ── AMP scaler ────────────────────────────────────────────────────
        self.scaler = GradScaler(enabled=self.use_amp)

        # ── TensorBoard ───────────────────────────────────────────────────
        self.writer = SummaryWriter(log_dir=str(self.log_dir / model_name))

        # ── State ─────────────────────────────────────────────────────────
        self.best_qwk   = float("-inf")
        self.history: Dict[str, list] = {
            "train_loss": [], "val_loss": [],
            "train_qwk":  [], "val_qwk": [],
            "train_acc":  [], "val_acc": [],
            "lr": [],
        }

    # ── Training / Validation Steps ───────────────────────────────────────────

    def _train_one_epoch(
        self,
        loader: DataLoader,
        epoch: int,
    ) -> Dict[str, float]:
        """
        Run one training epoch.

        Uses AMP (if enabled) and gradient accumulation to compute gradients
        over multiple mini-batches before updating weights — effectively
        simulating a larger logical batch size.

        Args:
            loader: Training DataLoader.
            epoch:  Current epoch number (1-indexed) for logging.

        Returns:
            Dict of training metrics for this epoch.
        """
        self.model.train()
        tracker = MetricTracker()

        self.optimizer.zero_grad()
        n_batches  = len(loader)
        batch_loss = 0.0

        for batch_idx, (images, labels) in enumerate(loader):
            images = images.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)

            # ── Forward pass (with AMP context) ──────────────────────────
            with autocast(enabled=self.use_amp):
                logits = self.model(images)
                loss   = self.loss_fn(logits, labels)
                loss   = loss / self.accum_steps   # Scale for accumulation

            # ── Backward pass ─────────────────────────────────────────────
            self.scaler.scale(loss).backward()

            if (batch_idx + 1) % self.accum_steps == 0 or (batch_idx + 1) == n_batches:
                # Unscale before gradient clipping
                self.scaler.unscale_(self.optimizer)
                nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.clip_grad_norm,
                )
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad()

            batch_loss += loss.item() * self.accum_steps
            tracker.update(logits.detach(), labels, loss.item() * self.accum_steps)

        metrics = tracker.compute()
        metrics["loss"] = batch_loss / n_batches
        return metrics

    @torch.no_grad()
    def _validate_one_epoch(self, loader: DataLoader) -> Dict[str, float]:
        """
        Run validation on the entire validation set.

        Args:
            loader: Validation DataLoader.

        Returns:
            Dict of validation metrics.
        """
        self.model.eval()
        tracker   = MetricTracker()
        total_loss = 0.0

        for images, labels in loader:
            images = images.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)

            with autocast(enabled=self.use_amp):
                logits = self.model(images)
                loss   = self.loss_fn(logits, labels)

            total_loss += loss.item()
            tracker.update(logits, labels)

        metrics = tracker.compute()
        metrics["loss"] = total_loss / len(loader)
        return metrics

    # ── Main Fit Loop ─────────────────────────────────────────────────────────

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        epochs: int = 50,
        resume_from: Optional[str] = None,
    ) -> Dict[str, list]:
        """
        Train the model for up to 'epochs' epochs.

        Training strategy:
          Phase 1 (epochs 1 – freeze_backbone_epochs):
            Backbone is frozen; only the classification head is trained.
            This prevents destroying pretrained weights before the head
            has learned to produce meaningful gradients.
          Phase 2 (epochs > freeze_backbone_epochs):
            Full network fine-tuning with a lower backbone LR.

        Args:
            train_loader: Training DataLoader.
            val_loader:   Validation DataLoader.
            epochs:       Maximum number of training epochs.
            resume_from:  Optional checkpoint path to resume training.

        Returns:
            History dict with per-epoch metrics.
        """
        start_epoch = 1

        if resume_from is not None:
            start_epoch = self._load_checkpoint(resume_from) + 1
            logger.info(f"Resuming from epoch {start_epoch}")

        logger.info(
            f"Starting training: {epochs} epochs, "
            f"device={self.device}, AMP={self.use_amp}"
        )

        for epoch in range(start_epoch, epochs + 1):
            epoch_start = time.time()

            # ── Phase management ──────────────────────────────────────────
            self._manage_backbone_phase(epoch)

            # ── Train ─────────────────────────────────────────────────────
            train_metrics = self._train_one_epoch(train_loader, epoch)

            # ── Validate ─────────────────────────────────────────────────
            val_metrics = self._validate_one_epoch(val_loader)

            # ── LR scheduler step ─────────────────────────────────────────
            current_lr = self.optimizer.param_groups[0]["lr"]
            self.scheduler.step()

            elapsed = time.time() - epoch_start

            # ── Logging ───────────────────────────────────────────────────
            self._log_epoch(epoch, train_metrics, val_metrics, current_lr, elapsed)

            # ── Update history ────────────────────────────────────────────
            self.history["train_loss"].append(train_metrics.get("loss", 0))
            self.history["val_loss"].append(val_metrics.get("loss", 0))
            self.history["train_qwk"].append(train_metrics.get("qwk", 0))
            self.history["val_qwk"].append(val_metrics.get("qwk", 0))
            self.history["train_acc"].append(train_metrics.get("accuracy", 0))
            self.history["val_acc"].append(val_metrics.get("accuracy", 0))
            self.history["lr"].append(current_lr)

            # ── Checkpointing ─────────────────────────────────────────────
            val_qwk = val_metrics.get("qwk", 0)
            if val_qwk > self.best_qwk:
                self.best_qwk = val_qwk
                self._save_checkpoint(epoch, val_qwk, is_best=True)
                logger.info(f"  ✓ New best QWK: {val_qwk:.4f} — saved checkpoint")

            # Save periodic checkpoint every 10 epochs
            if epoch % 10 == 0:
                self._save_checkpoint(epoch, val_qwk, is_best=False)

            # ── Early stopping ────────────────────────────────────────────
            if self.early_stopping(val_qwk):
                logger.info(f"Early stopping at epoch {epoch}.")
                break

        self.writer.close()
        logger.info(f"Training complete. Best val QWK: {self.best_qwk:.4f}")
        return self.history

    # ── Helper Methods ────────────────────────────────────────────────────────

    def _manage_backbone_phase(self, epoch: int) -> None:
        """
        Freeze/unfreeze backbone based on current epoch.

        During the warm-up phase (epoch ≤ freeze_epochs), the backbone is
        frozen to prevent overwriting pretrained representations with noisy
        gradients from the randomly initialised head.
        """
        if not hasattr(self.model, "freeze_backbone"):
            return

        if epoch == 1 and self.freeze_epochs > 0:
            self.model.freeze_backbone()
            logger.info(f"Backbone FROZEN for warm-up (epochs 1–{self.freeze_epochs})")

        elif epoch == self.freeze_epochs + 1:
            self.model.unfreeze_backbone()
            logger.info(f"Backbone UNFROZEN — full fine-tuning starts at epoch {epoch}")

    def _log_epoch(
        self,
        epoch: int,
        train_metrics: dict,
        val_metrics: dict,
        lr: float,
        elapsed: float,
    ) -> None:
        """Log metrics to console and TensorBoard."""
        train_str = format_metrics_string(train_metrics)
        val_str   = format_metrics_string(val_metrics)

        logger.info(
            f"Epoch {epoch:03d} [{elapsed:.0f}s]  "
            f"Train: {train_str}  |  Val: {val_str}  |  LR: {lr:.2e}"
        )

        # TensorBoard
        self.writer.add_scalars(
            "Loss",
            {"train": train_metrics.get("loss", 0), "val": val_metrics.get("loss", 0)},
            epoch,
        )
        self.writer.add_scalars(
            "QWK",
            {"train": train_metrics.get("qwk", 0), "val": val_metrics.get("qwk", 0)},
            epoch,
        )
        self.writer.add_scalars(
            "Accuracy",
            {"train": train_metrics.get("accuracy", 0), "val": val_metrics.get("accuracy", 0)},
            epoch,
        )
        self.writer.add_scalar("Learning_Rate", lr, epoch)

    def _save_checkpoint(
        self,
        epoch: int,
        val_qwk: float,
        is_best: bool = False,
    ) -> None:
        """Save model checkpoint."""
        state = {
            "epoch":       epoch,
            "model_state": self.model.state_dict(),
            "optim_state": self.optimizer.state_dict(),
            "scheduler_state": self.scheduler.state_dict(),
            "val_qwk":     val_qwk,
            "config":      self.config,
        }

        if is_best:
            path = self.checkpoint_dir / f"best_{self.model_name}.pth"
        else:
            path = self.checkpoint_dir / f"{self.model_name}_epoch{epoch:03d}.pth"

        torch.save(state, path)

    def _load_checkpoint(self, checkpoint_path: str) -> int:
        """
        Load checkpoint and restore model/optimizer state.

        Args:
            checkpoint_path: Path to .pth checkpoint file.

        Returns:
            Epoch number from the checkpoint.
        """
        state = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(state["model_state"])
        self.optimizer.load_state_dict(state["optim_state"])
        self.scheduler.load_state_dict(state["scheduler_state"])
        self.best_qwk = state.get("val_qwk", float("-inf"))

        epoch = state.get("epoch", 0)
        logger.info(f"Loaded checkpoint from {checkpoint_path} (epoch {epoch})")
        return epoch


# ── Optimiser Factory ─────────────────────────────────────────────────────────

def build_optimizer(model: nn.Module, config: dict) -> Optimizer:
    """
    Build optimiser with (optionally) separate backbone and head learning rates.

    Using a lower LR for the pretrained backbone preserves the rich ImageNet
    representations, while a higher LR trains the new DR-specific head faster.

    Args:
        model:  The model to optimise.
        config: The 'optimizer' sub-dict from training_config.yaml.

    Returns:
        Configured Optimizer.
    """
    opt_cfg      = config.get("optimizer", {})
    lr           = opt_cfg.get("lr", 1e-4)
    backbone_lr  = opt_cfg.get("backbone_lr", 1e-5)
    weight_decay = opt_cfg.get("weight_decay", 1e-4)
    betas        = tuple(opt_cfg.get("betas", [0.9, 0.999]))
    eps          = opt_cfg.get("eps", 1e-8)
    name         = opt_cfg.get("name", "adam")

    # Separate parameter groups for backbone vs head
    if hasattr(model, "backbone") and hasattr(model, "classifier"):
        param_groups = [
            {"params": model.backbone.parameters(),   "lr": backbone_lr},
            {"params": model.classifier.parameters(), "lr": lr},
        ]
    else:
        param_groups = model.parameters()

    if name == "adam":
        return torch.optim.Adam(
            param_groups, lr=lr, betas=betas, eps=eps, weight_decay=weight_decay
        )
    elif name == "adamw":
        return torch.optim.AdamW(
            param_groups, lr=lr, betas=betas, eps=eps, weight_decay=weight_decay
        )
    elif name == "sgd":
        return torch.optim.SGD(
            param_groups, lr=lr, momentum=0.9, weight_decay=weight_decay
        )
    else:
        raise ValueError(f"Unknown optimizer: '{name}'")


def build_scheduler(
    optimizer: Optimizer,
    config: dict,
) -> _LRScheduler:
    """
    Build LR scheduler from config.

    Args:
        optimizer: The optimiser to schedule.
        config:    The 'scheduler' sub-dict from training_config.yaml.

    Returns:
        Configured _LRScheduler.
    """
    sched_cfg = config.get("scheduler", {})
    name = sched_cfg.get("name", "cosine_warm_restarts")

    if name == "cosine_warm_restarts":
        return torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer,
            T_0=sched_cfg.get("T_0", 10),
            T_mult=sched_cfg.get("T_mult", 2),
            eta_min=sched_cfg.get("eta_min", 1e-6),
        )
    elif name == "step":
        return torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=sched_cfg.get("step_size", 10),
            gamma=sched_cfg.get("gamma", 0.5),
        )
    elif name == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="max",
            factor=sched_cfg.get("plateau_factor", 0.5),
            patience=sched_cfg.get("plateau_patience", 5),
            min_lr=sched_cfg.get("plateau_min_lr", 1e-7),
        )
    elif name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=config.get("training", {}).get("epochs", 50),
            eta_min=sched_cfg.get("eta_min", 1e-6),
        )
    else:
        raise ValueError(f"Unknown scheduler: '{name}'")

"""
inference/predict.py
=====================
Inference pipeline for diabetic retinopathy detection.

Supports:
  - Single image inference (with optional Grad-CAM + TTA)
  - Batch inference over a directory or CSV
  - Ensemble inference
  - Saving predictions to CSV

Usage:
    # Single image with Grad-CAM
    python inference/predict.py \
        --image path/to/fundus.jpg \
        --model_path outputs/checkpoints/best_efficientnet.pth \
        --gradcam --tta

    # Batch inference with ensemble
    python inference/predict.py \
        --data_dir data/aptos2019/test_images \
        --config configs/training_config.yaml \
        --ensemble \
        --output outputs/predictions/test_predictions.csv
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))

from datasets.fundus_dataset import get_val_transforms
from ensemble.ensemble_inference import (
    DRModelEnsemble,
    TTAEnsemble,
    build_ensemble_from_config,
)
from explainability.gradcam import GradCAM, get_target_layer
from models.efficientnet_model import EfficientNetDR
from preprocessing.fundus_preprocessing import (
    FundusPreprocessor,
    build_preprocessor,
    load_image,
)

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

DR_CLASS_NAMES = ["No DR", "Mild DR", "Moderate DR", "Severe DR", "Proliferative DR"]


# ── Single Model Loader ───────────────────────────────────────────────────────

def load_single_model(
    model_path: str,
    device: torch.device,
    num_classes: int = 5,
) -> EfficientNetDR:
    """
    Load a single EfficientNet-B4 model from a checkpoint.

    Args:
        model_path:  Path to .pth checkpoint.
        device:      Target device.
        num_classes: Number of DR severity classes.

    Returns:
        Model in eval mode.
    """
    model = EfficientNetDR(
        num_classes=num_classes,
        pretrained=False,
    ).to(device)

    state = torch.load(model_path, map_location=device)
    state_dict = state.get("model_state", state.get("state_dict", state))
    model.load_state_dict(state_dict)
    model.eval()

    epoch   = state.get("epoch", "?")
    val_qwk = state.get("val_qwk", "?")
    logger.info(f"Loaded model from {model_path} (epoch={epoch}, QWK={val_qwk})")
    return model


# ── Single Image Inference ────────────────────────────────────────────────────

def predict_single_image(
    image_path: str,
    model,
    preprocessor: FundusPreprocessor,
    device: torch.device,
    use_tta: bool = False,
    use_gradcam: bool = False,
    tta_config: Optional[dict] = None,
    model_name: str = "efficientnet",
) -> Dict:
    """
    Run inference on a single fundus image.

    Args:
        image_path:   Path to the fundus image file.
        model:        Loaded model or ensemble.
        preprocessor: FundusPreprocessor for domain-specific preprocessing.
        device:       Compute device.
        use_tta:      Apply test-time augmentation.
        use_gradcam:  Generate Grad-CAM explanation heatmap.
        tta_config:   TTA settings dict.
        model_name:   Architecture name (for Grad-CAM layer selection).

    Returns:
        Dict with prediction results:
          - image_path, predicted_class, predicted_label, confidence,
            probabilities, gradcam_heatmap (optional numpy array)
    """
    # ── Preprocess ────────────────────────────────────────────────────────
    # Get both the processed display image and the normalised tensor
    display_image = preprocessor.preprocess_for_display(image_path)

    transform = get_val_transforms(
        image_size=preprocessor.image_size,
        mean=tuple(preprocessor.mean.tolist()),
        std=tuple(preprocessor.std.tolist()),
    )
    augmented    = transform(image=display_image)
    image_tensor = augmented["image"].unsqueeze(0).to(device)   # (1, C, H, W)

    # ── Inference ─────────────────────────────────────────────────────────
    if use_tta:
        tta_wrapper = TTAEnsemble(model, tta_config=tta_config)
        probs = tta_wrapper.predict_proba(image_tensor)          # (1, 5)
    else:
        with torch.no_grad():
            if hasattr(model, "predict_proba"):
                probs = model.predict_proba(image_tensor)
            else:
                logits = model(image_tensor)
                probs  = F.softmax(logits, dim=1)

    probs_np        = probs.cpu().numpy()[0]                     # (5,)
    predicted_class = int(probs_np.argmax())
    confidence      = float(probs_np.max())

    result = {
        "image_path":      image_path,
        "predicted_class": predicted_class,
        "predicted_label": DR_CLASS_NAMES[predicted_class],
        "confidence":      confidence,
        "probabilities": {
            name: float(p) for name, p in zip(DR_CLASS_NAMES, probs_np)
        },
    }

    # ── Grad-CAM ──────────────────────────────────────────────────────────
    if use_gradcam:
        gradcam_heatmap = _generate_gradcam(
            image_tensor   = image_tensor,
            model          = model,
            model_name     = model_name,
            target_class   = predicted_class,
        )
        result["gradcam_heatmap"]  = gradcam_heatmap
        result["display_image"]    = display_image
        result["gradcam_overlay"]  = _apply_gradcam_overlay(display_image, gradcam_heatmap)

    return result


def _generate_gradcam(
    image_tensor: torch.Tensor,
    model,
    model_name: str,
    target_class: int,
) -> np.ndarray:
    """Generate Grad-CAM heatmap for the given image tensor and class."""
    # For ensemble, use the first (primary) model for Grad-CAM
    underlying_model = model
    if isinstance(model, DRModelEnsemble):
        underlying_model = model.models[0]

    target_layer = get_target_layer(underlying_model, model_name)
    gradcam      = GradCAM(underlying_model, target_layer)
    heatmap      = gradcam.generate(image_tensor, target_class=target_class)
    gradcam.remove_hooks()
    return heatmap


def _apply_gradcam_overlay(
    display_image: np.ndarray,
    heatmap: np.ndarray,
) -> np.ndarray:
    """Blend Grad-CAM heatmap over the display image."""
    import cv2
    heatmap_uint8  = (heatmap * 255).astype(np.uint8)
    heatmap_colored = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    heatmap_rgb     = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
    overlay         = cv2.addWeighted(display_image, 0.6, heatmap_rgb, 0.4, 0)
    return overlay.astype(np.uint8)


# ── Batch Inference ───────────────────────────────────────────────────────────

def predict_batch(
    image_paths: List[str],
    model,
    preprocessor: FundusPreprocessor,
    device: torch.device,
    batch_size: int = 32,
    use_tta: bool = False,
    tta_config: Optional[dict] = None,
) -> pd.DataFrame:
    """
    Run batch inference over a list of image paths.

    Processes images in mini-batches for efficiency.

    Args:
        image_paths: List of paths to fundus images.
        model:       Model or ensemble with .predict_proba() method.
        preprocessor: Preprocessing pipeline.
        device:      Compute device.
        batch_size:  Images per mini-batch.
        use_tta:     Enable test-time augmentation.
        tta_config:  TTA settings.

    Returns:
        DataFrame with columns: image_path, predicted_class, predicted_label,
        confidence, prob_0 … prob_4.
    """
    from datasets.fundus_dataset import get_val_transforms

    transform = get_val_transforms(
        image_size=preprocessor.image_size,
        mean=tuple(preprocessor.mean.tolist()),
        std=tuple(preprocessor.std.tolist()),
    )

    tta_wrapper = TTAEnsemble(model, tta_config=tta_config) if use_tta else None

    all_results: List[Dict] = []
    n_batches = (len(image_paths) + batch_size - 1) // batch_size

    for batch_idx in tqdm(range(n_batches), desc="Batch inference"):
        start = batch_idx * batch_size
        end   = min(start + batch_size, len(image_paths))
        batch_paths = image_paths[start:end]

        # ── Load and preprocess batch ──────────────────────────────────
        tensors = []
        valid_paths = []
        for path in batch_paths:
            try:
                display_img  = preprocessor.preprocess_for_display(path)
                augmented    = transform(image=display_img)
                tensors.append(augmented["image"])
                valid_paths.append(path)
            except Exception as e:
                logger.warning(f"Failed to load {path}: {e}")

        if not tensors:
            continue

        batch_tensor = torch.stack(tensors).to(device)   # (B, C, H, W)

        # ── Inference ──────────────────────────────────────────────────
        with torch.no_grad():
            if tta_wrapper is not None:
                probs = tta_wrapper.predict_proba(batch_tensor)
            elif hasattr(model, "predict_proba"):
                probs = model.predict_proba(batch_tensor)
            else:
                logits = model(batch_tensor)
                probs  = F.softmax(logits, dim=1)

        probs_np = probs.cpu().numpy()   # (B, 5)

        for i, (path, prob) in enumerate(zip(valid_paths, probs_np)):
            predicted_class = int(prob.argmax())
            all_results.append({
                "image_path":      path,
                "predicted_class": predicted_class,
                "predicted_label": DR_CLASS_NAMES[predicted_class],
                "confidence":      float(prob.max()),
                **{f"prob_{j}": float(prob[j]) for j in range(5)},
            })

    return pd.DataFrame(all_results)


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="DR grading inference",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--config",      type=str, default="configs/training_config.yaml")
    parser.add_argument("--model_path",  type=str, default=None, help="Single model checkpoint.")
    parser.add_argument("--model_name",  type=str, default="efficientnet", help="Architecture name.")
    parser.add_argument("--image",       type=str, default=None, help="Single image path.")
    parser.add_argument("--data_dir",    type=str, default=None, help="Directory of test images.")
    parser.add_argument("--test_csv",    type=str, default=None, help="CSV with image IDs.")
    parser.add_argument("--output",      type=str, default="outputs/predictions/predictions.csv")
    parser.add_argument("--ensemble",    action="store_true", help="Use ensemble inference.")
    parser.add_argument("--tta",         action="store_true", help="Enable test-time augmentation.")
    parser.add_argument("--gradcam",     action="store_true", help="Generate Grad-CAM heatmaps.")
    parser.add_argument("--gradcam_dir", type=str, default="outputs/predictions/gradcam/")
    parser.add_argument("--batch_size",  type=int, default=32)
    parser.add_argument("--device",      type=str, default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # ── Load config ────────────────────────────────────────────────────────
    with open(args.config) as f:
        config = yaml.safe_load(f)

    # ── Device ────────────────────────────────────────────────────────────
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    logger.info(f"Device: {device}")

    # ── Preprocessor ──────────────────────────────────────────────────────
    preprocessor = build_preprocessor(config.get("preprocessing", {}))

    # ── Model ─────────────────────────────────────────────────────────────
    if args.ensemble:
        logger.info("Loading ensemble...")
        model = build_ensemble_from_config(config, device)
    else:
        if args.model_path is None:
            raise ValueError("--model_path required for single-model inference.")
        model = load_single_model(args.model_path, device)

    # ── Single image ──────────────────────────────────────────────────────
    if args.image is not None:
        result = predict_single_image(
            image_path   = args.image,
            model        = model,
            preprocessor = preprocessor,
            device       = device,
            use_tta      = args.tta,
            use_gradcam  = args.gradcam,
            tta_config   = config.get("tta", {}),
            model_name   = args.model_name,
        )

        print("\n" + "="*50)
        print(f"  Image:          {Path(args.image).name}")
        print(f"  Predicted Grade: {result['predicted_class']} — {result['predicted_label']}")
        print(f"  Confidence:      {result['confidence']*100:.1f}%")
        print("\n  Class Probabilities:")
        for cls_name, prob in result["probabilities"].items():
            bar = "█" * int(prob * 30)
            print(f"    {cls_name:20s}: {prob*100:5.1f}%  {bar}")
        print("="*50)

        # Save Grad-CAM if requested
        if args.gradcam and "gradcam_overlay" in result:
            import cv2
            Path(args.gradcam_dir).mkdir(parents=True, exist_ok=True)
            out_path = Path(args.gradcam_dir) / f"{Path(args.image).stem}_gradcam.png"
            overlay_bgr = cv2.cvtColor(result["gradcam_overlay"], cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(out_path), overlay_bgr)
            logger.info(f"Grad-CAM saved: {out_path}")

    # ── Batch inference ───────────────────────────────────────────────────
    elif args.data_dir is not None:
        image_dir = Path(args.data_dir)
        image_paths = sorted([
            str(p) for p in image_dir.iterdir()
            if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".tiff"}
        ])
        logger.info(f"Found {len(image_paths)} images in {image_dir}")

        df = predict_batch(
            image_paths  = image_paths,
            model        = model,
            preprocessor = preprocessor,
            device       = device,
            batch_size   = args.batch_size,
            use_tta      = args.tta,
            tta_config   = config.get("tta", {}),
        )

        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(args.output, index=False)
        logger.info(f"Saved {len(df)} predictions → {args.output}")
        print(df.head(10).to_string(index=False))

    else:
        logger.error("Provide either --image or --data_dir.")
        sys.exit(1)


if __name__ == "__main__":
    main()

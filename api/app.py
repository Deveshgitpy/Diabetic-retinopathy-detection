"""
api/app.py
===========
Flask REST API for diabetic retinopathy detection inference.

Endpoints:
    POST /predict      — Accept fundus image, return DR grade + Grad-CAM
    GET  /health       — Health check with model status
    GET  /classes      — Return DR class descriptions
    POST /predict/batch — Accept multiple images, return predictions

Usage:
    # Development
    python api/app.py --model_dir outputs/checkpoints/

    # Production (gunicorn)
    gunicorn -w 2 -b 0.0.0.0:5000 "api.app:create_app()"
"""

from __future__ import annotations

import base64
import io
import logging
import os
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import yaml
from flask import Flask, jsonify, request
from flask_cors import CORS
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent.parent))

from api.api_utils import (
    allowed_file,
    decode_base64_image,
    encode_image_to_base64,
    format_prediction_response,
    load_image_from_request,
    validate_image_size,
)
from ensemble.ensemble_inference import DRModelEnsemble, TTAEnsemble
from explainability.gradcam import GradCAM, get_target_layer
from models.efficientnet_model import EfficientNetDR
from preprocessing.fundus_preprocessing import FundusPreprocessor, build_preprocessor

logger = logging.getLogger(__name__)

# ── DR class metadata ─────────────────────────────────────────────────────────
DR_CLASS_INFO = {
    0: {
        "name": "No DR",
        "description": "No signs of diabetic retinopathy detected.",
        "recommendation": "Annual diabetic eye examination recommended.",
        "urgency": "routine",
    },
    1: {
        "name": "Mild DR",
        "description": "Microaneurysms present only.",
        "recommendation": "Monitor closely. Follow-up in 9-12 months.",
        "urgency": "low",
    },
    2: {
        "name": "Moderate DR",
        "description": "More than mild DR but less than severe.",
        "recommendation": "Ophthalmologist referral recommended within 6 months.",
        "urgency": "moderate",
    },
    3: {
        "name": "Severe DR",
        "description": "Severe non-proliferative DR with multiple haemorrhages.",
        "recommendation": "Urgent ophthalmologist referral required within 1 month.",
        "urgency": "high",
    },
    4: {
        "name": "Proliferative DR",
        "description": "Neovascularisation — sight-threatening. Immediate treatment needed.",
        "recommendation": "Immediate ophthalmologist evaluation required.",
        "urgency": "critical",
    },
}

API_VERSION = "1.0.0"


# ── Application factory ───────────────────────────────────────────────────────

def create_app(
    config_path: str = "configs/training_config.yaml",
    model_dir: str = "outputs/checkpoints/",
    use_ensemble: bool = True,
    device_str: str = "auto",
) -> Flask:
    """
    Flask application factory.

    Loads the model(s), preprocessor, and registers all routes.

    Args:
        config_path:  Path to training config YAML.
        model_dir:    Directory containing trained model checkpoints.
        use_ensemble: If True, load ensemble; else load EfficientNet only.
        device_str:   Device string ('auto', 'cuda', 'cpu').

    Returns:
        Configured Flask application.
    """
    app = Flask(__name__)
    CORS(app)  # Enable cross-origin requests for frontend integration

    # ── Load config ───────────────────────────────────────────────────────
    try:
        with open(config_path) as f:
            config = yaml.safe_load(f)
    except FileNotFoundError:
        logger.warning(f"Config not found at {config_path}, using defaults.")
        config = {}

    # ── Device ────────────────────────────────────────────────────────────
    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)
    logger.info(f"API device: {device}")

    # ── Preprocessor ──────────────────────────────────────────────────────
    preprocessor = build_preprocessor(config.get("preprocessing", {}))

    # ── Load model(s) ─────────────────────────────────────────────────────
    model      = None
    model_name = "none"
    model_dir  = Path(model_dir)

    if use_ensemble:
        eff_ckpt = model_dir / "best_efficientnet.pth"
        res_ckpt = model_dir / "best_resnet50.pth"
        den_ckpt = model_dir / "best_densenet121.pth"

        # Load available models (at least one must exist)
        loaded_any = any(p.exists() for p in [eff_ckpt, res_ckpt, den_ckpt])
        if loaded_any:
            try:
                from ensemble.ensemble_inference import build_ensemble_from_config
                model      = build_ensemble_from_config(config, device)
                model_name = "ensemble"
                logger.info("Ensemble model loaded.")
            except Exception as e:
                logger.warning(f"Ensemble load failed: {e}. Falling back to single model.")

    if model is None:
        # Fallback to single EfficientNet-B4
        eff_ckpt = model_dir / "best_efficientnet.pth"
        if eff_ckpt.exists():
            eff_model = EfficientNetDR(num_classes=5, pretrained=False).to(device)
            state = torch.load(str(eff_ckpt), map_location=device)
            eff_model.load_state_dict(state.get("model_state", state))
            eff_model.eval()
            model      = eff_model
            model_name = "efficientnet_b4"
            logger.info(f"Single model loaded: {eff_ckpt}")
        else:
            logger.warning(
                "No checkpoint found. API will return errors until a model is loaded."
            )

    # ── Store in app context ──────────────────────────────────────────────
    app.config["MODEL"]        = model
    app.config["MODEL_NAME"]   = model_name
    app.config["PREPROCESSOR"] = preprocessor
    app.config["DEVICE"]       = device
    app.config["CONFIG"]       = config
    app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB upload limit

    # ── Register routes ───────────────────────────────────────────────────
    register_routes(app)

    return app


# ── Routes ────────────────────────────────────────────────────────────────────

def register_routes(app: Flask) -> None:
    """Register all API routes on the Flask app."""

    @app.route("/health", methods=["GET"])
    def health():
        """
        Health check endpoint.

        Returns:
            JSON with status, model name, device, and API version.
        """
        model = app.config.get("MODEL")
        return jsonify({
            "status":     "healthy" if model is not None else "degraded",
            "model":      app.config.get("MODEL_NAME", "none"),
            "device":     str(app.config.get("DEVICE", "cpu")),
            "version":    API_VERSION,
            "cuda_available": torch.cuda.is_available(),
        }), 200

    @app.route("/classes", methods=["GET"])
    def get_classes():
        """Return DR class descriptions and clinical recommendations."""
        return jsonify({
            "classes": DR_CLASS_INFO,
            "num_classes": len(DR_CLASS_INFO),
            "primary_metric": "Quadratic Weighted Kappa",
        }), 200

    @app.route("/predict", methods=["POST"])
    def predict():
        """
        Main prediction endpoint.

        Accepts: multipart/form-data with 'image' file field
                 OR application/json with 'image_base64' field

        Optional query params:
          - gradcam=true   — Include Grad-CAM explanation image
          - tta=true       — Enable test-time augmentation

        Returns:
            JSON with predicted_class, confidence, probabilities, and
            optionally gradcam_image (base64-encoded PNG).
        """
        start_time = time.time()

        model        = app.config.get("MODEL")
        preprocessor = app.config.get("PREPROCESSOR")
        device       = app.config.get("DEVICE")
        config       = app.config.get("CONFIG", {})

        if model is None:
            return jsonify({"error": "Model not loaded. Check server logs."}), 503

        # ── Parse request params ─────────────────────────────────────────
        include_gradcam = request.args.get("gradcam", "false").lower() == "true"
        use_tta         = request.args.get("tta", "false").lower() == "true"

        # ── Load image ───────────────────────────────────────────────────
        try:
            raw_image, filename = load_image_from_request(request)
        except ValueError as e:
            return jsonify({"error": str(e)}), 400
        except Exception as e:
            logger.error(f"Image loading error: {e}")
            return jsonify({"error": "Failed to load image."}), 400

        # ── Validate image ───────────────────────────────────────────────
        if not validate_image_size(raw_image, min_size=64, max_size=4096):
            return jsonify({
                "error": "Image dimensions out of range. Expected 64–4096 px."
            }), 400

        # ── Preprocess ───────────────────────────────────────────────────
        try:
            from datasets.fundus_dataset import get_val_transforms
            display_image = preprocessor.preprocess_for_display(raw_image)
            transform     = get_val_transforms(
                image_size = preprocessor.image_size,
                mean       = tuple(preprocessor.mean.tolist()),
                std        = tuple(preprocessor.std.tolist()),
            )
            image_tensor = transform(image=display_image)["image"]
            image_tensor = image_tensor.unsqueeze(0).to(device)
        except Exception as e:
            logger.error(f"Preprocessing error: {e}")
            return jsonify({"error": f"Preprocessing failed: {str(e)}"}), 500

        # ── Inference ────────────────────────────────────────────────────
        try:
            import torch.nn.functional as F

            with torch.no_grad():
                if use_tta:
                    tta = TTAEnsemble(model, tta_config=config.get("tta", {}))
                    probs = tta.predict_proba(image_tensor)
                elif hasattr(model, "predict_proba"):
                    probs = model.predict_proba(image_tensor)
                else:
                    logits = model(image_tensor)
                    probs  = F.softmax(logits, dim=1)

            probs_np        = probs.cpu().numpy()[0]
            predicted_class = int(probs_np.argmax())
            confidence      = float(probs_np.max())

        except Exception as e:
            logger.error(f"Inference error: {e}")
            return jsonify({"error": f"Inference failed: {str(e)}"}), 500

        # ── Grad-CAM ─────────────────────────────────────────────────────
        gradcam_b64 = None
        if include_gradcam:
            try:
                underlying_model = model
                if isinstance(model, DRModelEnsemble):
                    underlying_model = model.models[0]

                model_name   = app.config.get("MODEL_NAME", "efficientnet")
                target_layer = get_target_layer(underlying_model, model_name)
                gradcam_gen  = GradCAM(underlying_model, target_layer)
                heatmap      = gradcam_gen.generate(image_tensor, target_class=predicted_class)
                overlay      = gradcam_gen.overlay_heatmap(display_image, heatmap)
                gradcam_b64  = encode_image_to_base64(overlay)
                gradcam_gen.remove_hooks()
            except Exception as e:
                logger.warning(f"Grad-CAM generation failed: {e}")
                gradcam_b64 = None

        inference_time_ms = (time.time() - start_time) * 1000

        # ── Format response ──────────────────────────────────────────────
        response = format_prediction_response(
            predicted_class   = predicted_class,
            probs_np          = probs_np,
            inference_time_ms = inference_time_ms,
            gradcam_b64       = gradcam_b64,
            filename          = filename,
            use_tta           = use_tta,
            dr_class_info     = DR_CLASS_INFO,
        )

        return jsonify(response), 200

    @app.route("/predict/batch", methods=["POST"])
    def predict_batch():
        """
        Batch prediction endpoint.

        Accepts: multipart/form-data with multiple 'images' file fields.

        Returns:
            JSON list of predictions for each uploaded image.
        """
        model        = app.config.get("MODEL")
        preprocessor = app.config.get("PREPROCESSOR")
        device       = app.config.get("DEVICE")

        if model is None:
            return jsonify({"error": "Model not loaded."}), 503

        if "images" not in request.files:
            return jsonify({"error": "No 'images' field in request."}), 400

        files = request.files.getlist("images")
        if len(files) == 0:
            return jsonify({"error": "No images uploaded."}), 400
        if len(files) > 20:
            return jsonify({"error": "Maximum 20 images per batch request."}), 400

        from datasets.fundus_dataset import get_val_transforms
        import torch.nn.functional as F

        transform = get_val_transforms(
            image_size = preprocessor.image_size,
            mean       = tuple(preprocessor.mean.tolist()),
            std        = tuple(preprocessor.std.tolist()),
        )

        results = []
        tensors = []
        filenames = []

        for file in files:
            if not allowed_file(file.filename):
                results.append({
                    "filename": file.filename,
                    "error": "Unsupported file type.",
                })
                continue
            try:
                img_bytes = file.read()
                pil_img   = Image.open(io.BytesIO(img_bytes)).convert("RGB")
                raw_image = np.array(pil_img)
                display   = preprocessor.preprocess_for_display(raw_image)
                tensor    = transform(image=display)["image"]
                tensors.append(tensor)
                filenames.append(file.filename)
            except Exception as e:
                results.append({"filename": file.filename, "error": str(e)})

        if tensors:
            batch_tensor = torch.stack(tensors).to(device)
            with torch.no_grad():
                if hasattr(model, "predict_proba"):
                    probs = model.predict_proba(batch_tensor)
                else:
                    logits = model(batch_tensor)
                    probs  = F.softmax(logits, dim=1)

            probs_np = probs.cpu().numpy()
            for fname, prob in zip(filenames, probs_np):
                predicted = int(prob.argmax())
                results.append({
                    "filename":        fname,
                    "predicted_class": predicted,
                    "predicted_label": DR_CLASS_INFO[predicted]["name"],
                    "confidence":      float(prob.max()),
                    "probabilities": {
                        DR_CLASS_INFO[i]["name"]: float(prob[i]) for i in range(5)
                    },
                })

        return jsonify({"predictions": results, "count": len(results)}), 200

    @app.errorhandler(413)
    def too_large(e):
        return jsonify({"error": "File too large. Max size: 16 MB."}), 413

    @app.errorhandler(404)
    def not_found(e):
        return jsonify({"error": "Endpoint not found.", "available": ["/predict", "/health", "/classes"]}), 404

    @app.errorhandler(500)
    def server_error(e):
        logger.error(f"Internal server error: {e}")
        return jsonify({"error": "Internal server error."}), 500


# ── CLI entry point ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    parser = argparse.ArgumentParser(description="DR Detection API Server")
    parser.add_argument("--config",     type=str, default="configs/training_config.yaml")
    parser.add_argument("--model_dir",  type=str, default="outputs/checkpoints/")
    parser.add_argument("--host",       type=str, default="0.0.0.0")
    parser.add_argument("--port",       type=int, default=5000)
    parser.add_argument("--debug",      action="store_true")
    parser.add_argument("--no_ensemble", action="store_true")
    parser.add_argument("--device",     type=str, default="auto")
    args = parser.parse_args()

    app = create_app(
        config_path  = args.config,
        model_dir    = args.model_dir,
        use_ensemble = not args.no_ensemble,
        device_str   = args.device,
    )

    logger.info(f"Starting DR Detection API on http://{args.host}:{args.port}")
    app.run(
        host  = args.host,
        port  = args.port,
        debug = args.debug,
    )

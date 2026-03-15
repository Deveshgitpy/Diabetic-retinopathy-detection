"""
api/api_utils.py
=================
Utility functions for the Flask DR detection API.

Handles:
  - Image loading from HTTP requests (multipart or base64 JSON)
  - Image validation (size, format)
  - Base64 encoding/decoding for API transport
  - Response payload formatting
"""

from __future__ import annotations

import base64
import io
import logging
from typing import Dict, Optional, Tuple

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

# Supported image formats
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "tiff", "tif", "bmp"}

# DR class names for probability mapping
DR_CLASS_NAMES = ["No DR", "Mild DR", "Moderate DR", "Severe DR", "Proliferative DR"]


def allowed_file(filename: str) -> bool:
    """
    Check if filename has an allowed image extension.

    Args:
        filename: File name string.

    Returns:
        True if extension is in ALLOWED_EXTENSIONS.
    """
    if "." not in filename:
        return False
    ext = filename.rsplit(".", 1)[1].lower()
    return ext in ALLOWED_EXTENSIONS


def load_image_from_request(request) -> Tuple[np.ndarray, str]:
    """
    Load image from a Flask request object.

    Supports two input formats:
      1. multipart/form-data with 'image' file field
      2. application/json with 'image_base64' field (base64-encoded PNG/JPG)

    Args:
        request: Flask request object.

    Returns:
        (raw_image_array, filename)
          - raw_image_array: RGB numpy array (H, W, 3), dtype=uint8.
          - filename: Original filename or 'uploaded_image'.

    Raises:
        ValueError: If no image is found or format is invalid.
    """
    # ── Option 1: Multipart file upload ──────────────────────────────────
    if "image" in request.files:
        file = request.files["image"]
        if file.filename == "":
            raise ValueError("No file selected.")
        if not allowed_file(file.filename):
            raise ValueError(
                f"Unsupported file type '{file.filename}'. "
                f"Allowed: {', '.join(ALLOWED_EXTENSIONS)}"
            )
        img_bytes = file.read()
        image     = _decode_image_bytes(img_bytes)
        return image, file.filename

    # ── Option 2: JSON body with base64-encoded image ─────────────────────
    elif request.is_json:
        data = request.get_json()
        if "image_base64" not in data:
            raise ValueError("JSON body must contain 'image_base64' key.")
        image    = decode_base64_image(data["image_base64"])
        filename = data.get("filename", "uploaded_image.jpg")
        return image, filename

    else:
        raise ValueError(
            "Request must be multipart/form-data with 'image' field, "
            "or application/json with 'image_base64' field."
        )


def _decode_image_bytes(img_bytes: bytes) -> np.ndarray:
    """
    Decode raw image bytes into RGB numpy array.

    Args:
        img_bytes: Raw bytes of the image file.

    Returns:
        RGB numpy array (H, W, 3), dtype=uint8.

    Raises:
        ValueError: If bytes cannot be decoded as an image.
    """
    try:
        pil_image = Image.open(io.BytesIO(img_bytes))

        # Convert to RGB — handles RGBA, grayscale, palette modes
        if pil_image.mode != "RGB":
            pil_image = pil_image.convert("RGB")

        return np.array(pil_image, dtype=np.uint8)
    except Exception as e:
        raise ValueError(f"Cannot decode image: {e}") from e


def decode_base64_image(base64_string: str) -> np.ndarray:
    """
    Decode a base64-encoded image string into a numpy array.

    Handles both raw base64 and data URI format:
      - "data:image/png;base64,iVBOR..." (data URI)
      - "iVBOR..."                        (raw base64)

    Args:
        base64_string: Base64-encoded image string.

    Returns:
        RGB numpy array (H, W, 3), dtype=uint8.

    Raises:
        ValueError: If decoding fails.
    """
    try:
        # Strip data URI header if present
        if "," in base64_string:
            base64_string = base64_string.split(",", 1)[1]

        img_bytes = base64.b64decode(base64_string)
        return _decode_image_bytes(img_bytes)
    except Exception as e:
        raise ValueError(f"Base64 image decoding failed: {e}") from e


def encode_image_to_base64(image_array: np.ndarray, format: str = "PNG") -> str:
    """
    Encode a numpy image array as a base64 PNG/JPEG string.

    Used to include Grad-CAM visualisations in API JSON responses.

    Args:
        image_array: RGB numpy array (H, W, 3), dtype=uint8.
        format:      Output format string ('PNG' or 'JPEG').

    Returns:
        Base64-encoded string of the image.
    """
    pil_image  = Image.fromarray(image_array.astype(np.uint8))
    buffer     = io.BytesIO()
    pil_image.save(buffer, format=format, optimize=True)
    buffer.seek(0)
    return base64.b64encode(buffer.read()).decode("utf-8")


def validate_image_size(
    image: np.ndarray,
    min_size: int = 64,
    max_size: int = 4096,
) -> bool:
    """
    Validate that image dimensions are within acceptable range.

    Fundus images should be at least 64×64 (after crop) and at most
    4096×4096 (typical high-resolution fundus camera output).

    Args:
        image:    RGB numpy array.
        min_size: Minimum allowed side length in pixels.
        max_size: Maximum allowed side length in pixels.

    Returns:
        True if image dimensions are valid.
    """
    if image.ndim not in (2, 3):
        return False
    h = image.shape[0]
    w = image.shape[1]
    return (min_size <= h <= max_size) and (min_size <= w <= max_size)


def format_prediction_response(
    predicted_class: int,
    probs_np: np.ndarray,
    inference_time_ms: float,
    gradcam_b64: Optional[str] = None,
    filename: Optional[str] = None,
    use_tta: bool = False,
    dr_class_info: Optional[Dict] = None,
) -> Dict:
    """
    Build the complete JSON-serialisable API response payload.

    Args:
        predicted_class:   Integer DR grade (0–4).
        probs_np:          Float array of class probabilities (5,).
        inference_time_ms: Elapsed inference time in milliseconds.
        gradcam_b64:       Base64-encoded Grad-CAM overlay PNG (optional).
        filename:          Original uploaded filename (optional).
        use_tta:           Whether TTA was applied.
        dr_class_info:     Dict of DR class metadata.

    Returns:
        Dict ready for jsonify().
    """
    class_name = DR_CLASS_NAMES[predicted_class]

    # Build probability mapping
    prob_dict = {
        DR_CLASS_NAMES[i]: float(round(probs_np[i], 4))
        for i in range(len(DR_CLASS_NAMES))
    }

    response = {
        "status":           "success",
        "filename":         filename or "uploaded_image",
        "predicted_class":  predicted_class,
        "predicted_label":  class_name,
        "confidence":       float(round(float(probs_np.max()), 4)),
        "probabilities":    prob_dict,
        "inference_time_ms": round(inference_time_ms, 1),
        "tta_applied":      use_tta,
    }

    # Add clinical information if available
    if dr_class_info is not None and predicted_class in dr_class_info:
        cls_info = dr_class_info[predicted_class]
        response["clinical_info"] = {
            "description":    cls_info.get("description", ""),
            "recommendation": cls_info.get("recommendation", ""),
            "urgency":        cls_info.get("urgency", "routine"),
        }

    # Add Grad-CAM image if generated
    if gradcam_b64 is not None:
        response["gradcam_image"]    = gradcam_b64
        response["gradcam_format"]   = "base64/png"
        response["gradcam_note"]     = (
            "Red/yellow regions indicate areas most influential for the prediction. "
            "These may correspond to microaneurysms, haemorrhages, or exudates."
        )

    return response


def build_error_response(
    error_message: str,
    error_code: str = "INFERENCE_ERROR",
    status_code: int = 500,
) -> Tuple[Dict, int]:
    """
    Build a standardised error response.

    Args:
        error_message: Human-readable error description.
        error_code:    Machine-readable error identifier.
        status_code:   HTTP status code.

    Returns:
        (response_dict, status_code) tuple.
    """
    return {
        "status":      "error",
        "error_code":  error_code,
        "error":       error_message,
        "message":     "Please check your input and try again.",
    }, status_code


def log_request(request, predicted_class: int, confidence: float) -> None:
    """
    Log an inference request for monitoring purposes.

    Args:
        request:         Flask request object.
        predicted_class: Prediction result.
        confidence:      Model confidence.
    """
    logger.info(
        f"Prediction | "
        f"IP={request.remote_addr} | "
        f"Class={predicted_class} ({DR_CLASS_NAMES[predicted_class]}) | "
        f"Conf={confidence:.3f}"
    )

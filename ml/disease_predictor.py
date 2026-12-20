"""Reusable ResNet50 ONNX plant disease predictor for AgriAstra (Phase 5).

Loads the pre-trained ONNX model (CPUExecutionProvider), class_names.json, and
metadata.json lazily once per process so predictions never reload from disk
on every request and never depend on TensorFlow.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import BinaryIO

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps, UnidentifiedImageError

MODELS_DIR = Path(__file__).resolve().parent / "models"
ONNX_MODEL_PATH = MODELS_DIR / "disease_resnet50.onnx"
CLASS_NAMES_PATH = MODELS_DIR / "class_names.json"
METADATA_PATH = MODELS_DIR / "metadata.json"

LOW_CONFIDENCE_THRESHOLD = 60.0

_lock = threading.Lock()
_cache: dict | None = None


class DiseaseModelNotAvailableError(RuntimeError):
    """Raised when the trained ONNX model or metadata artifacts are missing or unreadable."""


class InvalidImageError(ValueError):
    """Raised when an uploaded file cannot be decoded safely as an RGB image."""


def _load_artifacts() -> dict:
    """Load and cache ONNX InferenceSession, class mapping, and metadata once per process."""
    global _cache
    if _cache is not None:
        return _cache

    with _lock:
        if _cache is not None:
            return _cache

        missing = [
            p.name
            for p in (ONNX_MODEL_PATH, CLASS_NAMES_PATH, METADATA_PATH)
            if not p.is_file()
        ]
        if missing:
            raise DiseaseModelNotAvailableError(
                f"Plant disease detection model files are missing: {', '.join(missing)}."
            )

        try:
            class_data = json.loads(CLASS_NAMES_PATH.read_text(encoding="utf-8"))
            metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
            session = ort.InferenceSession(
                str(ONNX_MODEL_PATH),
                providers=["CPUExecutionProvider"],
            )
        except Exception as exc:
            raise DiseaseModelNotAvailableError(
                f"Unable to load plant disease detection model artifacts: {exc}"
            ) from exc

        details = class_data.get("details", [])
        num_classes = int(metadata.get("num_classes", len(details)))
        if not details or len(details) != num_classes:
            raise DiseaseModelNotAvailableError(
                "Class mapping metadata does not match the model output class count."
            )

        _cache = {
            "session": session,
            "class_details": details,
            "classes": list(class_data.get("classes", [])),
            "metadata": metadata,
        }
        return _cache


def clear_model_cache() -> None:
    """Clear the cached ONNX session and metadata (useful in automated tests)."""
    global _cache
    with _lock:
        _cache = None


def get_disease_metadata() -> dict:
    """Return metadata for the saved ResNet50 ONNX model."""
    return _load_artifacts()["metadata"]


def get_supported_classes() -> list[dict]:
    """Return ordered metadata for all supported PlantVillage classes."""
    return list(_load_artifacts()["class_details"])


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exp = np.exp(shifted)
    return exp / np.sum(exp)


def _preprocess_image(image_source: str | Path | BinaryIO | Image.Image, prep: dict) -> np.ndarray:
    """Apply the exact preprocessing recorded in metadata.json.

    Verified pipeline:
        EXIF orientation fix -> RGB -> direct bilinear resize (224, 224)
        -> float32 / 255.0 -> ImageNet mean/std normalization -> NCHW float32.
    """
    try:
        if isinstance(image_source, Image.Image):
            img = image_source.copy()
        else:
            if hasattr(image_source, "seek"):
                image_source.seek(0)
            with Image.open(image_source) as opened:
                img = ImageOps.exif_transpose(opened)
                if prep.get("channel_order", "RGB") == "RGB":
                    img = img.convert("RGB")
                img.load()
        if isinstance(image_source, Image.Image):
            img = ImageOps.exif_transpose(img)
            if prep.get("channel_order", "RGB") == "RGB":
                img = img.convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise InvalidImageError(f"Could not read the uploaded image: {exc}") from exc

    height, width = prep.get("input_size", [224, 224])
    img = img.resize((int(width), int(height)), resample=Image.BILINEAR)

    arr = np.asarray(img, dtype=np.float32) / 255.0
    mean = np.array(prep.get("mean", [0.485, 0.456, 0.406]), dtype=np.float32)
    std = np.array(prep.get("std", [0.229, 0.224, 0.225]), dtype=np.float32)
    arr = (arr - mean) / std
    arr = np.transpose(arr, (2, 0, 1))[np.newaxis, ...]
    return np.ascontiguousarray(arr, dtype=np.float32)


def _format_disease_label(raw_disease: str, is_healthy: bool) -> str:
    if is_healthy:
        return "Healthy Leaf"
    cleaned = str(raw_disease).replace("_", " ").strip()
    return cleaned[0].upper() + cleaned[1:] if cleaned else "Unknown"


def predict_disease(
    image_source: str | Path | BinaryIO | Image.Image,
    *,
    top_n: int = 3,
) -> dict:
    """Run CPU ONNX ResNet50 inference on a leaf image and return ranked predictions.

    Note: Low confidence indicates model uncertainty only; it is not a guaranteed
    out-of-distribution detector. Confidence percentages are softmax outputs,
    not guaranteed real-world diagnostic accuracy.
    """
    artifacts = _load_artifacts()
    session = artifacts["session"]
    class_details = artifacts["class_details"]
    metadata = artifacts["metadata"]
    prep = metadata.get("preprocessing", {})

    input_name = prep.get("input_tensor_name", "input")
    output_name = prep.get("output_tensor_name", "logits")

    tensor = _preprocess_image(image_source, prep)
    outputs = session.run([output_name], {input_name: tensor})[0]
    logits = np.asarray(outputs[0], dtype=np.float64)

    if logits.shape[0] != len(class_details) or not np.isfinite(logits).all():
        raise DiseaseModelNotAvailableError(
            "The model returned an unexpected output shape or non-finite values."
        )

    probs = _softmax(logits)
    ranked_indices = np.argsort(-probs, kind="stable")

    top_predictions: list[dict] = []
    limit = max(1, min(top_n, len(class_details)))
    seen: set[str] = set()
    for idx in ranked_indices:
        if len(top_predictions) >= limit:
            break
        entry = class_details[int(idx)]
        raw_label = entry["raw_label"]
        if raw_label in seen:
            continue
        seen.add(raw_label)
        prob_percent = round(float(probs[int(idx)]) * 100, 1)
        is_healthy = bool(entry.get("is_healthy", False))
        top_predictions.append(
            {
                "index": int(idx),
                "raw_label": raw_label,
                "crop": str(entry.get("crop", "")).strip(),
                "disease": _format_disease_label(entry.get("disease", ""), is_healthy),
                "is_healthy": is_healthy,
                "confidence_percent": prob_percent,
            }
        )

    top = top_predictions[0]
    confidence_percent = top["confidence_percent"]

    return {
        "raw_label": top["raw_label"],
        "crop": top["crop"],
        "disease": top["disease"],
        "is_healthy": top["is_healthy"],
        "confidence_percent": confidence_percent,
        "top_predictions": top_predictions,
        "is_low_confidence": confidence_percent < LOW_CONFIDENCE_THRESHOLD,
        "model_name": metadata.get("model_name", "ResNet50 (ONNX)"),
    }

"""Reusable fertilizer recommendation predictor loaded by Django views.

Loads the pre-trained Pipeline (ColumnTransformer + winning classifier),
label encoder, and metadata lazily once per process so predictions never
retrain the model or reload from disk on every request.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

MODELS_DIR = Path(__file__).resolve().parent / "models"
MODEL_PATH = MODELS_DIR / "fertilizer_model.joblib"
ENCODER_PATH = MODELS_DIR / "fertilizer_label_encoder.joblib"
METADATA_PATH = MODELS_DIR / "fertilizer_model_metadata.json"

NUMERIC_FEATURES = [
    "temperature",
    "humidity",
    "moisture",
    "nitrogen",
    "phosphorus",
    "potassium",
]
CATEGORICAL_FEATURES = [
    "soil_type",
    "crop_type",
]
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES

LOW_CONFIDENCE_THRESHOLD = 50.0

FEATURE_DISPLAY_META = {
    "temperature": {"label": "Temperature", "unit": "°C"},
    "humidity": {"label": "Humidity", "unit": "%"},
    "moisture": {"label": "Soil Moisture", "unit": "%"},
    "nitrogen": {"label": "Nitrogen (N)", "unit": ""},
    "phosphorus": {"label": "Phosphorus (P)", "unit": ""},
    "potassium": {"label": "Potassium (K)", "unit": ""},
}

_lock = threading.Lock()
_cache: dict | None = None


class FertilizerModelNotAvailableError(RuntimeError):
    """Raised when trained fertilizer model artifacts are missing or unreadable."""


def _load_artifacts() -> dict:
    """Load and cache the pipeline, label encoder, and metadata in memory."""
    global _cache
    if _cache is not None:
        return _cache

    with _lock:
        if _cache is not None:
            return _cache

        missing = [p.name for p in (MODEL_PATH, ENCODER_PATH, METADATA_PATH) if not p.is_file()]
        if missing:
            raise FertilizerModelNotAvailableError(
                f"Fertilizer recommendation model files are missing: {', '.join(missing)}. "
                "Please run ml/train_fertilizer_model.py to generate them."
            )

        try:
            model = joblib.load(MODEL_PATH)
            encoder = joblib.load(ENCODER_PATH)
            metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
        except Exception as exc:
            raise FertilizerModelNotAvailableError(
                f"Unable to load fertilizer recommendation model artifacts: {exc}"
            ) from exc

        _cache = {
            "model": model,
            "encoder": encoder,
            "metadata": metadata,
        }
        return _cache


def clear_model_cache() -> None:
    """Clear cached model artifacts (useful in automated tests)."""
    global _cache
    with _lock:
        _cache = None


def get_fertilizer_metadata() -> dict:
    """Return metadata for the saved fertilizer recommendation model."""
    return _load_artifacts()["metadata"]


def get_fertilizer_feature_ranges() -> dict[str, dict]:
    """Return observed training numeric feature min/max ranges from metadata."""
    return get_fertilizer_metadata().get("dataset", {}).get("feature_ranges", {})


def get_supported_categories() -> dict[str, list[str]]:
    """Return supported soil types and crop types from saved metadata."""
    dataset = get_fertilizer_metadata().get("dataset", {})
    return {
        "soil_types": list(dataset.get("soil_types", [])),
        "crop_types": list(dataset.get("crop_types", [])),
    }


def _format_metric(value: float, unit: str) -> str:
    formatted = f"{value:.2f}".rstrip("0").rstrip(".")
    return f"{formatted} {unit}" if unit else formatted


def check_fertilizer_input_ranges(
    *,
    temperature: float,
    humidity: float,
    moisture: float,
    nitrogen: float,
    phosphorus: float,
    potassium: float,
) -> list[dict]:
    """Compare numeric inputs against observed training min/max ranges.

    Never clamps or alters input values.
    """
    ranges = get_fertilizer_feature_ranges()
    values = {
        "temperature": float(temperature),
        "humidity": float(humidity),
        "moisture": float(moisture),
        "nitrogen": float(nitrogen),
        "phosphorus": float(phosphorus),
        "potassium": float(potassium),
    }

    warnings: list[dict] = []
    for col in NUMERIC_FEATURES:
        bounds = ranges.get(col)
        if not bounds or "min" not in bounds or "max" not in bounds:
            continue
        min_val = float(bounds["min"])
        max_val = float(bounds["max"])
        val = values[col]
        if val < min_val or val > max_val:
            meta = FEATURE_DISPLAY_META.get(col, {"label": col, "unit": ""})
            unit = meta["unit"]
            direction = "below" if val < min_val else "above"
            warnings.append(
                {
                    "feature": col,
                    "label": meta["label"],
                    "value": val,
                    "unit": unit,
                    "min": min_val,
                    "max": max_val,
                    "direction": direction,
                    "message": (
                        f"{meta['label']} ({_format_metric(val, unit)}) is {direction} the "
                        f"training dataset range ({_format_metric(min_val, unit)}–{_format_metric(max_val, unit)})."
                    ),
                }
            )
    return warnings


def explain_fertilizer_match(
    fertilizer_name: str,
    *,
    temperature: float,
    humidity: float,
    moisture: float,
    nitrogen: float,
    phosphorus: float,
    potassium: float,
) -> dict | None:
    """Explain how submitted numeric values compare to the fertilizer's training profile."""
    profiles = get_fertilizer_metadata().get("dataset", {}).get("fertilizer_profiles", {})
    profile = profiles.get(str(fertilizer_name).strip())
    if not profile:
        return None

    values = {
        "temperature": float(temperature),
        "humidity": float(humidity),
        "moisture": float(moisture),
        "nitrogen": float(nitrogen),
        "phosphorus": float(phosphorus),
        "potassium": float(potassium),
    }

    matched: list[str] = []
    outside: list[str] = []
    for col in NUMERIC_FEATURES:
        bounds = profile.get(col)
        if not bounds:
            continue
        meta = FEATURE_DISPLAY_META.get(col, {"label": col, "unit": ""})
        unit = meta["unit"]
        val = values[col]
        min_v = float(bounds["min"])
        max_v = float(bounds["max"])
        short_name = meta["label"].split(" (")[0]
        if min_v <= val <= max_v:
            matched.append(short_name)
        else:
            direction = "below" if val < min_v else "above"
            outside.append(
                f"{short_name} ({_format_metric(val, unit)}, {direction} typical "
                f"{_format_metric(min_v, unit)}–{_format_metric(max_v, unit)})"
            )

    total = len(matched) + len(outside)
    if not outside:
        summary = (
            f"All {total} numeric inputs fall within the training range observed for {fertilizer_name}."
        )
    elif matched:
        matched_list = ", ".join(matched)
        outside_list = ", ".join(outside)
        summary = (
            f"{len(matched)} of {total} numeric inputs fit {fertilizer_name}'s training range "
            f"({matched_list}). Outside range: {outside_list}."
        )
    else:
        summary = (
            f"None of the {total} numeric inputs fall strictly inside {fertilizer_name}'s narrow "
            f"training range; outside: {', '.join(outside)}. Verify dosage with a local soil test."
        )

    return {
        "fertilizer": str(fertilizer_name),
        "matched_count": len(matched),
        "total_count": total,
        "matched_features": matched,
        "outside_features": outside,
        "summary": summary,
    }


def predict_fertilizer(
    *,
    temperature: float,
    humidity: float,
    moisture: float,
    nitrogen: float,
    phosphorus: float,
    potassium: float,
    soil_type: str,
    crop_type: str,
    top_n: int = 3,
) -> dict:
    """Predict the best matching fertilizer for the given soil, crop, and weather inputs."""
    artifacts = _load_artifacts()
    model = artifacts["model"]
    encoder = artifacts["encoder"]
    metadata = artifacts["metadata"]

    features = pd.DataFrame(
        [
            {
                "temperature": float(temperature),
                "humidity": float(humidity),
                "moisture": float(moisture),
                "nitrogen": float(nitrogen),
                "phosphorus": float(phosphorus),
                "potassium": float(potassium),
                "soil_type": str(soil_type).strip(),
                "crop_type": str(crop_type).strip(),
            }
        ],
        columns=metadata.get("feature_columns", FEATURE_COLUMNS),
    )

    encoded_pred = model.predict(features)[0]
    predicted_label = str(encoder.inverse_transform([int(encoded_pred)])[0]).strip()

    top_predictions: list[dict] = []
    top_probability: float | None = None
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(features)[0]
        ranked_indices = np.argsort(-probabilities, kind="stable")
        seen_labels: set[str] = set()
        limit = max(1, top_n)
        for idx in ranked_indices:
            if len(top_predictions) >= limit:
                break
            prob_percent = round(float(probabilities[idx]) * 100, 1)
            if prob_percent <= 0:
                continue
            label = str(encoder.inverse_transform([int(idx)])[0]).strip()
            if label in seen_labels:
                continue
            seen_labels.add(label)
            top_predictions.append(
                {
                    "fertilizer": label,
                    "probability_percent": prob_percent,
                }
            )

        pred_idx = int(encoded_pred)
        if 0 <= pred_idx < len(probabilities):
            top_probability = round(float(probabilities[pred_idx]) * 100, 1)

    return {
        "predicted_fertilizer": predicted_label,
        "model_name": metadata.get("selected_model", type(model).__name__),
        "top_predictions": top_predictions,
        "top_probability": top_probability,
        "is_low_confidence": (
            top_probability is not None and top_probability < LOW_CONFIDENCE_THRESHOLD
        ),
    }

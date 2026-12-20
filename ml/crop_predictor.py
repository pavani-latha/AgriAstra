"""Reusable crop recommendation predictor loaded by Django views.

Loads the pre-trained model and label encoder lazily once per process so
predictions never retrain the model or reload from disk on every request.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "Crop_recommendation.csv"
MODELS_DIR = BASE_DIR / "models"
MODEL_PATH = MODELS_DIR / "crop_model.joblib"
ENCODER_PATH = MODELS_DIR / "crop_label_encoder.joblib"
METADATA_PATH = MODELS_DIR / "crop_model_metadata.json"

FEATURE_COLUMNS = [
    "N",
    "P",
    "K",
    "temperature",
    "humidity",
    "ph",
    "rainfall",
]

LOW_CONFIDENCE_THRESHOLD = 50.0

FEATURE_DISPLAY_META = {
    "N": {"label": "Nitrogen (N)", "unit": ""},
    "P": {"label": "Phosphorus (P)", "unit": ""},
    "K": {"label": "Potassium (K)", "unit": ""},
    "temperature": {"label": "Temperature", "unit": "°C"},
    "humidity": {"label": "Humidity", "unit": "%"},
    "ph": {"label": "Soil pH", "unit": ""},
    "rainfall": {"label": "Rainfall", "unit": "mm"},
}

# Human-friendly display labels for the 22 dataset crop names
CROP_DISPLAY_NAMES = {
    "apple": "Apple",
    "banana": "Banana",
    "blackgram": "Black Gram",
    "chickpea": "Chickpea",
    "coconut": "Coconut",
    "coffee": "Coffee",
    "cotton": "Cotton",
    "grapes": "Grapes",
    "jute": "Jute",
    "kidneybeans": "Kidney Beans",
    "lentil": "Lentil",
    "maize": "Maize",
    "mango": "Mango",
    "mothbeans": "Moth Beans",
    "mungbean": "Mung Bean",
    "muskmelon": "Muskmelon",
    "orange": "Orange",
    "papaya": "Papaya",
    "pigeonpeas": "Pigeon Peas",
    "pomegranate": "Pomegranate",
    "rice": "Rice",
    "watermelon": "Watermelon",
}

_lock = threading.Lock()
_cache: dict | None = None
_crop_stats_cache: dict[str, dict[str, dict[str, float]]] | None = None


class ModelNotAvailableError(RuntimeError):
    """Raised when the trained crop recommendation model artifacts are missing or unreadable."""


def format_crop_name(label: str) -> str:
    """Convert raw dataset crop label into a clean display name."""
    cleaned = str(label).strip().lower()
    return CROP_DISPLAY_NAMES.get(cleaned, cleaned.replace("_", " ").title())


def _load_artifacts() -> dict:
    """Load and cache model, label encoder, and metadata in memory."""
    global _cache
    if _cache is not None:
        return _cache

    with _lock:
        if _cache is not None:
            return _cache

        missing = [p.name for p in (MODEL_PATH, ENCODER_PATH, METADATA_PATH) if not p.is_file()]
        if missing:
            raise ModelNotAvailableError(
                f"Crop recommendation model files are missing: {', '.join(missing)}. "
                "Please run ml/train_crop_model.py to generate them."
            )

        try:
            model = joblib.load(MODEL_PATH)
            encoder = joblib.load(ENCODER_PATH)
            metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ModelNotAvailableError(
                f"Unable to load crop recommendation model artifacts: {exc}"
            ) from exc

        _cache = {
            "model": model,
            "encoder": encoder,
            "metadata": metadata,
        }
        return _cache


def clear_model_cache() -> None:
    """Clear the cached model artifacts and per-crop dataset stats (useful in tests)."""
    global _cache, _crop_stats_cache
    with _lock:
        _cache = None
        _crop_stats_cache = None


def _load_crop_feature_stats() -> dict[str, dict[str, dict[str, float]]]:
    """Load per-crop observed min/max/mean feature ranges from the training CSV.

    Cached once per process in read-only mode. Returns an empty dict if the CSV
    is unavailable so prediction never fails solely due to missing explanation data.
    """
    global _crop_stats_cache
    if _crop_stats_cache is not None:
        return _crop_stats_cache

    with _lock:
        if _crop_stats_cache is not None:
            return _crop_stats_cache

        if not DATA_PATH.is_file():
            _crop_stats_cache = {}
            return _crop_stats_cache

        df = pd.read_csv(DATA_PATH)
        if "label" not in df.columns:
            _crop_stats_cache = {}
            return _crop_stats_cache

        df = df.copy()
        df["label"] = df["label"].astype(str).str.strip().str.lower()
        stats: dict[str, dict[str, dict[str, float]]] = {}
        grouped = df.groupby("label")
        for crop_label, group in grouped:
            crop_entry: dict[str, dict[str, float]] = {}
            for col in FEATURE_COLUMNS:
                if col not in group.columns:
                    continue
                crop_entry[col] = {
                    "min": round(float(group[col].min()), 2),
                    "max": round(float(group[col].max()), 2),
                    "mean": round(float(group[col].mean()), 2),
                }
            stats[str(crop_label)] = crop_entry

        _crop_stats_cache = stats
        return _crop_stats_cache


def explain_crop_match(
    crop_label: str,
    *,
    nitrogen: float,
    phosphorus: float,
    potassium: float,
    temperature: float,
    humidity: float,
    ph: float,
    rainfall: float,
) -> dict | None:
    """Explain how submitted inputs compare against a crop's training data profile.

    Uses only real min/max/mean statistics computed from the training CSV.
    Never modifies inputs or fabricates suitability scores.
    """
    cleaned = str(crop_label).strip().lower()
    crop_stats = _load_crop_feature_stats().get(cleaned)
    if not crop_stats:
        return None

    values = {
        "N": float(nitrogen),
        "P": float(phosphorus),
        "K": float(potassium),
        "temperature": float(temperature),
        "humidity": float(humidity),
        "ph": float(ph),
        "rainfall": float(rainfall),
    }

    matched: list[str] = []
    outside: list[str] = []
    for col in FEATURE_COLUMNS:
        bounds = crop_stats.get(col)
        if not bounds:
            continue
        meta = FEATURE_DISPLAY_META.get(col, {"label": col, "unit": ""})
        unit = meta["unit"]
        val = values[col]
        min_v = bounds["min"]
        max_v = bounds["max"]
        # Use a friendly short name without parenthetical symbol for readable sentences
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
    display_name = format_crop_name(cleaned)

    if not outside:
        summary = (
            f"All {total} submitted values fall within {display_name}'s typical training range."
        )
    elif matched:
        matched_list = ", ".join(matched)
        outside_list = ", ".join(outside)
        if len(outside) == 1:
            summary = (
                f"{len(matched)} of {total} inputs fit {display_name}'s typical range "
                f"({matched_list}). Only {outside_list}."
            )
        else:
            summary = (
                f"{len(matched)} of {total} inputs fit {display_name}'s typical range "
                f"({matched_list}). Outside typical range: {outside_list}."
            )
    else:
        summary = (
            f"None of the {total} inputs fall strictly inside {display_name}'s narrow training range; "
            f"outside range: {', '.join(outside)}. Treat this option as a rough model suggestion."
        )

    return {
        "crop": cleaned,
        "display_name": display_name,
        "matched_count": len(matched),
        "total_count": total,
        "matched_features": matched,
        "outside_features": outside,
        "summary": summary,
    }


def get_model_metadata() -> dict:
    """Return metadata for the currently saved model."""
    return _load_artifacts()["metadata"]


def get_feature_ranges() -> dict[str, dict]:
    """Return observed training feature min/max ranges from saved metadata."""
    metadata = get_model_metadata()
    return metadata.get("dataset", {}).get("feature_ranges", {})


def _format_metric(value: float, unit: str) -> str:
    formatted = f"{value:.2f}".rstrip("0").rstrip(".")
    return f"{formatted} {unit}" if unit else formatted


def check_input_ranges(
    *,
    nitrogen: float,
    phosphorus: float,
    potassium: float,
    temperature: float,
    humidity: float,
    ph: float,
    rainfall: float,
) -> list[dict]:
    """Compare submitted inputs against training dataset min/max ranges.

    Never modifies or clamps input values. Returns a list of structured warnings
    for any feature outside the observed training range.
    """
    ranges = get_feature_ranges()
    values = {
        "N": float(nitrogen),
        "P": float(phosphorus),
        "K": float(potassium),
        "temperature": float(temperature),
        "humidity": float(humidity),
        "ph": float(ph),
        "rainfall": float(rainfall),
    }

    warnings: list[dict] = []
    for col in FEATURE_COLUMNS:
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


def predict_crop(
    *,
    nitrogen: float,
    phosphorus: float,
    potassium: float,
    temperature: float,
    humidity: float,
    ph: float,
    rainfall: float,
    top_n: int = 3,
) -> dict:
    """Predict the best crop for the given soil and weather conditions.

    Returns:
        dict with keys:
            - predicted_crop (str): raw label from the dataset
            - display_name (str): human-friendly crop name
            - model_name (str): algorithm name stored in metadata
            - top_predictions (list[dict]): real model probabilities sorted descending
              (empty list if the estimator does not expose predict_proba)
    """
    artifacts = _load_artifacts()
    model = artifacts["model"]
    encoder = artifacts["encoder"]
    metadata = artifacts["metadata"]

    features = pd.DataFrame(
        [
            {
                "N": float(nitrogen),
                "P": float(phosphorus),
                "K": float(potassium),
                "temperature": float(temperature),
                "humidity": float(humidity),
                "ph": float(ph),
                "rainfall": float(rainfall),
            }
        ],
        columns=metadata.get("feature_columns", FEATURE_COLUMNS),
    )

    encoded_pred = model.predict(features)[0]
    predicted_label = str(encoder.inverse_transform([int(encoded_pred)])[0]).strip().lower()

    top_predictions: list[dict] = []
    top_probability: float | None = None
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(features)[0]
        # Stable sort descending so ties are deterministic; guarantee unique crops.
        ranked_indices = np.argsort(-probabilities, kind="stable")
        seen_labels: set[str] = set()
        limit = max(1, top_n)
        for idx in ranked_indices:
            if len(top_predictions) >= limit:
                break
            prob_percent = round(float(probabilities[idx]) * 100, 1)
            if prob_percent <= 0:
                continue
            label = str(encoder.inverse_transform([int(idx)])[0]).strip().lower()
            if label in seen_labels:
                continue
            seen_labels.add(label)
            top_predictions.append(
                {
                    "crop": label,
                    "display_name": format_crop_name(label),
                    "probability_percent": prob_percent,
                }
            )

        pred_idx = int(encoded_pred)
        if 0 <= pred_idx < len(probabilities):
            top_probability = round(float(probabilities[pred_idx]) * 100, 1)

    return {
        "predicted_crop": predicted_label,
        "display_name": format_crop_name(predicted_label),
        "model_name": metadata.get("selected_model", type(model).__name__),
        "top_predictions": top_predictions,
        "top_probability": top_probability,
        "is_low_confidence": (
            top_probability is not None and top_probability < LOW_CONFIDENCE_THRESHOLD
        ),
    }

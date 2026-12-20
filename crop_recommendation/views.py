import logging
from pathlib import Path

from django.conf import settings
from django.contrib import messages
from django.contrib.auth.decorators import login_required
from django.shortcuts import get_object_or_404, redirect, render

from ml.crop_predictor import (
    LOW_CONFIDENCE_THRESHOLD,
    ModelNotAvailableError,
    check_input_ranges,
    explain_crop_match,
    predict_crop,
)

from .forms import CropRecommendationForm
from .models import CropRecommendation

logger = logging.getLogger(__name__)

# Brief descriptive guidance per dataset crop label (non-statistical, general agronomy info)
CROP_DESCRIPTIONS = {
    "apple": "A temperate fruit crop suited to cool climates, moderate rainfall, and well-drained slightly acidic soil.",
    "banana": "A tropical fruit crop thriving in warm temperatures, high humidity, and potassium-rich soil.",
    "blackgram": "A hardy short-duration pulse crop well suited to warm, moderately humid conditions.",
    "chickpea": "A cool-season pulse crop that grows best in low-to-moderate humidity and well-drained loamy soil.",
    "coconut": "A coastal tropical palm favoring warm temperatures, high humidity, and ample rainfall.",
    "coffee": "A shade-loving plantation crop thriving in mild tropical temperatures, rich soil, and high rainfall.",
    "cotton": "A warm-season fiber crop suited to moderate rainfall, bright sunshine, and deep well-drained soil.",
    "grapes": "A perennial vine crop best grown in warm, drier conditions with balanced soil nutrition.",
    "jute": "A moisture-loving fiber crop suited to warm, humid climates and abundant rainfall.",
    "kidneybeans": "A protein-rich legume thriving in cooler temperatures, moderate rainfall, and neutral soil pH.",
    "lentil": "A cool-season legume suited to moderate temperatures, lower humidity, and light well-drained soil.",
    "maize": "A versatile cereal crop performing well in warm conditions, balanced N-P-K soil, and moderate rainfall.",
    "mango": "A warm-climate fruit tree favoring moderate humidity, seasonal dry spells, and deep well-drained soil.",
    "mothbeans": "A drought-tolerant legume suited to warm, semi-arid environments with low rainfall.",
    "mungbean": "A fast-growing pulse crop suited to warm, moderately humid weather and well-drained soil.",
    "muskmelon": "A warm-season cucurbit preferring high temperatures, bright sun, and well-drained neutral soil.",
    "orange": "A citrus fruit crop suited to mild-to-warm climates, moderate rainfall, and slightly acidic to neutral soil.",
    "papaya": "A fast-bearing tropical fruit crop favoring warm weather, high humidity, and moist well-drained soil.",
    "pigeonpeas": "A resilient pulse crop suited to warm temperatures, moderate rainfall, and diverse soil types.",
    "pomegranate": "A hardy fruit crop thriving in warm, relatively dry climates with well-drained soil.",
    "rice": "A staple cereal crop thriving in warm temperatures, high humidity, nitrogen-rich soil, and abundant water.",
    "watermelon": "A warm-season fruit crop suited to high temperatures, moderate humidity, and sandy loam soil.",
}


def _resolve_crop_image(crop_label: str) -> str:
    """Return a static asset path for a crop photo, falling back cleanly if absent."""
    slug = str(crop_label).strip().lower()
    for ext in ("webp", "jpg", "jpeg", "png"):
        relative = f"images/crops/{slug}.{ext}"
        if (Path(settings.BASE_DIR) / "static" / relative).is_file():
            return relative
    return "images/crop-recommendation.webp"


@login_required
def recommend_crop(request):
    """Display the soil/climate form and run ML crop prediction on valid POST."""
    if request.method == "POST":
        form = CropRecommendationForm(request.POST)
        if form.is_valid():
            data = form.cleaned_data
            try:
                prediction = predict_crop(
                    nitrogen=data["nitrogen"],
                    phosphorus=data["phosphorus"],
                    potassium=data["potassium"],
                    temperature=data["temperature"],
                    humidity=data["humidity"],
                    ph=data["ph"],
                    rainfall=data["rainfall"],
                    top_n=3,
                )
            except ModelNotAvailableError as exc:
                logger.error("Crop recommendation model unavailable: %s", exc)
                messages.error(
                    request,
                    "The crop recommendation model is currently unavailable. Please contact the administrator.",
                )
                return render(request, "crop_recommendation/form.html", {"form": form})

            record = CropRecommendation.objects.create(
                farmer=request.user,
                nitrogen=data["nitrogen"],
                phosphorus=data["phosphorus"],
                potassium=data["potassium"],
                temperature=data["temperature"],
                humidity=data["humidity"],
                ph=data["ph"],
                rainfall=data["rainfall"],
                predicted_crop=prediction["predicted_crop"],
                model_used=prediction["model_name"],
                top_predictions=prediction["top_predictions"],
            )

            messages.success(
                request,
                f"Recommendation ready: {prediction['display_name']} is the top match for your inputs.",
            )
            return redirect("crop_recommendation:result", pk=record.pk)
    else:
        form = CropRecommendationForm()

    recent_count = CropRecommendation.objects.filter(farmer=request.user).count()
    return render(
        request,
        "crop_recommendation/form.html",
        {
            "form": form,
            "recent_count": recent_count,
        },
    )


@login_required
def recommendation_result(request, pk: int):
    """Display one saved recommendation belonging strictly to the logged-in farmer."""
    record = get_object_or_404(CropRecommendation, pk=pk, farmer=request.user)

    input_kwargs = {
        "nitrogen": record.nitrogen,
        "phosphorus": record.phosphorus,
        "potassium": record.potassium,
        "temperature": record.temperature,
        "humidity": record.humidity,
        "ph": record.ph,
        "rainfall": record.rainfall,
    }

    range_warnings: list[dict] = []
    try:
        range_warnings = check_input_ranges(**input_kwargs)
    except ModelNotAvailableError as exc:
        logger.warning("Could not load training ranges for warning check: %s", exc)

    best_explanation = explain_crop_match(record.predicted_crop, **input_kwargs)

    alternatives = record.alternative_predictions
    alternative_cards = []
    for slot_number, pred in ((1, record.alternative_1), (2, record.alternative_2)):
        if pred is not None:
            crop_label = pred.get("crop", "")
            alternative_cards.append(
                {
                    "heading": f"Alternative Crop {slot_number}",
                    "rank": slot_number + 1,
                    "crop": crop_label,
                    "display_name": pred.get("display_name", crop_label.title()),
                    "probability_percent": pred.get("probability_percent"),
                    "image": _resolve_crop_image(crop_label),
                    "description": CROP_DESCRIPTIONS.get(
                        crop_label,
                        "Ranked by the trained machine learning model based on your submitted soil and climate values.",
                    ),
                    "explanation": explain_crop_match(crop_label, **input_kwargs),
                }
            )
        else:
            alternative_cards.append(
                {
                    "heading": f"Alternative Crop {slot_number}",
                    "rank": slot_number + 1,
                    "crop": None,
                }
            )

    context = {
        "record": record,
        "crop_image": _resolve_crop_image(record.predicted_crop),
        "crop_description": CROP_DESCRIPTIONS.get(
            record.predicted_crop,
            "Selected by the trained machine learning model based on your submitted soil and climate values.",
        ),
        "best_explanation": best_explanation,
        "top_probability": record.top_probability,
        "alternatives": alternatives,
        "alternative_cards": alternative_cards,
        "has_saved_probabilities": bool(record.top_predictions),
        "is_low_confidence": record.is_low_confidence,
        "low_confidence_threshold": int(LOW_CONFIDENCE_THRESHOLD),
        "range_warnings": range_warnings,
    }
    return render(request, "crop_recommendation/result.html", context)


@login_required
def recommendation_history(request):
    """List previous crop recommendations for the logged-in farmer only."""
    records = CropRecommendation.objects.filter(farmer=request.user)
    return render(
        request,
        "crop_recommendation/history.html",
        {"records": records},
    )

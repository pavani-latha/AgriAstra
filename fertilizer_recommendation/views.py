import logging

from django.contrib import messages
from django.contrib.auth.decorators import login_required
from django.shortcuts import get_object_or_404, redirect, render

from ml.fertilizer_predictor import (
    LOW_CONFIDENCE_THRESHOLD,
    FertilizerModelNotAvailableError,
    check_fertilizer_input_ranges,
    explain_fertilizer_match,
    predict_fertilizer,
)

from .forms import FertilizerRecommendationForm
from .models import FertilizerRecommendation

logger = logging.getLogger(__name__)

# Standard commercial NPK grade compositions (chemical facts only; no fabricated dosages).
FERTILIZER_INFO = {
    "Urea": {
        "full_name": "Urea (Carbamide)",
        "npk_ratio": "46-0-0",
        "nutrient_summary": "46% Nitrogen (N) | 0% Phosphorus | 0% Potassium",
        "description": (
            "A widely used straight nitrogen fertilizer that supplies concentrated water-soluble "
            "nitrogen for vegetative leaf and stem growth."
        ),
        "guidance": (
            "Follow your local soil health card or agricultural extension advice for timing and rate. "
            "Incorporate lightly into moist soil or irrigate appropriately after surface application to "
            "reduce volatilization losses."
        ),
    },
    "DAP": {
        "full_name": "Di-Ammonium Phosphate (DAP)",
        "npk_ratio": "18-46-0",
        "nutrient_summary": "18% Nitrogen (N) | 46% Phosphorus (P₂O₅) | 0% Potassium",
        "description": (
            "A concentrated granular fertilizer supplying both nitrogen and high phosphorus, "
            "commonly used for early root development and flowering stages."
        ),
        "guidance": (
            "Apply according to a soil test report, typically placed near the root zone before or "
            "at sowing rather than left on the dry surface. Avoid direct concentrated contact with germinating seeds."
        ),
    },
    "28-28": {
        "full_name": "NP Complex 28-28-0",
        "npk_ratio": "28-28-0",
        "nutrient_summary": "28% Nitrogen (N) | 28% Phosphorus (P₂O₅) | 0% Potassium",
        "description": (
            "A high-analysis complex fertilizer containing equal proportions of nitrogen and phosphorus "
            "with no potassium."
        ),
        "guidance": (
            "Use based on soil test levels when both N and P are needed. If potassium is also deficient "
            "in the soil test, consult an agronomist about a separate potash source."
        ),
    },
    "20-20": {
        "full_name": "NP Complex 20-20-0",
        "npk_ratio": "20-20-0",
        "nutrient_summary": "20% Nitrogen (N) | 20% Phosphorus (P₂O₅) | 0% Potassium",
        "description": (
            "A balanced nitrogen-and-phosphorus complex fertilizer without potassium, suited to "
            "general basal or early-stage NP nutrition where K is already adequate."
        ),
        "guidance": (
            "Confirm soil nitrogen, phosphorus, and potassium status before applying. Follow the "
            "manufacturer label and local KVK or extension dosage recommendations for your specific crop."
        ),
    },
    "14-35-14": {
        "full_name": "NPK Complex 14-35-14",
        "npk_ratio": "14-35-14",
        "nutrient_summary": "14% Nitrogen (N) | 35% Phosphorus (P₂O₅) | 14% Potassium (K₂O)",
        "description": (
            "A high-phosphorus complex NPK fertilizer with moderate nitrogen and potassium, "
            "commonly chosen as a basal dressing when phosphorus demand is high."
        ),
        "guidance": (
            "Verify exact application rates with a recent soil test and local agricultural officer. "
            "Incorporate evenly into the soil during land preparation or basal placement."
        ),
    },
    "17-17-17": {
        "full_name": "NPK Complex 17-17-17",
        "npk_ratio": "17-17-17",
        "nutrient_summary": "17% Nitrogen (N) | 17% Phosphorus (P₂O₅) | 17% Potassium (K₂O)",
        "description": (
            "A balanced three-nutrient complex fertilizer providing equal parts nitrogen, phosphorus, "
            "and potassium."
        ),
        "guidance": (
            "Suitable only when a balanced NPK input matches your soil test findings. Check crop stage "
            "requirements and follow local extension advice for exact per-acre quantities."
        ),
    },
    "10-26-26": {
        "full_name": "NPK Complex 10-26-26",
        "npk_ratio": "10-26-26",
        "nutrient_summary": "10% Nitrogen (N) | 26% Phosphorus (P₂O₅) | 26% Potassium (K₂O)",
        "description": (
            "A complex NPK fertilizer rich in phosphorus and potassium with lower nitrogen, "
            "typically used where P and K supply are prioritized over N."
        ),
        "guidance": (
            "Confirm actual soil P and K needs via lab testing before application. Follow label safety "
            "instructions and consult a local agronomist for split-dose timing if additional nitrogen is needed."
        ),
    },
}


def _get_fertilizer_info(name: str) -> dict:
    return FERTILIZER_INFO.get(
        str(name).strip(),
        {
            "full_name": str(name),
            "npk_ratio": "See product label",
            "nutrient_summary": "Nutrient breakdown available on the fertilizer manufacturer label.",
            "description": "Selected by the trained machine learning model from your submitted soil and crop values.",
            "guidance": "Verify exact product choice and application dosage with a local soil test and agricultural advisor.",
        },
    )


@login_required
def recommend_fertilizer(request):
    """Display the soil/crop/climate form and run ML fertilizer prediction on valid POST."""
    if request.method == "POST":
        form = FertilizerRecommendationForm(request.POST)
        if form.is_valid():
            data = form.cleaned_data
            try:
                prediction = predict_fertilizer(
                    temperature=data["temperature"],
                    humidity=data["humidity"],
                    moisture=data["moisture"],
                    nitrogen=data["nitrogen"],
                    phosphorus=data["phosphorus"],
                    potassium=data["potassium"],
                    soil_type=data["soil_type"],
                    crop_type=data["crop_type"],
                    top_n=3,
                )
            except FertilizerModelNotAvailableError as exc:
                logger.error("Fertilizer recommendation model unavailable: %s", exc)
                messages.error(
                    request,
                    "The fertilizer recommendation model is currently unavailable. Please contact the administrator.",
                )
                return render(request, "fertilizer_recommendation/form.html", {"form": form})

            record = FertilizerRecommendation.objects.create(
                farmer=request.user,
                temperature=data["temperature"],
                humidity=data["humidity"],
                moisture=data["moisture"],
                nitrogen=data["nitrogen"],
                phosphorus=data["phosphorus"],
                potassium=data["potassium"],
                soil_type=data["soil_type"],
                crop_type=data["crop_type"],
                predicted_fertilizer=prediction["predicted_fertilizer"],
                model_used=prediction["model_name"],
                top_predictions=prediction["top_predictions"],
            )

            messages.success(
                request,
                f"Recommendation ready: {prediction['predicted_fertilizer']} is the top match for your inputs.",
            )
            return redirect("fertilizer_recommendation:result", pk=record.pk)
    else:
        form = FertilizerRecommendationForm()

    recent_count = FertilizerRecommendation.objects.filter(farmer=request.user).count()
    return render(
        request,
        "fertilizer_recommendation/form.html",
        {
            "form": form,
            "recent_count": recent_count,
        },
    )


@login_required
def fertilizer_result(request, pk: int):
    """Display one saved fertilizer recommendation belonging strictly to the logged-in farmer."""
    record = get_object_or_404(FertilizerRecommendation, pk=pk, farmer=request.user)

    numeric_kwargs = {
        "temperature": record.temperature,
        "humidity": record.humidity,
        "moisture": record.moisture,
        "nitrogen": record.nitrogen,
        "phosphorus": record.phosphorus,
        "potassium": record.potassium,
    }

    range_warnings: list[dict] = []
    match_explanation = None
    try:
        range_warnings = check_fertilizer_input_ranges(**numeric_kwargs)
        match_explanation = explain_fertilizer_match(
            record.predicted_fertilizer, **numeric_kwargs
        )
    except FertilizerModelNotAvailableError as exc:
        logger.warning("Could not load fertilizer metadata for warnings/explanation: %s", exc)

    alt_cards = []
    for slot_number, pred in enumerate(record.alternative_predictions, start=1):
        fert_name = pred.get("fertilizer", "")
        alt_info = _get_fertilizer_info(fert_name)
        alt_explanation = None
        try:
            alt_explanation = explain_fertilizer_match(fert_name, **numeric_kwargs)
        except FertilizerModelNotAvailableError:
            pass
        alt_cards.append(
            {
                "heading": f"Alternative {slot_number}",
                "rank": slot_number + 1,
                "fertilizer": fert_name,
                "npk_ratio": alt_info["npk_ratio"],
                "probability_percent": pred.get("probability_percent"),
                "description": alt_info["description"],
                "explanation": alt_explanation,
            }
        )

    context = {
        "record": record,
        "fert_info": _get_fertilizer_info(record.predicted_fertilizer),
        "match_explanation": match_explanation,
        "top_probability": record.top_probability,
        "alt_cards": alt_cards,
        "has_saved_probabilities": bool(record.top_predictions),
        "is_low_confidence": record.is_low_confidence,
        "low_confidence_threshold": int(LOW_CONFIDENCE_THRESHOLD),
        "range_warnings": range_warnings,
    }
    return render(request, "fertilizer_recommendation/result.html", context)


@login_required
def fertilizer_history(request):
    """List previous fertilizer recommendations for the logged-in farmer only."""
    records = FertilizerRecommendation.objects.filter(farmer=request.user)
    return render(
        request,
        "fertilizer_recommendation/history.html",
        {"records": records},
    )

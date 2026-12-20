import logging

from django.contrib import messages
from django.contrib.auth.decorators import login_required
from django.shortcuts import get_object_or_404, redirect, render

from ml.disease_predictor import (
    LOW_CONFIDENCE_THRESHOLD,
    DiseaseModelNotAvailableError,
    InvalidImageError,
    get_supported_classes,
    predict_disease,
)

from .disease_info import get_disease_info
from .forms import MAX_UPLOAD_SIZE_MB, DiseaseUploadForm
from .models import DiseaseDetection

logger = logging.getLogger(__name__)


def _supported_crops_summary() -> list[str]:
    """Return sorted unique crop names supported by the loaded ONNX model."""
    try:
        classes = get_supported_classes()
        return sorted({str(c.get("crop", "")).strip() for c in classes if c.get("crop")})
    except DiseaseModelNotAvailableError:
        return []


@login_required
def detect_disease(request):
    """Display the leaf upload form and run ONNX ResNet50 disease prediction on valid POST."""
    if request.method == "POST":
        form = DiseaseUploadForm(request.POST, request.FILES)
        if form.is_valid():
            uploaded_image = form.cleaned_data["image"]
            try:
                uploaded_image.seek(0)
                prediction = predict_disease(uploaded_image, top_n=3)
            except InvalidImageError as exc:
                logger.warning("Invalid image passed to predictor: %s", exc)
                form.add_error(
                    "image",
                    "The uploaded file could not be processed as an image. Please upload another JPG, PNG, or WEBP leaf photo.",
                )
            except DiseaseModelNotAvailableError as exc:
                logger.error("Disease detection model unavailable: %s", exc)
                messages.error(
                    request,
                    "The plant disease detection model is currently unavailable. Please contact the administrator.",
                )
            else:
                # Rewind stream after inference so ImageField saves the full image cleanly
                uploaded_image.seek(0)
                record = DiseaseDetection.objects.create(
                    farmer=request.user,
                    image=uploaded_image,
                    raw_label=prediction["raw_label"],
                    predicted_crop=prediction["crop"],
                    predicted_disease=prediction["disease"],
                    is_healthy=prediction["is_healthy"],
                    confidence_score=prediction["confidence_percent"],
                    top_predictions=prediction["top_predictions"],
                    model_used=prediction["model_name"],
                )
                if prediction["is_healthy"]:
                    messages.success(
                        request,
                        f"Scan complete: {prediction['crop']} leaf appears healthy.",
                    )
                else:
                    messages.success(
                        request,
                        f"Scan complete: {prediction['crop']} — {prediction['disease']} detected.",
                    )
                return redirect("disease_detection:result", pk=record.pk)
    else:
        form = DiseaseUploadForm()

    recent_count = DiseaseDetection.objects.filter(farmer=request.user).count()
    return render(
        request,
        "disease_detection/form.html",
        {
            "form": form,
            "recent_count": recent_count,
            "max_upload_mb": MAX_UPLOAD_SIZE_MB,
            "supported_crops": _supported_crops_summary(),
        },
    )


@login_required
def detection_result(request, pk: int):
    """Display one saved disease scan belonging strictly to the logged-in farmer."""
    record = get_object_or_404(DiseaseDetection, pk=pk, farmer=request.user)
    info = get_disease_info(record.raw_label)

    context = {
        "record": record,
        "disease_info": info,
        "top_predictions": record.top_predictions if isinstance(record.top_predictions, list) else [],
        "alternatives": record.alternative_predictions,
        "is_low_confidence": record.is_low_confidence,
        "low_confidence_threshold": int(LOW_CONFIDENCE_THRESHOLD),
    }
    return render(request, "disease_detection/result.html", context)


@login_required
def detection_history(request):
    """List previous disease scans for the logged-in farmer only."""
    records = DiseaseDetection.objects.filter(farmer=request.user)
    return render(
        request,
        "disease_detection/history.html",
        {"records": records},
    )

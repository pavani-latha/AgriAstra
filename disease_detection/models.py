import uuid
from pathlib import Path

from django.conf import settings
from django.db import models
from django.utils import timezone

from ml.disease_predictor import LOW_CONFIDENCE_THRESHOLD


def disease_scan_upload_path(instance, filename: str) -> str:
    """Store uploaded leaf images under safe UUID filenames grouped by year/month."""
    ext = Path(filename).suffix.lower()
    if ext not in {".jpg", ".jpeg", ".png", ".webp"}:
        ext = ".jpg"
    now = timezone.localtime(timezone.now())
    return f"disease_scans/{now:%Y/%m}/{uuid.uuid4().hex}{ext}"


class DiseaseDetection(models.Model):
    """Stores each plant leaf disease detection result for a logged-in farmer."""

    farmer = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.CASCADE,
        related_name="disease_detections",
    )
    image = models.ImageField(upload_to=disease_scan_upload_path)
    raw_label = models.CharField(max_length=128)
    predicted_crop = models.CharField(max_length=80)
    predicted_disease = models.CharField(max_length=128)
    is_healthy = models.BooleanField(default=False)
    confidence_score = models.FloatField(
        help_text="Actual model softmax probability percentage (0–100)"
    )
    top_predictions = models.JSONField(
        default=list,
        blank=True,
        help_text="Top predicted classes and actual model softmax probability percentages",
    )
    model_used = models.CharField(max_length=80, blank=True, default="")
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]
        indexes = [
            models.Index(fields=["farmer", "-created_at"]),
        ]

    def __str__(self) -> str:
        return (
            f"{self.farmer.username} -> {self.predicted_crop}: "
            f"{self.predicted_disease} ({self.created_at:%Y-%m-%d})"
        )

    @property
    def is_low_confidence(self) -> bool:
        return self.confidence_score < LOW_CONFIDENCE_THRESHOLD

    @property
    def alternative_predictions(self) -> list[dict]:
        """Return up to 2 unique persisted non-top predictions."""
        if not isinstance(self.top_predictions, list):
            return []
        seen = {self.raw_label}
        alts: list[dict] = []
        for item in self.top_predictions:
            if not isinstance(item, dict):
                continue
            raw = item.get("raw_label")
            if not raw or raw in seen:
                continue
            seen.add(raw)
            alts.append(item)
            if len(alts) >= 2:
                break
        return alts

    @property
    def display_title(self) -> str:
        if self.is_healthy:
            return f"{self.predicted_crop} — Healthy Leaf"
        return f"{self.predicted_crop} — {self.predicted_disease}"

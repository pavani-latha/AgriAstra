from django.conf import settings
from django.db import models

from ml.crop_predictor import LOW_CONFIDENCE_THRESHOLD, format_crop_name


class CropRecommendation(models.Model):
    """Stores each crop prediction made by a logged-in farmer."""

    farmer = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.CASCADE,
        related_name="crop_recommendations",
    )
    nitrogen = models.FloatField(help_text="Nitrogen (N) content ratio")
    phosphorus = models.FloatField(help_text="Phosphorus (P) content ratio")
    potassium = models.FloatField(help_text="Potassium (K) content ratio")
    temperature = models.FloatField(help_text="Temperature in °C")
    humidity = models.FloatField(help_text="Relative humidity in %")
    ph = models.FloatField(help_text="Soil pH (0–14)")
    rainfall = models.FloatField(help_text="Rainfall in mm")
    predicted_crop = models.CharField(max_length=64)
    model_used = models.CharField(max_length=64, blank=True, default="")
    top_predictions = models.JSONField(
        default=list,
        blank=True,
        help_text="Top predicted crop classes and actual model probability percentages",
    )
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]
        indexes = [
            models.Index(fields=["farmer", "-created_at"]),
        ]

    def __str__(self) -> str:
        return f"{self.farmer.username} -> {self.crop_display_name} ({self.created_at:%Y-%m-%d})"

    @property
    def crop_display_name(self) -> str:
        return format_crop_name(self.predicted_crop)

    @property
    def top_probability(self) -> float | None:
        """Return saved probability percentage for the predicted crop, if available."""
        if not isinstance(self.top_predictions, list):
            return None
        for item in self.top_predictions:
            if isinstance(item, dict) and item.get("crop") == self.predicted_crop:
                prob = item.get("probability_percent")
                if prob is not None:
                    return float(prob)
        return None

    @property
    def alternative_predictions(self) -> list[dict]:
        """Return up to 2 unique persisted alternative predictions with real probabilities."""
        if not isinstance(self.top_predictions, list):
            return []
        seen = {self.predicted_crop}
        alts: list[dict] = []
        for item in self.top_predictions:
            if not isinstance(item, dict):
                continue
            crop = item.get("crop")
            if not crop or crop in seen:
                continue
            seen.add(crop)
            alts.append(item)
            if len(alts) >= 2:
                break
        return alts

    @property
    def alternative_1(self) -> dict | None:
        alts = self.alternative_predictions
        return alts[0] if len(alts) >= 1 else None

    @property
    def alternative_2(self) -> dict | None:
        alts = self.alternative_predictions
        return alts[1] if len(alts) >= 2 else None

    @property
    def is_low_confidence(self) -> bool:
        """Return True when the persisted top class probability is below threshold."""
        prob = self.top_probability
        return prob is not None and prob < LOW_CONFIDENCE_THRESHOLD

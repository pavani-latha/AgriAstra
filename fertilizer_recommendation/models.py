from django.conf import settings
from django.db import models

from ml.fertilizer_predictor import LOW_CONFIDENCE_THRESHOLD


class FertilizerRecommendation(models.Model):
    """Stores each fertilizer recommendation generated for a logged-in farmer."""

    farmer = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.CASCADE,
        related_name="fertilizer_recommendations",
    )
    temperature = models.FloatField(help_text="Temperature in °C")
    humidity = models.FloatField(help_text="Relative humidity in %")
    moisture = models.FloatField(help_text="Soil moisture in %")
    nitrogen = models.FloatField(help_text="Nitrogen (N) value")
    phosphorus = models.FloatField(help_text="Phosphorus (P) value")
    potassium = models.FloatField(help_text="Potassium (K) value")
    soil_type = models.CharField(max_length=64)
    crop_type = models.CharField(max_length=64)
    predicted_fertilizer = models.CharField(max_length=64)
    model_used = models.CharField(max_length=64, blank=True, default="")
    top_predictions = models.JSONField(
        default=list,
        blank=True,
        help_text="Top predicted fertilizer classes and actual model probability percentages",
    )
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]
        indexes = [
            models.Index(fields=["farmer", "-created_at"]),
        ]

    def __str__(self) -> str:
        return (
            f"{self.farmer.username} -> {self.predicted_fertilizer} "
            f"({self.crop_type}, {self.created_at:%Y-%m-%d})"
        )

    @property
    def top_probability(self) -> float | None:
        """Return saved probability percentage for the predicted fertilizer, if present."""
        if not isinstance(self.top_predictions, list):
            return None
        for item in self.top_predictions:
            if isinstance(item, dict) and item.get("fertilizer") == self.predicted_fertilizer:
                prob = item.get("probability_percent")
                if prob is not None:
                    return float(prob)
        return None

    @property
    def alternative_predictions(self) -> list[dict]:
        """Return up to 2 unique persisted alternative fertilizers with real probabilities."""
        if not isinstance(self.top_predictions, list):
            return []
        seen = {self.predicted_fertilizer}
        alts: list[dict] = []
        for item in self.top_predictions:
            if not isinstance(item, dict):
                continue
            fert = item.get("fertilizer")
            if not fert or fert in seen:
                continue
            seen.add(fert)
            alts.append(item)
            if len(alts) >= 2:
                break
        return alts

    @property
    def is_low_confidence(self) -> bool:
        prob = self.top_probability
        return prob is not None and prob < LOW_CONFIDENCE_THRESHOLD

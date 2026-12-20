from django.contrib import admin

from .models import FertilizerRecommendation


@admin.register(FertilizerRecommendation)
class FertilizerRecommendationAdmin(admin.ModelAdmin):
    list_display = (
        "farmer",
        "predicted_fertilizer",
        "crop_type",
        "soil_type",
        "nitrogen",
        "phosphorus",
        "potassium",
        "temperature",
        "humidity",
        "moisture",
        "model_used",
        "created_at",
    )
    list_filter = ("predicted_fertilizer", "soil_type", "crop_type", "model_used", "created_at")
    search_fields = ("farmer__username", "predicted_fertilizer", "crop_type", "soil_type")
    readonly_fields = ("created_at",)

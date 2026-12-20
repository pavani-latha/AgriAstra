from django.contrib import admin

from .models import CropRecommendation


@admin.register(CropRecommendation)
class CropRecommendationAdmin(admin.ModelAdmin):
    list_display = (
        "farmer",
        "predicted_crop",
        "nitrogen",
        "phosphorus",
        "potassium",
        "temperature",
        "humidity",
        "ph",
        "rainfall",
        "model_used",
        "created_at",
    )
    list_filter = ("predicted_crop", "model_used", "created_at")
    search_fields = ("farmer__username", "predicted_crop")
    readonly_fields = ("created_at",)

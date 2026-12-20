from django.contrib import admin

from .models import DiseaseDetection


@admin.register(DiseaseDetection)
class DiseaseDetectionAdmin(admin.ModelAdmin):
    list_display = (
        "farmer",
        "predicted_crop",
        "predicted_disease",
        "is_healthy",
        "confidence_score",
        "model_used",
        "created_at",
    )
    list_filter = ("is_healthy", "predicted_crop", "model_used", "created_at")
    search_fields = ("farmer__username", "predicted_crop", "predicted_disease", "raw_label")
    readonly_fields = ("created_at",)

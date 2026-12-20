from django.contrib import admin

from .models import FarmerProfile


@admin.register(FarmerProfile)
class FarmerProfileAdmin(admin.ModelAdmin):
    list_display = (
        "user",
        "phone_number",
        "farm_name",
        "location",
        "soil_type",
        "land_size",
        "land_unit",
        "updated_at",
    )
    list_filter = ("soil_type", "land_unit", "updated_at")
    search_fields = (
        "user__username",
        "user__first_name",
        "user__last_name",
        "user__email",
        "phone_number",
        "farm_name",
        "location",
        "preferred_crops",
    )
    readonly_fields = ("created_at", "updated_at")

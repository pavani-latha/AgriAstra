import uuid
from pathlib import Path

from django.conf import settings
from django.db import models
from django.utils import timezone


SOIL_TYPE_CHOICES = [
    ("Black", "Black"),
    ("Clayey", "Clayey"),
    ("Loamy", "Loamy"),
    ("Red", "Red"),
    ("Sandy", "Sandy"),
    ("Alluvial", "Alluvial"),
    ("Silt", "Silt"),
    ("Peaty", "Peaty"),
    ("Other", "Other"),
]

LAND_UNIT_CHOICES = [
    ("acres", "Acres"),
    ("hectares", "Hectares"),
]


def profile_picture_upload_path(instance, filename: str) -> str:
    """Store uploaded profile pictures under safe UUID filenames grouped by year/month."""
    ext = Path(filename).suffix.lower()
    if ext not in {".jpg", ".jpeg", ".png", ".webp"}:
        ext = ".jpg"
    now = timezone.localtime(timezone.now())
    return f"profile_pictures/{now:%Y/%m}/{uuid.uuid4().hex}{ext}"


class FarmerProfile(models.Model):
    """Stores personal and farm details linked one-to-one with Django's User model."""

    user = models.OneToOneField(
        settings.AUTH_USER_MODEL,
        on_delete=models.CASCADE,
        related_name="farmer_profile",
    )
    profile_picture = models.ImageField(
        upload_to=profile_picture_upload_path,
        blank=True,
        null=True,
    )
    phone_number = models.CharField(max_length=20, blank=True, default="")
    bio = models.TextField(max_length=500, blank=True, default="")
    farm_name = models.CharField(max_length=120, blank=True, default="")
    location = models.CharField(max_length=160, blank=True, default="")
    land_size = models.DecimalField(
        max_digits=8,
        decimal_places=2,
        null=True,
        blank=True,
        help_text="Total cultivated land size",
    )
    land_unit = models.CharField(
        max_length=16,
        choices=LAND_UNIT_CHOICES,
        default="acres",
    )
    soil_type = models.CharField(
        max_length=32,
        choices=SOIL_TYPE_CHOICES,
        blank=True,
        default="",
    )
    preferred_crops = models.CharField(
        max_length=300,
        blank=True,
        default="",
        help_text="Comma-separated list of preferred crops",
    )
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ["user__username"]
        verbose_name = "Farmer Profile"
        verbose_name_plural = "Farmer Profiles"

    def __str__(self) -> str:
        return f"Profile: {self.user.username}"

    @property
    def display_name(self) -> str:
        full_name = self.user.get_full_name().strip()
        return full_name or self.user.username

    @property
    def initials(self) -> str:
        first = (self.user.first_name or "").strip()
        last = (self.user.last_name or "").strip()
        if first and last:
            return f"{first[0]}{last[0]}".upper()
        if first:
            return first[:2].upper()
        return (self.user.username or "F")[:2].upper()

    @property
    def preferred_crops_list(self) -> list[str]:
        if not self.preferred_crops:
            return []
        return [crop.strip() for crop in self.preferred_crops.split(",") if crop.strip()]

    @property
    def formatted_land_size(self) -> str:
        if self.land_size is None:
            return ""
        text = f"{self.land_size:f}".rstrip("0").rstrip(".")
        return f"{text} {self.get_land_unit_display()}"

    @property
    def completion_percent(self) -> int:
        checks = [
            bool((self.user.first_name or "").strip()),
            bool((self.user.last_name or "").strip()),
            bool((self.user.email or "").strip()),
            bool((self.phone_number or "").strip()),
            bool(self.profile_picture),
            bool((self.farm_name or "").strip()),
            bool((self.location or "").strip()),
            self.land_size is not None,
            bool((self.soil_type or "").strip()),
            bool(self.preferred_crops_list),
        ]
        return int(round((sum(checks) / len(checks)) * 100))

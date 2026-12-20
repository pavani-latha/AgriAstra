import re
from decimal import Decimal
from pathlib import Path

from django import forms
from django.contrib.auth import get_user_model
from django.core.exceptions import ValidationError
from PIL import Image, UnidentifiedImageError

from .models import FarmerProfile, LAND_UNIT_CHOICES, SOIL_TYPE_CHOICES

User = get_user_model()

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}
MAX_UPLOAD_SIZE_MB = 3
MAX_UPLOAD_SIZE_BYTES = MAX_UPLOAD_SIZE_MB * 1024 * 1024
MIN_DIMENSION = 64
MAX_PIXELS = 16_000_000
MAX_LAND_SIZE = Decimal("100000.00")
MAX_CROPS_COUNT = 15

PHONE_PATTERN = re.compile(r"^\+?[0-9][0-9\s\-()]{6,18}$")


class UserPersonalDetailsForm(forms.ModelForm):
    """Updates basic personal fields stored on Django's built-in User model."""

    first_name = forms.CharField(
        label="First Name",
        max_length=150,
        required=False,
        widget=forms.TextInput(
            attrs={
                "class": "form-control",
                "placeholder": "Enter your first name",
                "autocomplete": "given-name",
            }
        ),
    )
    last_name = forms.CharField(
        label="Last Name",
        max_length=150,
        required=False,
        widget=forms.TextInput(
            attrs={
                "class": "form-control",
                "placeholder": "Enter your last name",
                "autocomplete": "family-name",
            }
        ),
    )
    email = forms.EmailField(
        label="Email Address",
        max_length=254,
        required=False,
        widget=forms.EmailInput(
            attrs={
                "class": "form-control",
                "placeholder": "farmer@example.com",
                "autocomplete": "email",
            }
        ),
    )

    class Meta:
        model = User
        fields = ("first_name", "last_name", "email")

    def clean_first_name(self) -> str:
        return (self.cleaned_data.get("first_name") or "").strip()

    def clean_last_name(self) -> str:
        return (self.cleaned_data.get("last_name") or "").strip()

    def clean_email(self) -> str:
        return (self.cleaned_data.get("email") or "").strip().lower()


class FarmerProfileForm(forms.ModelForm):
    """Validates profile picture uploads, personal contact info, and farm details."""

    # Use FileField so size and extension checks run before Pillow parses bytes.
    profile_picture = forms.FileField(
        label="Profile Picture",
        required=False,
        help_text=f"JPG, JPEG, PNG, or WEBP • Max {MAX_UPLOAD_SIZE_MB} MB • Min {MIN_DIMENSION}×{MIN_DIMENSION} px.",
        widget=forms.FileInput(
            attrs={
                "class": "form-control d-none",
                "id": "profilePictureInput",
                "accept": ".jpg,.jpeg,.png,.webp,image/jpeg,image/png,image/webp",
            }
        ),
    )
    remove_profile_picture = forms.BooleanField(
        label="Remove current profile picture",
        required=False,
        widget=forms.CheckboxInput(
            attrs={
                "class": "form-check-input",
                "id": "removeProfilePicture",
            }
        ),
    )
    phone_number = forms.CharField(
        label="Phone Number",
        max_length=20,
        required=False,
        help_text="Optional contact number (7–20 digits, spaces, hyphens, or + code).",
        widget=forms.TextInput(
            attrs={
                "class": "form-control",
                "placeholder": "+91 98765 43210",
                "autocomplete": "tel",
            }
        ),
    )
    bio = forms.CharField(
        label="Short Bio",
        max_length=500,
        required=False,
        help_text="Optional note about your farming background (up to 500 characters).",
        widget=forms.Textarea(
            attrs={
                "class": "form-control",
                "rows": 3,
                "placeholder": "Tell us a little about your farm and experience...",
                "maxlength": 500,
            }
        ),
    )
    farm_name = forms.CharField(
        label="Farm Name",
        max_length=120,
        required=False,
        widget=forms.TextInput(
            attrs={
                "class": "form-control",
                "placeholder": "e.g., Green Valley Farm",
            }
        ),
    )
    location = forms.CharField(
        label="Farm Location",
        max_length=160,
        required=False,
        help_text="Village, town, district, or state.",
        widget=forms.TextInput(
            attrs={
                "class": "form-control",
                "placeholder": "e.g., Guntur, Andhra Pradesh",
            }
        ),
    )
    land_size = forms.DecimalField(
        label="Land Size",
        required=False,
        min_value=Decimal("0.01"),
        max_value=MAX_LAND_SIZE,
        max_digits=8,
        decimal_places=2,
        help_text="Total cultivated area (must be greater than 0).",
        widget=forms.NumberInput(
            attrs={
                "class": "form-control",
                "step": "0.01",
                "min": "0.01",
                "max": "100000",
                "placeholder": "e.g., 5.5",
            }
        ),
    )
    land_unit = forms.ChoiceField(
        label="Land Unit",
        choices=LAND_UNIT_CHOICES,
        widget=forms.Select(attrs={"class": "form-select"}),
    )
    soil_type = forms.ChoiceField(
        label="Primary Soil Type",
        required=False,
        choices=[("", "Select soil type")] + SOIL_TYPE_CHOICES,
        widget=forms.Select(attrs={"class": "form-select"}),
    )
    preferred_crops = forms.CharField(
        label="Preferred Crops",
        max_length=300,
        required=False,
        help_text=f"Separate multiple crops with commas (up to {MAX_CROPS_COUNT} crops).",
        widget=forms.TextInput(
            attrs={
                "class": "form-control",
                "placeholder": "e.g., Rice, Cotton, Tomato",
            }
        ),
    )

    class Meta:
        model = FarmerProfile
        fields = (
            "profile_picture",
            "phone_number",
            "bio",
            "farm_name",
            "location",
            "land_size",
            "land_unit",
            "soil_type",
            "preferred_crops",
        )

    def clean_profile_picture(self):
        # Only validate and return a newly uploaded file; never re-process existing FieldFile instances.
        upload = self.files.get("profile_picture")
        if not upload:
            return None

        if upload.size > MAX_UPLOAD_SIZE_BYTES:
            size_mb = upload.size / (1024 * 1024)
            raise ValidationError(
                f"Image file is too large ({size_mb:.1f} MB). Maximum allowed size is {MAX_UPLOAD_SIZE_MB} MB."
            )

        ext = Path(upload.name).suffix.lower()
        if ext not in ALLOWED_EXTENSIONS:
            raise ValidationError(
                "Unsupported file format. Please upload a JPG, JPEG, PNG, or WEBP image."
            )

        try:
            upload.seek(0)
            with Image.open(upload) as img:
                img_format = (img.format or "").upper()
                width, height = img.size
                img.verify()
        except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
            raise ValidationError(
                "The uploaded file is corrupted or not a valid image. Please upload another photo."
            )
        finally:
            upload.seek(0)

        if img_format not in ALLOWED_FORMATS:
            raise ValidationError(
                "Unsupported image content. Only real JPEG, PNG, and WEBP images are accepted."
            )

        if width < MIN_DIMENSION or height < MIN_DIMENSION:
            raise ValidationError(
                f"Image resolution is too small ({width}×{height} px). Please upload a photo at least {MIN_DIMENSION}×{MIN_DIMENSION} px."
            )

        if width * height > MAX_PIXELS:
            raise ValidationError(
                "Image dimensions are too large. Please resize the photo and try again."
            )

        return upload

    def clean_phone_number(self) -> str:
        phone = (self.cleaned_data.get("phone_number") or "").strip()
        if not phone:
            return ""
        digits_only = re.sub(r"\D", "", phone)
        if not PHONE_PATTERN.match(phone) or not (7 <= len(digits_only) <= 15):
            raise ValidationError(
                "Please enter a valid phone number (7–15 digits)."
            )
        return phone

    def clean_bio(self) -> str:
        return (self.cleaned_data.get("bio") or "").strip()

    def clean_farm_name(self) -> str:
        return (self.cleaned_data.get("farm_name") or "").strip()

    def clean_location(self) -> str:
        return (self.cleaned_data.get("location") or "").strip()

    def clean_preferred_crops(self) -> str:
        raw = (self.cleaned_data.get("preferred_crops") or "").strip()
        if not raw:
            return ""

        crops: list[str] = []
        seen: set[str] = set()
        for piece in raw.split(","):
            crop = " ".join(piece.split()).strip()
            if not crop:
                continue
            if len(crop) > 40:
                raise ValidationError(
                    "Each crop name must be 40 characters or fewer."
                )
            key = crop.lower()
            if key not in seen:
                seen.add(key)
                crops.append(crop)

        if len(crops) > MAX_CROPS_COUNT:
            raise ValidationError(
                f"Please list at most {MAX_CROPS_COUNT} preferred crops."
            )

        normalized = ", ".join(crops)
        if len(normalized) > 300:
            raise ValidationError(
                "Preferred crops list is too long (maximum 300 characters)."
            )
        return normalized

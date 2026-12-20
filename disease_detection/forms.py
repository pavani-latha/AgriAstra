from pathlib import Path

from django import forms
from django.core.exceptions import ValidationError
from PIL import Image, UnidentifiedImageError

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}
MAX_UPLOAD_SIZE_MB = 5
MAX_UPLOAD_SIZE_BYTES = MAX_UPLOAD_SIZE_MB * 1024 * 1024
MIN_DIMENSION = 32
MAX_PIXELS = 25_000_000


class DiseaseUploadForm(forms.Form):
    """Validates uploaded plant leaf images before ONNX ResNet50 inference."""

    # Use FileField so size and extension checks run before Pillow parses image bytes.
    image = forms.FileField(
        label="Plant Leaf Photograph",
        help_text=f"Supported formats: JPG, JPEG, PNG, WEBP. Maximum size: {MAX_UPLOAD_SIZE_MB} MB.",
        widget=forms.ClearableFileInput(
            attrs={
                "class": "form-control d-none",
                "id": "leafImageInput",
                "accept": ".jpg,.jpeg,.png,.webp,image/jpeg,image/png,image/webp",
            }
        ),
    )

    def clean_image(self):
        upload = self.cleaned_data.get("image")
        if not upload:
            raise ValidationError("Please select a plant leaf image to scan.")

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
                "The uploaded file is corrupted or not a valid image. Please upload a clear leaf photo."
            )
        finally:
            upload.seek(0)

        if img_format not in ALLOWED_FORMATS:
            raise ValidationError(
                "Unsupported image content. Only real JPEG, PNG, and WEBP images are accepted."
            )

        if width < MIN_DIMENSION or height < MIN_DIMENSION:
            raise ValidationError(
                f"Image resolution is too small ({width}×{height} px). Please upload a clearer photo (at least {MIN_DIMENSION}×{MIN_DIMENSION} px)."
            )

        if width * height > MAX_PIXELS:
            raise ValidationError(
                "Image dimensions are too large. Please resize the photo and try again."
            )

        return upload

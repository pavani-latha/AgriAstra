import re

from django import forms
from django.core.exceptions import ValidationError

CONTROL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f]")
VALID_LOCATION_CHAR_RE = re.compile(r"^[\w\s,.'\-()]+$", re.UNICODE)


class LocationSearchForm(forms.Form):
    """Validates village, town, or city weather search queries."""

    location = forms.CharField(
        label="Search Location",
        max_length=120,
        required=True,
        error_messages={
            "required": "Please enter a village, town, or city name.",
            "max_length": "Location name must be 120 characters or fewer.",
        },
        widget=forms.TextInput(
            attrs={
                "class": "form-control form-control-lg weather-search-input",
                "placeholder": "Enter village, town, or city (e.g., Guntur, Pune, Nashik)",
                "autocomplete": "off",
                "aria-label": "Village, town, or city name",
            }
        ),
    )

    def clean_location(self) -> str:
        raw = self.cleaned_data.get("location") or ""
        cleaned = " ".join(raw.split()).strip(" ,")
        if len(cleaned) < 2:
            raise ValidationError("Please enter at least 2 characters for the location name.")
        if CONTROL_CHAR_RE.search(cleaned):
            raise ValidationError("Location name contains invalid characters.")
        if not any(ch.isalpha() for ch in cleaned):
            raise ValidationError("Please enter a valid village, town, or city name containing letters.")
        if not VALID_LOCATION_CHAR_RE.match(cleaned):
            raise ValidationError(
                "Please use only letters, numbers, spaces, commas, hyphens, or periods."
            )
        return cleaned

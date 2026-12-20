from django import forms

from ml.fertilizer_predictor import (
    FertilizerModelNotAvailableError,
    get_supported_categories,
)

DEFAULT_SOIL_TYPES = ["Black", "Clayey", "Loamy", "Red", "Sandy"]
DEFAULT_CROP_TYPES = [
    "Barley",
    "Cotton",
    "Ground Nuts",
    "Maize",
    "Millets",
    "Oil seeds",
    "Paddy",
    "Pulses",
    "Sugarcane",
    "Tobacco",
    "Wheat",
]


def _load_choices() -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    try:
        cats = get_supported_categories()
        soils = cats.get("soil_types") or DEFAULT_SOIL_TYPES
        crops = cats.get("crop_types") or DEFAULT_CROP_TYPES
    except FertilizerModelNotAvailableError:
        soils = DEFAULT_SOIL_TYPES
        crops = DEFAULT_CROP_TYPES

    soil_choices = [("", "Select soil type")] + [(s, s) for s in soils]
    crop_choices = [("", "Select crop type")] + [(c, c) for c in crops]
    return soil_choices, crop_choices


class FertilizerRecommendationForm(forms.Form):
    """Validates the eight soil, nutrient, crop, and weather inputs."""

    soil_type = forms.ChoiceField(
        label="Soil Type",
        choices=(),
        help_text="Primary soil texture in your field.",
        widget=forms.Select(attrs={"class": "form-select"}),
    )
    crop_type = forms.ChoiceField(
        label="Crop Type",
        choices=(),
        help_text="Crop currently grown or planned for this field.",
        widget=forms.Select(attrs={"class": "form-select"}),
    )
    nitrogen = forms.FloatField(
        label="Nitrogen (N)",
        min_value=0,
        max_value=200,
        help_text="Nitrogen value (dataset range: 4–42).",
        widget=forms.NumberInput(
            attrs={
                "class": "form-control",
                "placeholder": "e.g. 37",
                "step": "any",
                "min": "0",
                "max": "200",
            }
        ),
    )
    phosphorus = forms.FloatField(
        label="Phosphorus (P)",
        min_value=0,
        max_value=200,
        help_text="Phosphorus value (dataset range: 0–42).",
        widget=forms.NumberInput(
            attrs={
                "class": "form-control",
                "placeholder": "e.g. 18",
                "step": "any",
                "min": "0",
                "max": "200",
            }
        ),
    )
    potassium = forms.FloatField(
        label="Potassium (K)",
        min_value=0,
        max_value=200,
        help_text="Potassium value (dataset range: 0–19).",
        widget=forms.NumberInput(
            attrs={
                "class": "form-control",
                "placeholder": "e.g. 0",
                "step": "any",
                "min": "0",
                "max": "200",
            }
        ),
    )
    temperature = forms.FloatField(
        label="Temperature (°C)",
        min_value=-5,
        max_value=60,
        help_text="Average field temperature in °C (dataset range: 25–38 °C).",
        widget=forms.NumberInput(
            attrs={
                "class": "form-control",
                "placeholder": "e.g. 28",
                "step": "any",
                "min": "-5",
                "max": "60",
            }
        ),
    )
    humidity = forms.FloatField(
        label="Humidity (%)",
        min_value=0,
        max_value=100,
        help_text="Relative air humidity percentage (dataset range: 50–72%).",
        widget=forms.NumberInput(
            attrs={
                "class": "form-control",
                "placeholder": "e.g. 58",
                "step": "any",
                "min": "0",
                "max": "100",
            }
        ),
    )
    moisture = forms.FloatField(
        label="Soil Moisture (%)",
        min_value=0,
        max_value=100,
        help_text="Soil moisture reading percentage (dataset range: 25–65%).",
        widget=forms.NumberInput(
            attrs={
                "class": "form-control",
                "placeholder": "e.g. 42",
                "step": "any",
                "min": "0",
                "max": "100",
            }
        ),
    )

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        soil_choices, crop_choices = _load_choices()
        self.fields["soil_type"].choices = soil_choices
        self.fields["crop_type"].choices = crop_choices

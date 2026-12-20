from django import forms


class CropRecommendationForm(forms.Form):
    """Validates the seven soil and climate inputs for crop prediction."""

    nitrogen = forms.FloatField(
        label="Nitrogen (N)",
        min_value=0,
        max_value=200,
        help_text="Soil nitrogen content ratio (typical range: 0–140).",
        widget=forms.NumberInput(
            attrs={
                "class": "form-control",
                "placeholder": "e.g. 90",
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
        help_text="Soil phosphorus content ratio (typical range: 5–145).",
        widget=forms.NumberInput(
            attrs={
                "class": "form-control",
                "placeholder": "e.g. 42",
                "step": "any",
                "min": "0",
                "max": "200",
            }
        ),
    )
    potassium = forms.FloatField(
        label="Potassium (K)",
        min_value=0,
        max_value=250,
        help_text="Soil potassium content ratio (typical range: 5–205).",
        widget=forms.NumberInput(
            attrs={
                "class": "form-control",
                "placeholder": "e.g. 43",
                "step": "any",
                "min": "0",
                "max": "250",
            }
        ),
    )
    temperature = forms.FloatField(
        label="Temperature (°C)",
        min_value=-5,
        max_value=60,
        help_text="Average field temperature in degrees Celsius (typical: 8–44 °C).",
        widget=forms.NumberInput(
            attrs={
                "class": "form-control",
                "placeholder": "e.g. 24.5",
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
        help_text="Relative air humidity percentage (0–100%).",
        widget=forms.NumberInput(
            attrs={
                "class": "form-control",
                "placeholder": "e.g. 80",
                "step": "any",
                "min": "0",
                "max": "100",
            }
        ),
    )
    ph = forms.FloatField(
        label="Soil pH",
        min_value=0,
        max_value=14,
        help_text="Soil acidity or alkalinity on the pH scale (0–14, typical: 3.5–9.9).",
        widget=forms.NumberInput(
            attrs={
                "class": "form-control",
                "placeholder": "e.g. 6.5",
                "step": "any",
                "min": "0",
                "max": "14",
            }
        ),
    )
    rainfall = forms.FloatField(
        label="Rainfall (mm)",
        min_value=0,
        max_value=500,
        help_text="Rainfall measurement in millimetres (typical: 20–300 mm).",
        widget=forms.NumberInput(
            attrs={
                "class": "form-control",
                "placeholder": "e.g. 200",
                "step": "any",
                "min": "0",
                "max": "500",
            }
        ),
    )

from datetime import datetime, timezone as dt_timezone
from unittest import mock

import joblib
import pandas as pd
from django.conf import settings
from django.contrib.auth import get_user_model
from django.test import TestCase
from django.urls import reverse

from ml import fertilizer_predictor
from ml.fertilizer_predictor import (
    FertilizerModelNotAvailableError,
    check_fertilizer_input_ranges,
    explain_fertilizer_match,
    get_fertilizer_feature_ranges,
    predict_fertilizer,
)

from .forms import FertilizerRecommendationForm
from .models import FertilizerRecommendation

User = get_user_model()

VALID_UREA_INPUT = {
    "soil_type": "Sandy",
    "crop_type": "Maize",
    "nitrogen": 37,
    "phosphorus": 0,
    "potassium": 0,
    "temperature": 26,
    "humidity": 52,
    "moisture": 38,
}

VALID_DAP_INPUT = {
    "soil_type": "Loamy",
    "crop_type": "Sugarcane",
    "nitrogen": 12,
    "phosphorus": 36,
    "potassium": 0,
    "temperature": 29,
    "humidity": 52,
    "moisture": 45,
}

OOR_LOW_CONF_INPUT = {
    "soil_type": "Loamy",
    "crop_type": "Wheat",
    "nitrogen": 90,
    "phosphorus": 45,
    "potassium": 40,
    "temperature": 26,
    "humidity": 65,
    "moisture": 45,
}


class FertilizerPredictorUnitTests(TestCase):
    def test_predict_fertilizer_matches_saved_pipeline_output(self):
        result = predict_fertilizer(**VALID_UREA_INPUT, top_n=3)
        self.assertEqual(result["predicted_fertilizer"], "Urea")
        self.assertEqual(result["model_name"], "Random Forest")
        self.assertIsNotNone(result["top_probability"])
        self.assertFalse(result["is_low_confidence"])

        preds = result["top_predictions"]
        self.assertTrue(len(preds) >= 1)
        self.assertEqual(preds[0]["fertilizer"], "Urea")
        # Unique fertilizers sorted descending
        names = [p["fertilizer"] for p in preds]
        probs = [p["probability_percent"] for p in preds]
        self.assertEqual(len(names), len(set(names)))
        self.assertEqual(probs, sorted(probs, reverse=True))

        # Cross-check against raw saved pipeline
        model = joblib.load(fertilizer_predictor.MODEL_PATH)
        encoder = joblib.load(fertilizer_predictor.ENCODER_PATH)
        df = pd.DataFrame([VALID_UREA_INPUT], columns=fertilizer_predictor.FEATURE_COLUMNS)
        raw_probs = model.predict_proba(df)[0]
        raw_map = {
            str(encoder.inverse_transform([i])[0]).strip(): round(float(p) * 100, 1)
            for i, p in enumerate(raw_probs)
        }
        for item in preds:
            self.assertEqual(item["probability_percent"], raw_map[item["fertilizer"]])

    def test_dap_prediction_differs_dynamically_from_urea(self):
        urea = predict_fertilizer(**VALID_UREA_INPUT)
        dap = predict_fertilizer(**VALID_DAP_INPUT)
        self.assertEqual(urea["predicted_fertilizer"], "Urea")
        self.assertEqual(dap["predicted_fertilizer"], "DAP")

    def test_missing_model_files_raise_clear_error(self):
        fertilizer_predictor.clear_model_cache()
        try:
            with mock.patch.object(
                fertilizer_predictor,
                "MODEL_PATH",
                fertilizer_predictor.MODELS_DIR / "does_not_exist.joblib",
            ):
                with self.assertRaises(FertilizerModelNotAvailableError):
                    predict_fertilizer(**VALID_UREA_INPUT)
        finally:
            fertilizer_predictor.clear_model_cache()

    def test_input_range_check_uses_metadata_bounds(self):
        self.assertEqual(
            check_fertilizer_input_ranges(
                temperature=26,
                humidity=52,
                moisture=38,
                nitrogen=37,
                phosphorus=0,
                potassium=0,
            ),
            [],
        )
        ranges = get_fertilizer_feature_ranges()
        warnings = check_fertilizer_input_ranges(
            temperature=26,
            humidity=65,
            moisture=45,
            nitrogen=90,
            phosphorus=45,
            potassium=40,
        )
        by_feat = {w["feature"]: w for w in warnings}
        self.assertIn("nitrogen", by_feat)
        self.assertEqual(by_feat["nitrogen"]["max"], ranges["nitrogen"]["max"])
        self.assertIn("phosphorus", by_feat)
        self.assertIn("potassium", by_feat)

    def test_explain_fertilizer_match_uses_real_profile(self):
        exp = explain_fertilizer_match(
            "Urea",
            temperature=26,
            humidity=52,
            moisture=38,
            nitrogen=37,
            phosphorus=0,
            potassium=0,
        )
        self.assertIsNotNone(exp)
        self.assertEqual(exp["matched_count"], 6)
        self.assertEqual(exp["total_count"], 6)


class FertilizerRecommendationFormTests(TestCase):
    def test_valid_form(self):
        form = FertilizerRecommendationForm(data=VALID_UREA_INPUT)
        self.assertTrue(form.is_valid(), form.errors)

    def test_missing_field_invalid(self):
        data = dict(VALID_UREA_INPUT)
        data.pop("moisture")
        form = FertilizerRecommendationForm(data=data)
        self.assertFalse(form.is_valid())
        self.assertIn("moisture", form.errors)

    def test_invalid_category_and_bounds(self):
        data = dict(
            VALID_UREA_INPUT,
            soil_type="UnknownSoil",
            crop_type="UnknownCrop",
            nitrogen=-5,
            humidity=120,
            moisture=150,
        )
        form = FertilizerRecommendationForm(data=data)
        self.assertFalse(form.is_valid())
        self.assertIn("soil_type", form.errors)
        self.assertIn("crop_type", form.errors)
        self.assertIn("nitrogen", form.errors)
        self.assertIn("humidity", form.errors)
        self.assertIn("moisture", form.errors)


class FertilizerRecommendationViewTests(TestCase):
    def setUp(self):
        self.farmer_a = User.objects.create_user(username="fert_farmer_a", password="StrongPassword!1")
        self.farmer_b = User.objects.create_user(username="fert_farmer_b", password="StrongPassword!2")

    def test_unauthenticated_users_redirected_to_login(self):
        for url in (
            reverse("fertilizer_recommendation:recommend"),
            reverse("fertilizer_recommendation:history"),
            reverse("fertilizer_recommendation:result", kwargs={"pk": 1}),
        ):
            response = self.client.get(url)
            self.assertEqual(response.status_code, 302)
            self.assertTrue(response["Location"].startswith("/accounts/login/"))

    def test_dashboard_links_to_fertilizer_module(self):
        self.client.force_login(self.farmer_a)
        response = self.client.get(reverse("dashboard:home"))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, reverse("fertilizer_recommendation:recommend"))
        self.assertContains(response, "Open Fertilizer Recommendation")

    def test_form_has_csrf_disclaimer_and_submit_protection(self):
        self.client.force_login(self.farmer_a)
        response = self.client.get(reverse("fertilizer_recommendation:recommend"))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "csrfmiddlewaretoken")
        self.assertContains(response, "99-row public")
        self.assertContains(response, 'id="fertilizerSubmitBtn"')
        self.assertContains(response, "Generating recommendation...")

    def test_valid_submission_creates_record_and_shows_result(self):
        self.client.force_login(self.farmer_a)
        response = self.client.post(
            reverse("fertilizer_recommendation:recommend"),
            data=VALID_UREA_INPUT,
            follow=True,
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(FertilizerRecommendation.objects.count(), 1)
        record = FertilizerRecommendation.objects.get()
        self.assertEqual(record.farmer, self.farmer_a)
        self.assertEqual(record.predicted_fertilizer, "Urea")
        self.assertEqual(record.model_used, "Random Forest")
        self.assertTrue(len(record.top_predictions) >= 1)

        self.assertContains(response, "Recommended Fertilizer")
        self.assertContains(response, "Urea")
        self.assertContains(response, "46-0-0")
        self.assertContains(response, "Dataset Limitation")
        self.assertContains(response, "IST")

    def test_out_of_range_and_low_confidence_warnings_shown(self):
        self.client.force_login(self.farmer_a)
        response = self.client.post(
            reverse("fertilizer_recommendation:recommend"),
            data=OOR_LOW_CONF_INPUT,
            follow=True,
        )
        self.assertEqual(response.status_code, 200)
        record = FertilizerRecommendation.objects.get()
        # Original input values preserved without clamping
        self.assertEqual(record.nitrogen, 90.0)
        self.assertContains(response, "Input Outside Training Range")
        self.assertContains(response, "Nitrogen (N) (90) is above the training dataset range")
        self.assertContains(response, "Mixed signals (below 50% probability)")

    def test_invalid_submission_does_not_create_record(self):
        self.client.force_login(self.farmer_a)
        bad_data = dict(VALID_UREA_INPUT, humidity=150, soil_type="Invalid")
        response = self.client.post(
            reverse("fertilizer_recommendation:recommend"),
            data=bad_data,
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(FertilizerRecommendation.objects.count(), 0)
        self.assertContains(response, "Ensure this value is less than or equal to 100")

    def test_missing_model_handled_gracefully(self):
        self.client.force_login(self.farmer_a)
        with mock.patch(
            "fertilizer_recommendation.views.predict_fertilizer",
            side_effect=FertilizerModelNotAvailableError("Model missing"),
        ):
            response = self.client.post(
                reverse("fertilizer_recommendation:recommend"),
                data=VALID_UREA_INPUT,
            )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(FertilizerRecommendation.objects.count(), 0)
        self.assertContains(response, "currently unavailable")

    def test_history_empty_state(self):
        self.client.force_login(self.farmer_a)
        response = self.client.get(reverse("fertilizer_recommendation:history"))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "No fertilizer recommendations yet")

    def test_farmers_cannot_view_each_others_fertilizer_history(self):
        record_a = FertilizerRecommendation.objects.create(
            farmer=self.farmer_a,
            predicted_fertilizer="Urea",
            model_used="Random Forest",
            top_predictions=[{"fertilizer": "Urea", "probability_percent": 71.5}],
            **VALID_UREA_INPUT,
        )

        # Farmer A sees own result and history
        self.client.force_login(self.farmer_a)
        self.assertEqual(
            self.client.get(
                reverse("fertilizer_recommendation:result", kwargs={"pk": record_a.pk})
            ).status_code,
            200,
        )
        self.assertContains(self.client.get(reverse("fertilizer_recommendation:history")), "Urea")

        # Farmer B gets 404 on Farmer A's result and sees empty history
        self.client.force_login(self.farmer_b)
        self.assertEqual(
            self.client.get(
                reverse("fertilizer_recommendation:result", kwargs={"pk": record_a.pk})
            ).status_code,
            404,
        )
        hist_b = self.client.get(reverse("fertilizer_recommendation:history"))
        self.assertEqual(hist_b.status_code, 200)
        self.assertContains(hist_b, "No fertilizer recommendations yet")
        self.assertNotContains(hist_b, "Urea")

    def test_timestamps_displayed_in_ist(self):
        self.assertEqual(settings.TIME_ZONE, "Asia/Kolkata")
        record = FertilizerRecommendation.objects.create(
            farmer=self.farmer_a,
            predicted_fertilizer="Urea",
            model_used="Random Forest",
            top_predictions=[{"fertilizer": "Urea", "probability_percent": 71.5}],
            **VALID_UREA_INPUT,
        )
        known_utc = datetime(2026, 12, 19, 14, 20, 0, tzinfo=dt_timezone.utc)
        FertilizerRecommendation.objects.filter(pk=record.pk).update(created_at=known_utc)

        self.client.force_login(self.farmer_a)
        res = self.client.get(
            reverse("fertilizer_recommendation:result", kwargs={"pk": record.pk})
        )
        self.assertContains(res, "19 Dec 2026, 07:50 PM IST")

        hist = self.client.get(reverse("fertilizer_recommendation:history"))
        self.assertContains(hist, "19 Dec 2026, 07:50 PM IST")

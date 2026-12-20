from datetime import datetime, timezone as dt_timezone
from unittest import mock

from django.conf import settings
from django.contrib.auth import get_user_model
from django.test import TestCase
from django.urls import reverse

from ml import crop_predictor
from ml.crop_predictor import (
    ModelNotAvailableError,
    check_input_ranges,
    explain_crop_match,
    get_feature_ranges,
    predict_crop,
)

from .forms import CropRecommendationForm
from .models import CropRecommendation

User = get_user_model()

VALID_RICE_INPUT = {
    "nitrogen": 90,
    "phosphorus": 42,
    "potassium": 43,
    "temperature": 21.5,
    "humidity": 82.0,
    "ph": 6.5,
    "rainfall": 220.0,
}

LOW_CONFIDENCE_OOR_INPUT = {
    "nitrogen": 90,
    "phosphorus": 50,
    "potassium": 90,
    "temperature": 50.0,
    "humidity": 79.0,
    "ph": 7.0,
    "rainfall": 255.0,
}


class CropPredictorUnitTests(TestCase):
    def test_predict_crop_returns_valid_crop_and_probabilities(self):
        result = predict_crop(**VALID_RICE_INPUT, top_n=3)
        self.assertIn("predicted_crop", result)
        self.assertIn("display_name", result)
        self.assertIn("model_name", result)
        self.assertIsInstance(result["top_predictions"], list)
        self.assertTrue(len(result["top_predictions"]) >= 1)
        self.assertEqual(result["top_predictions"][0]["crop"], result["predicted_crop"])

    def test_missing_model_files_raise_clear_error(self):
        crop_predictor.clear_model_cache()
        try:
            with mock.patch.object(crop_predictor, "MODEL_PATH", crop_predictor.MODELS_DIR / "does_not_exist.joblib"):
                with self.assertRaises(ModelNotAvailableError):
                    predict_crop(**VALID_RICE_INPUT)
        finally:
            crop_predictor.clear_model_cache()

    def test_input_range_check_uses_metadata_bounds(self):
        self.assertEqual(check_input_ranges(**VALID_RICE_INPUT), [])

        ranges = get_feature_ranges()
        temp_max = ranges["temperature"]["max"]
        rain_min = ranges["rainfall"]["min"]

        warnings = check_input_ranges(
            nitrogen=90,
            phosphorus=42,
            potassium=43,
            temperature=50.0,
            humidity=82.0,
            ph=6.5,
            rainfall=5.0,
        )
        by_feature = {w["feature"]: w for w in warnings}
        self.assertIn("temperature", by_feature)
        self.assertEqual(by_feature["temperature"]["direction"], "above")
        self.assertEqual(by_feature["temperature"]["value"], 50.0)
        self.assertEqual(by_feature["temperature"]["max"], temp_max)
        self.assertIn("rainfall", by_feature)
        self.assertEqual(by_feature["rainfall"]["direction"], "below")
        self.assertEqual(by_feature["rainfall"]["value"], 5.0)
        self.assertEqual(by_feature["rainfall"]["min"], rain_min)

    def test_high_and_low_confidence_predictions(self):
        high_res = predict_crop(**VALID_RICE_INPUT, top_n=3)
        self.assertIsNotNone(high_res["top_probability"])
        self.assertGreaterEqual(high_res["top_probability"], 50.0)
        self.assertFalse(high_res["is_low_confidence"])

        low_res = predict_crop(**LOW_CONFIDENCE_OOR_INPUT, top_n=3)
        self.assertIsNotNone(low_res["top_probability"])
        self.assertLess(low_res["top_probability"], 50.0)
        self.assertTrue(low_res["is_low_confidence"])
        self.assertEqual(len(low_res["top_predictions"]), 3)

    def test_three_distinct_crops_ranked_with_genuine_model_probabilities(self):
        import joblib
        import pandas as pd

        res = predict_crop(**LOW_CONFIDENCE_OOR_INPUT, top_n=3)
        preds = res["top_predictions"]
        self.assertEqual(len(preds), 3)

        crops = [p["crop"] for p in preds]
        probs = [p["probability_percent"] for p in preds]
        # Distinct crops, strictly descending or tied descending order
        self.assertEqual(len(crops), len(set(crops)))
        self.assertEqual(probs, sorted(probs, reverse=True))
        self.assertEqual(crops[0], res["predicted_crop"])

        # Cross-check against raw saved Random Forest predict_proba output
        model = joblib.load(crop_predictor.MODEL_PATH)
        encoder = joblib.load(crop_predictor.ENCODER_PATH)
        row = pd.DataFrame(
            [{
                "N": LOW_CONFIDENCE_OOR_INPUT["nitrogen"],
                "P": LOW_CONFIDENCE_OOR_INPUT["phosphorus"],
                "K": LOW_CONFIDENCE_OOR_INPUT["potassium"],
                "temperature": LOW_CONFIDENCE_OOR_INPUT["temperature"],
                "humidity": LOW_CONFIDENCE_OOR_INPUT["humidity"],
                "ph": LOW_CONFIDENCE_OOR_INPUT["ph"],
                "rainfall": LOW_CONFIDENCE_OOR_INPUT["rainfall"],
            }],
            columns=crop_predictor.FEATURE_COLUMNS,
        )
        raw_probs = model.predict_proba(row)[0]
        raw_map = {
            str(encoder.inverse_transform([i])[0]).strip().lower(): round(float(p) * 100, 1)
            for i, p in enumerate(raw_probs)
        }
        for item in preds:
            self.assertEqual(item["probability_percent"], raw_map[item["crop"]])

    def test_explain_crop_match_uses_real_dataset_ranges(self):
        rice_exp = explain_crop_match("rice", **VALID_RICE_INPUT)
        self.assertIsNotNone(rice_exp)
        self.assertEqual(rice_exp["total_count"], 7)
        self.assertGreaterEqual(rice_exp["matched_count"], 6)
        self.assertIn("Rice", rice_exp["summary"])

        papaya_exp = explain_crop_match("papaya", **LOW_CONFIDENCE_OOR_INPUT)
        self.assertIsNotNone(papaya_exp)
        self.assertGreater(len(papaya_exp["outside_features"]), 0)
        self.assertIn("Papaya", papaya_exp["summary"])


class CropRecommendationFormTests(TestCase):
    def test_valid_form(self):
        form = CropRecommendationForm(data=VALID_RICE_INPUT)
        self.assertTrue(form.is_valid(), form.errors)

    def test_missing_field_invalid(self):
        data = dict(VALID_RICE_INPUT)
        data.pop("rainfall")
        form = CropRecommendationForm(data=data)
        self.assertFalse(form.is_valid())
        self.assertIn("rainfall", form.errors)

    def test_out_of_range_values_invalid(self):
        data = dict(VALID_RICE_INPUT, ph=15.5, humidity=120, nitrogen=-10)
        form = CropRecommendationForm(data=data)
        self.assertFalse(form.is_valid())
        self.assertIn("ph", form.errors)
        self.assertIn("humidity", form.errors)
        self.assertIn("nitrogen", form.errors)


class CropRecommendationViewTests(TestCase):
    def setUp(self):
        self.farmer_a = User.objects.create_user(username="farmer_a", password="StrongPassword!1")
        self.farmer_b = User.objects.create_user(username="farmer_b", password="StrongPassword!2")

    def test_unauthenticated_users_redirected_to_login(self):
        for url in (
            reverse("crop_recommendation:recommend"),
            reverse("crop_recommendation:history"),
            reverse("crop_recommendation:result", kwargs={"pk": 1}),
        ):
            response = self.client.get(url)
            self.assertEqual(response.status_code, 302)
            self.assertTrue(response["Location"].startswith("/accounts/login/"))

    def test_dashboard_links_to_crop_recommendation(self):
        self.client.force_login(self.farmer_a)
        response = self.client.get(reverse("dashboard:home"))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, reverse("crop_recommendation:recommend"))
        self.assertContains(response, "Active")

    def test_valid_submission_creates_record_and_shows_result(self):
        self.client.force_login(self.farmer_a)
        response = self.client.post(
            reverse("crop_recommendation:recommend"),
            data=VALID_RICE_INPUT,
            follow=True,
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(CropRecommendation.objects.count(), 1)

        record = CropRecommendation.objects.get()
        self.assertEqual(record.farmer, self.farmer_a)
        self.assertTrue(record.predicted_crop)
        self.assertTrue(record.model_used)
        self.assertContains(response, record.crop_display_name)
        self.assertContains(response, "Submitted Soil")
        self.assertContains(response, "Make Another Recommendation")

    def test_invalid_submission_does_not_create_record(self):
        self.client.force_login(self.farmer_a)
        bad_data = dict(VALID_RICE_INPUT, ph=20, humidity=-5)
        response = self.client.post(reverse("crop_recommendation:recommend"), data=bad_data)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(CropRecommendation.objects.count(), 0)
        self.assertContains(response, "Ensure this value is less than or equal to 14")

    def test_missing_model_handled_gracefully(self):
        self.client.force_login(self.farmer_a)
        with mock.patch(
            "crop_recommendation.views.predict_crop",
            side_effect=ModelNotAvailableError("Model missing"),
        ):
            response = self.client.post(
                reverse("crop_recommendation:recommend"),
                data=VALID_RICE_INPUT,
            )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(CropRecommendation.objects.count(), 0)
        self.assertContains(response, "currently unavailable")

    def test_history_empty_state(self):
        self.client.force_login(self.farmer_a)
        response = self.client.get(reverse("crop_recommendation:history"))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "No recommendations yet")

    def test_farmers_cannot_view_each_others_predictions(self):
        record_a = CropRecommendation.objects.create(
            farmer=self.farmer_a,
            predicted_crop="rice",
            model_used="Random Forest",
            **VALID_RICE_INPUT,
        )

        # Farmer A can view own result and history
        self.client.force_login(self.farmer_a)
        self.assertEqual(
            self.client.get(reverse("crop_recommendation:result", kwargs={"pk": record_a.pk})).status_code,
            200,
        )
        self.assertContains(self.client.get(reverse("crop_recommendation:history")), "Rice")

        # Farmer B gets 404 on Farmer A's result and sees empty history
        self.client.force_login(self.farmer_b)
        self.assertEqual(
            self.client.get(reverse("crop_recommendation:result", kwargs={"pk": record_a.pk})).status_code,
            404,
        )
        hist_b = self.client.get(reverse("crop_recommendation:history"))
        self.assertEqual(hist_b.status_code, 200)
        self.assertContains(hist_b, "No recommendations yet")
        self.assertNotContains(hist_b, "Rice")

    def test_form_has_csrf_and_submit_button_protection(self):
        self.client.force_login(self.farmer_a)
        response = self.client.get(reverse("crop_recommendation:recommend"))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "csrfmiddlewaretoken")
        self.assertContains(response, 'id="cropRecommendForm"')
        self.assertContains(response, 'id="cropSubmitBtn"')
        self.assertContains(response, "Generating recommendation...")

    def test_out_of_range_and_low_confidence_warnings_without_clamping(self):
        self.client.force_login(self.farmer_a)
        response = self.client.post(
            reverse("crop_recommendation:recommend"),
            data=LOW_CONFIDENCE_OOR_INPUT,
            follow=True,
        )
        self.assertEqual(response.status_code, 200)
        record = CropRecommendation.objects.get()
        # Input value is never clamped or silently modified
        self.assertEqual(record.temperature, 50.0)
        self.assertEqual(len(record.top_predictions), 3)

        self.assertContains(response, "Best Suitable Crop")
        self.assertContains(response, "Alternative Crop 1")
        self.assertContains(response, "Alternative Crop 2")
        self.assertContains(response, "Why this crop fits your inputs")
        self.assertContains(response, "Input Outside Training Range")
        self.assertContains(response, "Temperature (50 °C) is above the training dataset range")
        self.assertContains(response, "may be less reliable")
        self.assertContains(response, "Mixed signals (below 50% probability)")
        self.assertContains(response, "does not guarantee crop yield")

        # Alternatives persist in DB and remain visible in a brand-new session
        self.client.logout()
        self.client.force_login(self.farmer_a)
        result_again = self.client.get(reverse("crop_recommendation:result", kwargs={"pk": record.pk}))
        self.assertEqual(result_again.status_code, 200)
        for alt in record.alternative_predictions:
            self.assertContains(result_again, alt["display_name"])
            self.assertContains(result_again, f'{alt["probability_percent"]}%')

        history_resp = self.client.get(reverse("crop_recommendation:history"))
        self.assertEqual(history_resp.status_code, 200)
        self.assertContains(history_resp, "Best Suitable Crop")
        self.assertContains(history_resp, "Alternative Crop 1")
        self.assertContains(history_resp, "Alternative Crop 2")
        for alt in record.alternative_predictions:
            self.assertContains(history_resp, alt["display_name"])

    def test_high_confidence_in_range_submission_has_no_warnings(self):
        self.client.force_login(self.farmer_a)
        response = self.client.post(
            reverse("crop_recommendation:recommend"),
            data=VALID_RICE_INPUT,
            follow=True,
        )
        self.assertEqual(response.status_code, 200)
        self.assertNotContains(response, "Input Outside Training Range")
        self.assertNotContains(response, "Mixed signals (below 50% probability)")
        self.assertContains(response, "does not guarantee crop yield")
        self.assertContains(response, "Best Suitable Crop")
        self.assertContains(response, "Alternative Crop 1")
        self.assertContains(response, "Alternative Crop 2")
        # For VALID_RICE_INPUT, only Rice (96%) and Jute (4%) have >0% probability
        self.assertContains(response, "No additional distinct crop received a non-zero probability")
        hist = self.client.get(reverse("crop_recommendation:history"))
        self.assertContains(hist, "None &gt;0%")

    def test_legacy_record_without_alternatives_renders_cleanly(self):
        legacy = CropRecommendation.objects.create(
            farmer=self.farmer_a,
            predicted_crop="mango",
            model_used="Random Forest",
            top_predictions=[],
            nitrogen=50,
            phosphorus=40,
            potassium=30,
            temperature=26,
            humidity=65,
            ph=6.2,
            rainfall=80,
        )
        self.client.force_login(self.farmer_a)
        res = self.client.get(reverse("crop_recommendation:result", kwargs={"pk": legacy.pk}))
        self.assertEqual(res.status_code, 200)
        self.assertContains(res, "Mango")
        self.assertContains(res, "Detailed probability breakdown was not stored")
        self.assertContains(res, "Alternative crop predictions were not stored")
        self.assertNotContains(res, "Mixed signals")

        hist = self.client.get(reverse("crop_recommendation:history"))
        self.assertEqual(hist.status_code, 200)
        self.assertContains(hist, "Mango")
        self.assertContains(hist, "&mdash;")

    def test_timestamps_displayed_in_ist(self):
        self.assertEqual(settings.TIME_ZONE, "Asia/Kolkata")
        record = CropRecommendation.objects.create(
            farmer=self.farmer_a,
            predicted_crop="rice",
            model_used="Random Forest",
            top_predictions=[{"crop": "rice", "display_name": "Rice", "probability_percent": 99.0}],
            **VALID_RICE_INPUT,
        )
        # Force a known UTC timestamp (14:20 UTC == 19:50 / 07:50 PM IST)
        known_utc = datetime(2026, 12, 19, 14, 20, 0, tzinfo=dt_timezone.utc)
        CropRecommendation.objects.filter(pk=record.pk).update(created_at=known_utc)

        self.client.force_login(self.farmer_a)
        res = self.client.get(reverse("crop_recommendation:result", kwargs={"pk": record.pk}))
        self.assertContains(res, "19 Dec 2026, 07:50 PM IST")

        hist = self.client.get(reverse("crop_recommendation:history"))
        self.assertContains(hist, "19 Dec 2026, 07:50 PM IST")

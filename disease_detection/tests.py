import io
import json
import shutil
import tempfile
from datetime import datetime, timezone as dt_timezone
from pathlib import Path
from unittest import mock

import numpy as np
from django.conf import settings
from django.contrib.auth import get_user_model
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import TestCase, override_settings
from django.urls import reverse
from PIL import Image

from ml import disease_predictor
from ml.disease_predictor import (
    LOW_CONFIDENCE_THRESHOLD,
    DiseaseModelNotAvailableError,
    InvalidImageError,
    get_disease_metadata,
    get_supported_classes,
    predict_disease,
)

from .disease_info import DISEASE_INFO, get_disease_info
from .forms import MAX_UPLOAD_SIZE_BYTES, DiseaseUploadForm
from .models import DiseaseDetection

User = get_user_model()


def _make_image_bytes(fmt: str = "PNG", size: tuple[int, int] = (224, 224), color=(60, 120, 50)) -> bytes:
    buf = io.BytesIO()
    img = Image.new("RGB", size, color=color)
    img.save(buf, format=fmt)
    return buf.getvalue()


def _make_uploaded_image(name: str = "leaf.png", fmt: str = "PNG", size=(224, 224)) -> SimpleUploadedFile:
    content_type = {
        "PNG": "image/png",
        "JPEG": "image/jpeg",
        "WEBP": "image/webp",
    }[fmt]
    return SimpleUploadedFile(name, _make_image_bytes(fmt=fmt, size=size), content_type=content_type)


class DiseaseMetadataAndInfoTests(TestCase):
    def test_all_38_model_classes_have_verified_reference_info(self):
        class_data = json.loads(disease_predictor.CLASS_NAMES_PATH.read_text(encoding="utf-8"))
        self.assertEqual(class_data["num_classes"], 38)
        classes = class_data["classes"]
        self.assertEqual(len(classes), 38)
        self.assertEqual(set(DISEASE_INFO.keys()), set(classes))

        for label in classes:
            info = get_disease_info(label)
            self.assertTrue(info["description"])
            self.assertTrue(info["symptoms"])
            self.assertTrue(info["causes"])
            self.assertIsInstance(info["prevention"], list)
            self.assertTrue(len(info["prevention"]) >= 1)
            self.assertTrue(info["management"])
            self.assertTrue(info["source"]["name"])
            self.assertTrue(info["source"]["url"].startswith("https://"))


class DiseasePredictorUnitTests(TestCase):
    def test_onnx_model_loads_and_returns_valid_top3(self):
        meta = get_disease_metadata()
        self.assertEqual(meta["num_classes"], 38)
        classes = get_supported_classes()
        self.assertEqual(len(classes), 38)

        # Singleton caching check: second call reuses same cached dict
        first_cache = disease_predictor._cache
        result = predict_disease(io.BytesIO(_make_image_bytes("JPEG")), top_n=3)
        self.assertIs(disease_predictor._cache, first_cache)

        self.assertIn("raw_label", result)
        self.assertIn("crop", result)
        self.assertIn("disease", result)
        self.assertIn("confidence_percent", result)
        self.assertIn("is_low_confidence", result)
        self.assertEqual(len(result["top_predictions"]), 3)

        # Unique, descending softmax scores
        labels = [p["raw_label"] for p in result["top_predictions"]]
        probs = [p["confidence_percent"] for p in result["top_predictions"]]
        self.assertEqual(len(labels), len(set(labels)))
        self.assertEqual(probs, sorted(probs, reverse=True))
        self.assertEqual(labels[0], result["raw_label"])
        self.assertTrue(0.0 <= result["confidence_percent"] <= 100.0)

    def test_preprocessing_matches_metadata_config(self):
        prep = get_disease_metadata()["preprocessing"]
        buf = io.BytesIO(_make_image_bytes("PNG", size=(300, 180), color=(255, 0, 128)))
        tensor = disease_predictor._preprocess_image(buf, prep)
        self.assertEqual(tensor.shape, (1, 3, 224, 224))
        self.assertEqual(tensor.dtype, np.float32)
        self.assertTrue(np.isfinite(tensor).all())

        # Check exact normalization math for solid RGB pixel (255, 0, 128)
        expected_r = (1.0 - 0.485) / 0.229
        expected_g = (0.0 - 0.456) / 0.224
        expected_b = ((128.0 / 255.0) - 0.406) / 0.225
        self.assertAlmostEqual(float(tensor[0, 0, 0, 0]), expected_r, places=4)
        self.assertAlmostEqual(float(tensor[0, 1, 0, 0]), expected_g, places=4)
        self.assertAlmostEqual(float(tensor[0, 2, 0, 0]), expected_b, places=4)

    def test_low_confidence_flag_on_blank_image(self):
        blank = Image.new("RGB", (224, 224), color=(128, 128, 128))
        result = predict_disease(blank, top_n=3)
        self.assertLess(result["confidence_percent"], LOW_CONFIDENCE_THRESHOLD)
        self.assertTrue(result["is_low_confidence"])

    def test_invalid_image_bytes_raises_clear_error(self):
        with self.assertRaises(InvalidImageError):
            predict_disease(io.BytesIO(b"not-an-image"))

    def test_missing_model_files_raise_clear_error(self):
        disease_predictor.clear_model_cache()
        try:
            with mock.patch.object(
                disease_predictor,
                "ONNX_MODEL_PATH",
                disease_predictor.MODELS_DIR / "does_not_exist.onnx",
            ):
                with self.assertRaises(DiseaseModelNotAvailableError):
                    predict_disease(io.BytesIO(_make_image_bytes()))
        finally:
            disease_predictor.clear_model_cache()


class DiseaseUploadFormTests(TestCase):
    def test_valid_jpeg_png_webp_accepted(self):
        for name, fmt in (("leaf.jpg", "JPEG"), ("leaf.png", "PNG"), ("leaf.webp", "WEBP")):
            form = DiseaseUploadForm(data={}, files={"image": _make_uploaded_image(name=name, fmt=fmt)})
            self.assertTrue(form.is_valid(), f"{name} failed: {form.errors}")

    def test_invalid_extension_rejected(self):
        bad = SimpleUploadedFile("notes.txt", b"hello world", content_type="text/plain")
        form = DiseaseUploadForm(data={}, files={"image": bad})
        self.assertFalse(form.is_valid())
        self.assertIn("image", form.errors)

    def test_spoofed_jpg_content_rejected(self):
        spoofed = SimpleUploadedFile("leaf.jpg", b"not really a jpeg", content_type="image/jpeg")
        form = DiseaseUploadForm(data={}, files={"image": spoofed})
        self.assertFalse(form.is_valid())
        self.assertIn("image", form.errors)

    def test_oversized_image_rejected(self):
        oversized = SimpleUploadedFile(
            "huge.jpg",
            b"\xff\xd8\xff" + b"0" * (MAX_UPLOAD_SIZE_BYTES + 1024),
            content_type="image/jpeg",
        )
        form = DiseaseUploadForm(data={}, files={"image": oversized})
        self.assertFalse(form.is_valid())
        self.assertIn("too large", " ".join(form.errors["image"]))

    def test_tiny_image_rejected(self):
        tiny = _make_uploaded_image(name="tiny.png", fmt="PNG", size=(16, 16))
        form = DiseaseUploadForm(data={}, files={"image": tiny})
        self.assertFalse(form.is_valid())
        self.assertIn("too small", " ".join(form.errors["image"]))


class DiseaseDetectionViewTests(TestCase):
    def setUp(self):
        self.temp_media = tempfile.mkdtemp()
        self.media_override = override_settings(MEDIA_ROOT=self.temp_media)
        self.media_override.enable()
        self.farmer_a = User.objects.create_user(username="disease_farmer_a", password="StrongPassword!1")
        self.farmer_b = User.objects.create_user(username="disease_farmer_b", password="StrongPassword!2")

    def tearDown(self):
        self.media_override.disable()
        shutil.rmtree(self.temp_media, ignore_errors=True)

    def test_unauthenticated_users_redirected_to_login(self):
        for url in (
            reverse("disease_detection:detect"),
            reverse("disease_detection:history"),
            reverse("disease_detection:result", kwargs={"pk": 1}),
        ):
            response = self.client.get(url)
            self.assertEqual(response.status_code, 302)
            self.assertTrue(response["Location"].startswith("/accounts/login/"))

    def test_dashboard_links_to_disease_detection(self):
        self.client.force_login(self.farmer_a)
        response = self.client.get(reverse("dashboard:home"))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, reverse("disease_detection:detect"))
        self.assertContains(response, "Open Disease Detection")

    def test_upload_form_has_csrf_preview_and_scan_state(self):
        self.client.force_login(self.farmer_a)
        response = self.client.get(reverse("disease_detection:detect"))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "csrfmiddlewaretoken")
        self.assertContains(response, 'id="diseaseDropzone"')
        self.assertContains(response, 'id="leafPreviewImg"')
        self.assertContains(response, "Scanning leaf...")
        self.assertContains(response, "PlantVillage")
        self.assertContains(response, "CC BY-SA 3.0")

    def test_valid_upload_saves_record_and_shows_uncertainty_for_blank_leaf(self):
        self.client.force_login(self.farmer_a)
        upload = _make_uploaded_image(name="leaf.png", fmt="PNG", size=(224, 224))
        response = self.client.post(
            reverse("disease_detection:detect"),
            data={"image": upload},
            follow=True,
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(DiseaseDetection.objects.count(), 1)

        record = DiseaseDetection.objects.get()
        self.assertEqual(record.farmer, self.farmer_a)
        self.assertTrue(Path(record.image.path).is_file())
        self.assertEqual(len(record.top_predictions), 3)
        self.assertTrue(record.is_low_confidence)

        self.assertContains(response, record.predicted_crop)
        self.assertContains(response, record.predicted_disease)
        self.assertContains(response, "Uncertain prediction")
        self.assertContains(response, "not a guaranteed out-of-distribution detector")
        self.assertContains(response, "not guaranteed diagnostic accuracy")
        self.assertContains(response, "Top Model Predictions")
        self.assertContains(response, "IST")

    def test_healthy_class_result_displays_healthy_badge(self):
        fake_pred = {
            "raw_label": "Tomato___healthy",
            "crop": "Tomato",
            "disease": "Healthy Leaf",
            "is_healthy": True,
            "confidence_percent": 94.2,
            "top_predictions": [
                {
                    "index": 37,
                    "raw_label": "Tomato___healthy",
                    "crop": "Tomato",
                    "disease": "Healthy Leaf",
                    "is_healthy": True,
                    "confidence_percent": 94.2,
                },
                {
                    "index": 30,
                    "raw_label": "Tomato___Late_blight",
                    "crop": "Tomato",
                    "disease": "Late blight",
                    "is_healthy": False,
                    "confidence_percent": 3.1,
                },
            ],
            "is_low_confidence": False,
            "model_name": "ResNet50 (Transfer Learning)",
        }
        self.client.force_login(self.farmer_a)
        with mock.patch("disease_detection.views.predict_disease", return_value=fake_pred):
            response = self.client.post(
                reverse("disease_detection:detect"),
                data={"image": _make_uploaded_image("tomato.jpg", "JPEG")},
                follow=True,
            )
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Healthy Leaf Detected")
        self.assertContains(response, "Plant Care Guidance")
        self.assertNotContains(response, "Uncertain prediction")

    def test_invalid_upload_does_not_create_record(self):
        self.client.force_login(self.farmer_a)
        bad = SimpleUploadedFile("bad.txt", b"not an image", content_type="text/plain")
        response = self.client.post(reverse("disease_detection:detect"), data={"image": bad})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(DiseaseDetection.objects.count(), 0)
        self.assertContains(response, "Unsupported file format")

    def test_missing_model_handled_gracefully(self):
        self.client.force_login(self.farmer_a)
        with mock.patch(
            "disease_detection.views.predict_disease",
            side_effect=DiseaseModelNotAvailableError("ONNX missing"),
        ):
            response = self.client.post(
                reverse("disease_detection:detect"),
                data={"image": _make_uploaded_image("leaf.png", "PNG")},
            )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(DiseaseDetection.objects.count(), 0)
        self.assertContains(response, "currently unavailable")

    def test_history_empty_state(self):
        self.client.force_login(self.farmer_a)
        response = self.client.get(reverse("disease_detection:history"))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "No leaf scans yet")

    def test_farmers_cannot_view_each_others_disease_history(self):
        record_a = DiseaseDetection.objects.create(
            farmer=self.farmer_a,
            image=_make_uploaded_image("a.png", "PNG"),
            raw_label="Tomato___Early_blight",
            predicted_crop="Tomato",
            predicted_disease="Early blight",
            is_healthy=False,
            confidence_score=91.5,
            top_predictions=[],
            model_used="ResNet50 (Transfer Learning)",
        )

        # Farmer A sees own result and history
        self.client.force_login(self.farmer_a)
        self.assertEqual(
            self.client.get(reverse("disease_detection:result", kwargs={"pk": record_a.pk})).status_code,
            200,
        )
        self.assertContains(self.client.get(reverse("disease_detection:history")), "Early blight")

        # Farmer B gets 404 on Farmer A's result and empty history
        self.client.force_login(self.farmer_b)
        self.assertEqual(
            self.client.get(reverse("disease_detection:result", kwargs={"pk": record_a.pk})).status_code,
            404,
        )
        hist_b = self.client.get(reverse("disease_detection:history"))
        self.assertEqual(hist_b.status_code, 200)
        self.assertContains(hist_b, "No leaf scans yet")
        self.assertNotContains(hist_b, "Early blight")

    def test_timestamps_displayed_in_ist(self):
        self.assertEqual(settings.TIME_ZONE, "Asia/Kolkata")
        record = DiseaseDetection.objects.create(
            farmer=self.farmer_a,
            image=_make_uploaded_image("ist.png", "PNG"),
            raw_label="Apple___healthy",
            predicted_crop="Apple",
            predicted_disease="Healthy Leaf",
            is_healthy=True,
            confidence_score=95.0,
            top_predictions=[],
            model_used="ResNet50 (Transfer Learning)",
        )
        known_utc = datetime(2026, 12, 19, 14, 20, 0, tzinfo=dt_timezone.utc)
        DiseaseDetection.objects.filter(pk=record.pk).update(created_at=known_utc)

        self.client.force_login(self.farmer_a)
        res = self.client.get(reverse("disease_detection:result", kwargs={"pk": record.pk}))
        self.assertContains(res, "19 Dec 2026, 07:50 PM IST")

        hist = self.client.get(reverse("disease_detection:history"))
        self.assertContains(hist, "19 Dec 2026, 07:50 PM IST")

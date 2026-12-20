import io
import shutil
import tempfile
from decimal import Decimal
from pathlib import Path

from django.contrib.auth import get_user_model
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import TestCase, override_settings
from django.urls import reverse
from PIL import Image

from chatbot.models import ChatMessage
from crop_recommendation.models import CropRecommendation
from disease_detection.models import DiseaseDetection
from fertilizer_recommendation.models import FertilizerRecommendation

from .forms import MAX_UPLOAD_SIZE_BYTES, FarmerProfileForm, UserPersonalDetailsForm
from .models import FarmerProfile

User = get_user_model()


def _make_image_bytes(fmt: str = "PNG", size: tuple[int, int] = (128, 128), color=(46, 125, 79)) -> bytes:
    buf = io.BytesIO()
    img = Image.new("RGB", size, color=color)
    img.save(buf, format=fmt)
    return buf.getvalue()


def _make_uploaded_image(name: str = "avatar.png", fmt: str = "PNG", size: tuple[int, int] = (128, 128)) -> SimpleUploadedFile:
    content_type = {
        "PNG": "image/png",
        "JPEG": "image/jpeg",
        "WEBP": "image/webp",
    }[fmt]
    return SimpleUploadedFile(name, _make_image_bytes(fmt=fmt, size=size), content_type=content_type)


class AuthenticationViewTests(TestCase):
    def test_register_login_and_logout_flow(self):
        # Register page renders
        reg_get = self.client.get(reverse("accounts:register"))
        self.assertEqual(reg_get.status_code, 200)
        self.assertContains(reg_get, "Farmer Registration")

        # Valid registration creates user + profile and redirects to login
        reg_post = self.client.post(
            reverse("accounts:register"),
            data={
                "username": "new_auth_farmer",
                "password1": "StrongPassword!99",
                "password2": "StrongPassword!99",
            },
            follow=True,
        )
        self.assertRedirects(reg_post, reverse("accounts:login"))
        user = User.objects.get(username="new_auth_farmer")
        self.assertTrue(FarmerProfile.objects.filter(user=user).exists())

        # Invalid login fails without authenticating
        bad_login = self.client.post(
            reverse("accounts:login"),
            data={"username": "new_auth_farmer", "password": "WrongPassword!"},
        )
        self.assertEqual(bad_login.status_code, 200)
        self.assertFalse(bad_login.wsgi_request.user.is_authenticated)

        # Valid login redirects to dashboard
        good_login = self.client.post(
            reverse("accounts:login"),
            data={"username": "new_auth_farmer", "password": "StrongPassword!99"},
        )
        self.assertRedirects(good_login, reverse("dashboard:home"))

        # GET logout is rejected (405); POST logout logs out and redirects to login
        self.assertEqual(self.client.get(reverse("accounts:logout")).status_code, 405)
        logout_resp = self.client.post(reverse("accounts:logout"))
        self.assertRedirects(logout_resp, reverse("accounts:login"))


class FarmerProfileModelAndSignalTests(TestCase):
    def test_signal_auto_creates_profile_on_user_creation(self):
        user = User.objects.create_user(username="signal_farmer", password="StrongPassword!1")
        self.assertTrue(FarmerProfile.objects.filter(user=user).exists())
        profile = user.farmer_profile
        self.assertEqual(profile.display_name, "signal_farmer")
        self.assertEqual(profile.initials, "SI")
        self.assertEqual(profile.completion_percent, 0)
        self.assertEqual(profile.preferred_crops_list, [])
        self.assertEqual(profile.formatted_land_size, "")

    def test_profile_helpers_format_values_cleanly(self):
        user = User.objects.create_user(
            username="ravi_kumar",
            password="StrongPassword!1",
            first_name="Ravi",
            last_name="Kumar",
            email="ravi@example.com",
        )
        profile = user.farmer_profile
        profile.phone_number = "+91 9876543210"
        profile.farm_name = "Green Field"
        profile.location = "Guntur, AP"
        profile.land_size = Decimal("4.50")
        profile.land_unit = "acres"
        profile.soil_type = "Black"
        profile.preferred_crops = "Cotton, Rice, Tomato"
        profile.save()

        self.assertEqual(profile.display_name, "Ravi Kumar")
        self.assertEqual(profile.initials, "RK")
        self.assertEqual(profile.formatted_land_size, "4.5 Acres")
        self.assertEqual(profile.preferred_crops_list, ["Cotton", "Rice", "Tomato"])
        self.assertEqual(profile.completion_percent, 90)
        self.assertEqual(str(profile), "Profile: ravi_kumar")


class FarmerProfileFormValidationTests(TestCase):
    def setUp(self):
        self.user = User.objects.create_user(username="form_farmer", password="StrongPassword!1")
        self.profile = self.user.farmer_profile

    def test_valid_personal_and_farm_data_normalized(self):
        user_form = UserPersonalDetailsForm(
            data={"first_name": "  Asha ", "last_name": " Devi ", "email": "ASHA@EXAMPLE.COM "},
            instance=self.user,
        )
        profile_form = FarmerProfileForm(
            data={
                "phone_number": " +91 98765-43210 ",
                "bio": "  Organic vegetable grower.  ",
                "farm_name": "  Sunrise Acres ",
                "location": "  Warangal, Telangana ",
                "land_size": "3.25",
                "land_unit": "hectares",
                "soil_type": "Red",
                "preferred_crops": " Cotton, rice , , cotton , Tomato ",
            },
            instance=self.profile,
        )
        self.assertTrue(user_form.is_valid(), user_form.errors)
        self.assertTrue(profile_form.is_valid(), profile_form.errors)
        self.assertEqual(user_form.cleaned_data["first_name"], "Asha")
        self.assertEqual(user_form.cleaned_data["email"], "asha@example.com")
        self.assertEqual(profile_form.cleaned_data["preferred_crops"], "Cotton, rice, Tomato")

    def test_invalid_email_phone_land_size_and_choices_rejected(self):
        bad_user = UserPersonalDetailsForm(data={"email": "not-an-email"}, instance=self.user)
        self.assertFalse(bad_user.is_valid())
        self.assertIn("email", bad_user.errors)

        bad_profile = FarmerProfileForm(
            data={
                "phone_number": "abc123",
                "land_size": "-5",
                "land_unit": "square_miles",
                "soil_type": "Volcanic",
                "preferred_crops": ", ".join([f"Crop{i}" for i in range(16)]),
            },
            instance=self.profile,
        )
        self.assertFalse(bad_profile.is_valid())
        for field in ("phone_number", "land_size", "land_unit", "soil_type", "preferred_crops"):
            self.assertIn(field, bad_profile.errors)

    def test_valid_jpeg_png_webp_uploads_accepted(self):
        for name, fmt in (("p.jpg", "JPEG"), ("p.png", "PNG"), ("p.webp", "WEBP")):
            form = FarmerProfileForm(
                data={"land_unit": "acres"},
                files={"profile_picture": _make_uploaded_image(name=name, fmt=fmt)},
                instance=self.profile,
            )
            self.assertTrue(form.is_valid(), f"{name}: {form.errors}")

    def test_invalid_extension_spoofed_oversized_and_tiny_images_rejected(self):
        cases = [
            (SimpleUploadedFile("script.txt", b"hello", content_type="text/plain"), "Unsupported file format"),
            (SimpleUploadedFile("fake.jpg", b"not-a-jpeg", content_type="image/jpeg"), "corrupted or not a valid"),
            (
                SimpleUploadedFile(
                    "huge.jpg",
                    b"\xff\xd8\xff" + b"0" * (MAX_UPLOAD_SIZE_BYTES + 1024),
                    content_type="image/jpeg",
                ),
                "too large",
            ),
            (_make_uploaded_image(name="tiny.png", fmt="PNG", size=(24, 24)), "too small"),
        ]
        for upload, expected_msg in cases:
            with self.subTest(name=upload.name):
                form = FarmerProfileForm(
                    data={"land_unit": "acres"},
                    files={"profile_picture": upload},
                    instance=self.profile,
                )
                self.assertFalse(form.is_valid())
                self.assertIn(expected_msg, " ".join(form.errors["profile_picture"]))


class FarmerProfileViewTests(TestCase):
    def setUp(self):
        self.temp_media = tempfile.mkdtemp()
        self.media_override = override_settings(MEDIA_ROOT=self.temp_media)
        self.media_override.enable()
        self.farmer_a = User.objects.create_user(username="profile_farmer_a", password="StrongPassword!1")
        self.farmer_b = User.objects.create_user(username="profile_farmer_b", password="StrongPassword!2")

    def tearDown(self):
        self.media_override.disable()
        shutil.rmtree(self.temp_media, ignore_errors=True)

    def test_unauthenticated_users_redirected_to_login(self):
        for url in (reverse("accounts:profile"), reverse("accounts:edit_profile")):
            resp = self.client.get(url)
            self.assertEqual(resp.status_code, 302)
            self.assertTrue(resp["Location"].startswith("/accounts/login/"))

    def test_legacy_user_without_profile_gets_profile_created_automatically(self):
        FarmerProfile.objects.filter(user=self.farmer_a).delete()
        self.assertFalse(FarmerProfile.objects.filter(user=self.farmer_a).exists())

        self.client.force_login(self.farmer_a)
        dash = self.client.get(reverse("dashboard:home"))
        self.assertEqual(dash.status_code, 200)
        self.assertContains(dash, reverse("accounts:profile"))

        resp = self.client.get(reverse("accounts:profile"))
        self.assertEqual(resp.status_code, 200)
        self.assertTrue(FarmerProfile.objects.filter(user=self.farmer_a).exists())

    def test_profile_page_shows_activity_counts_and_nav_links(self):
        CropRecommendation.objects.create(
            farmer=self.farmer_a,
            nitrogen=90,
            phosphorus=42,
            potassium=43,
            temperature=22,
            humidity=80,
            ph=6.5,
            rainfall=200,
            predicted_crop="rice",
        )
        FertilizerRecommendation.objects.create(
            farmer=self.farmer_a,
            temperature=26,
            humidity=52,
            moisture=38,
            nitrogen=37,
            phosphorus=0,
            potassium=0,
            soil_type="Sandy",
            crop_type="Maize",
            predicted_fertilizer="Urea",
        )
        ChatMessage.objects.create(
            farmer=self.farmer_a,
            user_message="Soil tip?",
            bot_response="Add compost.",
        )
        DiseaseDetection.objects.create(
            farmer=self.farmer_b,
            image=_make_uploaded_image("other_user_leaf.png", "PNG"),
            raw_label="Tomato___healthy",
            predicted_crop="Tomato",
            predicted_disease="Healthy Leaf",
            is_healthy=True,
            confidence_score=95.0,
        )

        self.client.force_login(self.farmer_a)
        resp = self.client.get(reverse("accounts:profile"))
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.context["stats"]["crops_count"], 1)
        self.assertEqual(resp.context["stats"]["fertilizers_count"], 1)
        self.assertEqual(resp.context["stats"]["chats_count"], 1)
        self.assertEqual(resp.context["stats"]["scans_count"], 0)
        self.assertContains(resp, "agri-user-pill--active")
        self.assertContains(resp, reverse("accounts:edit_profile"))

    def test_edit_save_profile_and_picture_lifecycle(self):
        self.client.force_login(self.farmer_a)

        # 1. Save full profile with image upload
        upload1 = _make_uploaded_image("first_pic.png", "PNG", (128, 128))
        resp = self.client.post(
            reverse("accounts:edit_profile"),
            data={
                "first_name": "Lakshmi",
                "last_name": "Rao",
                "email": "lakshmi@farm.in",
                "phone_number": "+91 9000011111",
                "bio": "Growing cotton and pulses.",
                "farm_name": "Kaveri Farm",
                "location": "Guntur, Andhra Pradesh",
                "land_size": "6.5",
                "land_unit": "acres",
                "soil_type": "Black",
                "preferred_crops": "Cotton, Pulses, cotton",
                "profile_picture": upload1,
            },
            follow=True,
        )
        self.assertEqual(resp.status_code, 200)
        self.assertContains(resp, "Your profile has been updated successfully.")
        self.assertContains(resp, "Lakshmi Rao")
        self.assertContains(resp, "Kaveri Farm")
        self.assertContains(resp, "6.5 Acres")
        self.assertContains(resp, "Black Soil")

        self.farmer_a.refresh_from_db()
        profile = FarmerProfile.objects.get(user=self.farmer_a)
        self.assertEqual(profile.preferred_crops, "Cotton, Pulses")
        self.assertEqual(profile.completion_percent, 100)
        first_path = Path(profile.profile_picture.path)
        self.assertTrue(first_path.is_file())

        # 2. Updating text without re-uploading preserves existing picture
        resp2 = self.client.post(
            reverse("accounts:edit_profile"),
            data={
                "first_name": "Lakshmi",
                "last_name": "Rao",
                "email": "lakshmi@farm.in",
                "phone_number": "+91 9000011111",
                "bio": "Updated bio text.",
                "farm_name": "Kaveri Farm",
                "location": "Vijayawada, AP",
                "land_size": "6.5",
                "land_unit": "acres",
                "soil_type": "Black",
                "preferred_crops": "Cotton, Pulses",
            },
            follow=True,
        )
        self.assertEqual(resp2.status_code, 200)
        profile.refresh_from_db()
        self.assertEqual(profile.location, "Vijayawada, AP")
        self.assertEqual(Path(profile.profile_picture.path), first_path)
        self.assertTrue(first_path.is_file())

        # 3. Uploading a new picture replaces and deletes the old file
        upload2 = _make_uploaded_image("second_pic.jpg", "JPEG", (140, 140))
        self.client.post(
            reverse("accounts:edit_profile"),
            data={
                "first_name": "Lakshmi",
                "last_name": "Rao",
                "email": "lakshmi@farm.in",
                "land_unit": "acres",
                "profile_picture": upload2,
            },
            follow=True,
        )
        profile.refresh_from_db()
        second_path = Path(profile.profile_picture.path)
        self.assertTrue(second_path.is_file())
        self.assertFalse(first_path.exists())

        # 4. Checking remove_profile_picture deletes file and clears field
        resp4 = self.client.post(
            reverse("accounts:edit_profile"),
            data={
                "first_name": "Lakshmi",
                "last_name": "Rao",
                "email": "lakshmi@farm.in",
                "land_unit": "acres",
                "remove_profile_picture": "on",
            },
            follow=True,
        )
        self.assertRedirects(resp4, reverse("accounts:profile"))
        profile.refresh_from_db()
        self.assertFalse(bool(profile.profile_picture), f"name={profile.profile_picture.name!r}")
        self.assertFalse(second_path.exists())

    def test_invalid_upload_does_not_replace_existing_profile_picture(self):
        self.client.force_login(self.farmer_a)
        valid_pic = _make_uploaded_image("keep_me.png", "PNG", (128, 128))
        self.client.post(
            reverse("accounts:edit_profile"),
            data={"land_unit": "acres", "profile_picture": valid_pic},
        )
        profile = FarmerProfile.objects.get(user=self.farmer_a)
        saved_path = Path(profile.profile_picture.path)

        bad_file = SimpleUploadedFile("bad.exe", b"MZ-not-image", content_type="application/octet-stream")
        resp = self.client.post(
            reverse("accounts:edit_profile"),
            data={"land_unit": "acres", "profile_picture": bad_file},
        )
        self.assertEqual(resp.status_code, 200)
        self.assertContains(resp, "Unsupported file format")
        profile.refresh_from_db()
        self.assertEqual(Path(profile.profile_picture.path), saved_path)
        self.assertTrue(saved_path.is_file())

    def test_strict_user_isolation_ignores_tampered_user_fields(self):
        profile_b = self.farmer_b.farmer_profile
        profile_b.farm_name = "Farmer B Private Farm"
        profile_b.location = "Secret Village"
        profile_b.save()

        self.client.force_login(self.farmer_a)
        view_a = self.client.get(reverse("accounts:profile"))
        self.assertNotContains(view_a, "Farmer B Private Farm")
        self.assertNotContains(view_a, "Secret Village")

        # Attempt to tamper with POST to overwrite farmer B's profile
        self.client.post(
            reverse("accounts:edit_profile"),
            data={
                "user": str(self.farmer_b.pk),
                "farmer": str(self.farmer_b.pk),
                "id": str(profile_b.pk),
                "pk": str(profile_b.pk),
                "farm_name": "Hacked Name",
                "location": "Hacked Location",
                "land_unit": "acres",
            },
            follow=True,
        )
        profile_b.refresh_from_db()
        self.assertEqual(profile_b.farm_name, "Farmer B Private Farm")
        self.assertEqual(profile_b.location, "Secret Village")

        profile_a = FarmerProfile.objects.get(user=self.farmer_a)
        self.assertEqual(profile_a.farm_name, "Hacked Name")

    def test_xss_input_is_escaped_on_profile_page(self):
        self.client.force_login(self.farmer_a)
        self.client.post(
            reverse("accounts:edit_profile"),
            data={
                "farm_name": "<script>alert('farm')</script>",
                "location": "<img src=x onerror=alert('loc')>",
                "bio": "<b>bio</b>",
                "preferred_crops": "<script>alert('crop')</script>",
                "land_unit": "acres",
            },
            follow=True,
        )
        res = self.client.get(reverse("accounts:profile"))
        self.assertNotContains(res, "<script>alert('farm')</script>")
        self.assertNotContains(res, "<img src=x onerror=alert('loc')>")
        self.assertContains(res, "&lt;script&gt;alert")

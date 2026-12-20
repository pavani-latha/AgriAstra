from django.contrib.auth import get_user_model
from django.test import TestCase
from django.urls import reverse

User = get_user_model()


class DashboardViewTests(TestCase):
    def setUp(self):
        self.farmer = User.objects.create_user(
            username="dash_farmer",
            password="StrongPassword!1",
        )

    def test_unauthenticated_dashboard_redirects_to_login(self):
        resp = self.client.get(reverse("dashboard:home"))
        self.assertEqual(resp.status_code, 302)
        self.assertTrue(resp["Location"].startswith("/accounts/login/"))

    def test_authenticated_dashboard_renders_all_module_links(self):
        self.client.force_login(self.farmer)
        resp = self.client.get(reverse("dashboard:home"))
        self.assertEqual(resp.status_code, 200)
        self.assertContains(resp, "Welcome, dash_farmer!")
        for url_name in (
            "accounts:profile",
            "crop_recommendation:recommend",
            "fertilizer_recommendation:recommend",
            "disease_detection:detect",
            "chatbot:home",
            "community:feed",
            "weather:home",
        ):
            self.assertContains(resp, reverse(url_name))

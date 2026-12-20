from unittest import mock

import requests
from django.contrib.auth import get_user_model
from django.core.cache import cache
from django.test import TestCase
from django.urls import reverse

from accounts.models import FarmerProfile

from .forms import LocationSearchForm
from .services import (
    LocationNotFoundError,
    WeatherAPIError,
    WeatherTimeoutError,
    describe_weather_code,
    generate_farming_recommendations,
    geocode_location,
    get_weather_for_location,
)

User = get_user_model()


def _mock_http_response(status_code=200, json_data=None, raise_json=False):
    resp = mock.Mock()
    resp.status_code = status_code
    if raise_json:
        resp.json.side_effect = ValueError("Invalid JSON")
    else:
        resp.json.return_value = json_data if json_data is not None else {}
    return resp


def _geocode_payload(results=None):
    if results is None:
        results = [
            {
                "name": "Guntur",
                "admin1": "Andhra Pradesh",
                "country": "India",
                "latitude": 16.3067,
                "longitude": 80.4365,
            },
            {
                "name": "Guntur",
                "admin1": "Central Java",
                "country": "Indonesia",
                "latitude": -7.01,
                "longitude": 110.62,
            },
        ]
    return {"results": results}


def _forecast_payload(
    *,
    temp=31.2,
    feels_like=34.0,
    humidity=62,
    wind=12.4,
    rain=0.0,
    code=1,
    rain_probs=None,
    precip_sums=None,
    max_temps=None,
    min_temps=None,
    codes=None,
):
    dates = [f"2026-12-{20 + i:02d}" for i in range(7)]
    return {
        "timezone": "Asia/Kolkata",
        "current": {
            "time": "2026-12-20T14:00",
            "temperature_2m": temp,
            "apparent_temperature": feels_like,
            "relative_humidity_2m": humidity,
            "wind_speed_10m": wind,
            "rain": rain,
            "precipitation": rain,
            "weather_code": code,
        },
        "daily": {
            "time": dates,
            "weather_code": codes or [1, 2, 61, 0, 3, 80, 1],
            "temperature_2m_max": max_temps or [32, 31, 29, 30, 31, 28, 30],
            "temperature_2m_min": min_temps or [21, 20, 19, 19, 20, 19, 18],
            "precipitation_probability_max": rain_probs or [10, 20, 75, 15, 25, 65, 10],
            "precipitation_sum": precip_sums or [0.0, 0.2, 8.4, 0.0, 0.5, 5.2, 0.0],
            "wind_speed_10m_max": [14, 12, 22, 11, 13, 19, 10],
        },
    }


class LocationSearchFormTests(TestCase):
    def test_valid_locations_normalized(self):
        for raw, expected in (
            ("  Guntur  ", "Guntur"),
            ("Guntur, Andhra Pradesh", "Guntur, Andhra Pradesh"),
            ("St. John's (West)", "St. John's (West)"),
            ("Coimbatore,", "Coimbatore"),
        ):
            form = LocationSearchForm(data={"location": raw})
            self.assertTrue(form.is_valid(), f"{raw}: {form.errors}")
            self.assertEqual(form.cleaned_data["location"], expected)

    def test_invalid_locations_rejected(self):
        for bad in ("", "   ", "a", "12345", "!!!", "<script>alert(1)</script>", "x" * 121):
            with self.subTest(bad=bad):
                form = LocationSearchForm(data={"location": bad})
                self.assertFalse(form.is_valid())
                self.assertIn("location", form.errors)


class WeatherServiceTests(TestCase):
    def setUp(self):
        cache.clear()

    def tearDown(self):
        cache.clear()

    def test_describe_weather_code_handles_known_unknown_and_invalid(self):
        self.assertEqual(describe_weather_code(0)["label"], "Clear sky")
        self.assertEqual(describe_weather_code(95)["tone"], "storm")
        self.assertEqual(describe_weather_code(999)["label"], "Mixed conditions")
        self.assertEqual(describe_weather_code("bad")["label"], "Unavailable")

    def test_geocode_prefers_region_hint_and_falls_back_before_comma(self):
        # First call returns empty for full string, second call returns two matches for "Guntur"
        with mock.patch(
            "weather.services.requests.get",
            side_effect=[
                _mock_http_response(200, {"results": []}),
                _mock_http_response(
                    200,
                    _geocode_payload(
                        [
                            {
                                "name": "Guntur",
                                "admin1": "Central Java",
                                "country": "Indonesia",
                                "latitude": -7.01,
                                "longitude": 110.62,
                            },
                            {
                                "name": "Guntur",
                                "admin1": "Andhra Pradesh",
                                "country": "India",
                                "latitude": 16.3067,
                                "longitude": 80.4365,
                            },
                        ]
                    ),
                ),
            ],
        ) as get_mock:
            primary, alts = geocode_location("Guntur, Andhra Pradesh")

        self.assertEqual(get_mock.call_count, 2)
        self.assertEqual(primary["admin1"], "Andhra Pradesh")
        self.assertEqual(len(alts), 1)
        self.assertEqual(alts[0]["country"], "Indonesia")

        # Subsequent call served from cache without network request
        with mock.patch("weather.services.requests.get") as cached_mock:
            primary2, _ = geocode_location("guntur, andhra pradesh")
        cached_mock.assert_not_called()
        self.assertEqual(primary2["display_name"], primary["display_name"])

    def test_geocode_location_not_found(self):
        with mock.patch("weather.services.requests.get", return_value=_mock_http_response(200, {})):
            with self.assertRaises(LocationNotFoundError):
                geocode_location("NonexistentVillageXYZ")

    def test_get_weather_for_location_parses_and_caches(self):
        with mock.patch(
            "weather.services.requests.get",
            side_effect=[
                _mock_http_response(200, _geocode_payload()),
                _mock_http_response(200, _forecast_payload()),
            ],
        ) as get_mock:
            first = get_weather_for_location("Guntur")

        self.assertEqual(get_mock.call_count, 2)
        self.assertFalse(first["from_cache"])
        self.assertEqual(first["location"]["display_name"], "Guntur, Andhra Pradesh, India")
        self.assertEqual(first["current"]["temperature"], 31.2)
        self.assertEqual(first["current"]["feels_like"], 34.0)
        self.assertEqual(first["current"]["humidity"], 62)
        self.assertEqual(first["current"]["wind_speed"], 12.4)
        self.assertEqual(len(first["forecast"]), 7)
        self.assertEqual(first["forecast"][0]["day_label"], "Today")
        self.assertEqual(first["forecast"][1]["day_label"], "Tomorrow")
        self.assertTrue(len(first["recommendations"]) >= 1)

        # Second call hits both geocode and weather caches
        with mock.patch("weather.services.requests.get") as get_mock2:
            second = get_weather_for_location("Guntur")
        get_mock2.assert_not_called()
        self.assertTrue(second["from_cache"])
        self.assertEqual(second["current"]["temperature"], 31.2)

    def test_api_timeout_network_http_and_invalid_json_errors(self):
        with mock.patch("weather.services.requests.get", side_effect=requests.Timeout("slow")):
            with self.assertRaises(WeatherTimeoutError):
                get_weather_for_location("Pune")

        cache.clear()
        with mock.patch("weather.services.requests.get", side_effect=requests.ConnectionError("offline")):
            with self.assertRaises(WeatherAPIError):
                get_weather_for_location("Pune")

        for status in (429, 500):
            cache.clear()
            with mock.patch("weather.services.requests.get", return_value=_mock_http_response(status)):
                with self.assertRaises(WeatherAPIError):
                    get_weather_for_location("Pune")

        cache.clear()
        with mock.patch("weather.services.requests.get", return_value=_mock_http_response(200, raise_json=True)):
            with self.assertRaises(WeatherAPIError):
                get_weather_for_location("Pune")

        # Incomplete forecast payload
        cache.clear()
        with mock.patch(
            "weather.services.requests.get",
            side_effect=[
                _mock_http_response(200, _geocode_payload()),
                _mock_http_response(200, {"current": {}}),
            ],
        ):
            with self.assertRaises(WeatherAPIError):
                get_weather_for_location("Guntur")

    def test_farming_recommendations_cover_key_scenarios(self):
        # Storm + high wind + high humidity
        storm_tips = generate_farming_recommendations(
            {"temperature": 28, "humidity": 88, "wind_speed": 24, "rainfall": 6.5},
            [{"rain_probability": 90, "precipitation_sum": 22.0, "tone": "storm", "temp_min": 21}],
        )
        cats = {t["category"] for t in storm_tips}
        self.assertIn("Rain Precaution", cats)
        self.assertIn("Spraying Guidance", cats)
        self.assertIn("Crop Protection", cats)

        # Hot & dry conditions
        dry_tips = generate_farming_recommendations(
            {"temperature": 37, "humidity": 30, "wind_speed": 6, "rainfall": 0.0},
            [{"rain_probability": 5, "precipitation_sum": 0.0, "tone": "clear", "temp_min": 24}],
        )
        self.assertIn("Heat & Irrigation", {t["category"] for t in dry_tips})

        # Cool/dry spell
        cold_tips = generate_farming_recommendations(
            {"temperature": 9, "humidity": 55, "wind_speed": 5, "rainfall": 0.0},
            [{"rain_probability": 5, "precipitation_sum": 0.0, "tone": "clear", "temp_min": 6}],
        )
        cold_cats = {t["category"] for t in cold_tips}
        self.assertIn("Cold Precaution", cold_cats)
        self.assertIn("Irrigation Guidance", cold_cats)

        # Mild conditions fallback
        mild_tips = generate_farming_recommendations(
            {"temperature": 25, "humidity": 55, "wind_speed": 8, "rainfall": 0.0},
            [{"rain_probability": 35, "precipitation_sum": 1.5, "tone": "cloudy", "temp_min": 18}],
        )
        self.assertEqual(mild_tips[0]["category"], "Field Conditions")


class WeatherViewTests(TestCase):
    def setUp(self):
        cache.clear()
        self.farmer = User.objects.create_user(username="weather_farmer", password="StrongPassword!1")

    def tearDown(self):
        cache.clear()

    def test_unauthenticated_redirected_to_login(self):
        resp = self.client.get(reverse("weather:home"))
        self.assertEqual(resp.status_code, 302)
        self.assertTrue(resp["Location"].startswith("/accounts/login/"))

    def test_empty_state_when_no_saved_location_and_nav_integration(self):
        self.client.force_login(self.farmer)
        dash = self.client.get(reverse("dashboard:home"))
        self.assertEqual(dash.status_code, 200)
        self.assertContains(dash, reverse("weather:home"))
        self.assertContains(dash, "Open Weather")

        page = self.client.get(reverse("weather:home"))
        self.assertEqual(page.status_code, 200)
        self.assertContains(page, "Check your local farm weather")
        self.assertContains(page, 'class="nav-link active"')
        self.assertContains(page, reverse("accounts:edit_profile"))

    def test_use_saved_without_profile_location_shows_helpful_message(self):
        FarmerProfile.objects.filter(user=self.farmer).update(location="")
        self.client.force_login(self.farmer)
        resp = self.client.get(reverse("weather:home") + "?use_saved=1")
        self.assertEqual(resp.status_code, 200)
        self.assertContains(resp, "saved a farm location")

    def test_auto_loads_saved_farm_location_and_renders_forecast_and_disclaimer(self):
        profile = self.farmer.farmer_profile
        profile.location = "Guntur, Andhra Pradesh"
        profile.save()

        self.client.force_login(self.farmer)
        with mock.patch(
            "weather.services.requests.get",
            side_effect=[
                _mock_http_response(200, _geocode_payload()),
                _mock_http_response(200, _forecast_payload()),
            ],
        ):
            resp = self.client.get(reverse("weather:home"))

        self.assertEqual(resp.status_code, 200)
        self.assertContains(resp, "Guntur, Andhra Pradesh, India")
        self.assertContains(resp, "Saved Farm")
        self.assertContains(resp, "31.2")
        self.assertContains(resp, "34.0")
        self.assertContains(resp, "62%")
        self.assertContains(resp, "12.4 km/h")
        self.assertContains(resp, "7-Day Weather Forecast")
        self.assertContains(resp, "Today")
        self.assertContains(resp, "Tomorrow")
        self.assertContains(resp, "General Suggestions Only")
        self.assertContains(resp, "not guaranteed agricultural advice")

    def test_manual_search_invalid_query_and_api_failure_handled(self):
        self.client.force_login(self.farmer)

        # Invalid query (symbols only)
        bad = self.client.get(reverse("weather:home") + "?location=%3Cscript%3E")
        self.assertEqual(bad.status_code, 200)
        self.assertContains(bad, "Unable to load weather")
        self.assertNotContains(bad, "<script>alert")

        # API failure
        with mock.patch(
            "weather.views.get_weather_for_location",
            side_effect=WeatherAPIError("Weather service unavailable right now."),
        ):
            fail = self.client.get(reverse("weather:home") + "?location=Nashik")
        self.assertEqual(fail.status_code, 200)
        self.assertContains(fail, "Weather service unavailable right now.")

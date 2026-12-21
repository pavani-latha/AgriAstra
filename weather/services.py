"""Open-Meteo weather integration and farming suggestions for AgriAstra."""

from __future__ import annotations

import hashlib
import logging
from datetime import datetime
from typing import Any

import requests
from django.conf import settings
from django.core.cache import cache

logger = logging.getLogger(__name__)

GEOCODING_API_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_API_URL = "https://api.open-meteo.com/v1/forecast"

DEFAULT_CONNECT_TIMEOUT_SECONDS = 5
DEFAULT_READ_TIMEOUT_SECONDS = 10
DEFAULT_WEATHER_CACHE_SECONDS = 10800  # 3 hours
DEFAULT_GEOCODE_CACHE_SECONDS = 86400  # 24 hours
DEFAULT_RATE_LIMIT_COOLDOWN_SECONDS = 21600  # 6 hours
FORECAST_DAYS = 7

# WMO Weather interpretation codes (Open-Meteo standard)
WMO_CODES: dict[int, tuple[str, str, str]] = {
    0: ("Clear sky", "bi-sun-fill", "clear"),
    1: ("Mainly clear", "bi-brightness-high-fill", "clear"),
    2: ("Partly cloudy", "bi-cloud-sun-fill", "cloudy"),
    3: ("Overcast", "bi-clouds-fill", "cloudy"),
    45: ("Fog", "bi-cloud-fog2-fill", "cloudy"),
    48: ("Depositing rime fog", "bi-cloud-fog2-fill", "cloudy"),
    51: ("Light drizzle", "bi-cloud-drizzle-fill", "rain"),
    53: ("Moderate drizzle", "bi-cloud-drizzle-fill", "rain"),
    55: ("Dense drizzle", "bi-cloud-drizzle-fill", "rain"),
    56: ("Light freezing drizzle", "bi-cloud-sleet-fill", "cold"),
    57: ("Dense freezing drizzle", "bi-cloud-sleet-fill", "cold"),
    61: ("Slight rain", "bi-cloud-rain-fill", "rain"),
    63: ("Moderate rain", "bi-cloud-rain-heavy-fill", "rain"),
    65: ("Heavy rain", "bi-cloud-rain-heavy-fill", "storm"),
    66: ("Light freezing rain", "bi-cloud-sleet-fill", "cold"),
    67: ("Heavy freezing rain", "bi-cloud-sleet-fill", "cold"),
    71: ("Slight snow", "bi-cloud-snow-fill", "cold"),
    73: ("Moderate snow", "bi-cloud-snow-fill", "cold"),
    75: ("Heavy snow", "bi-cloud-snow-fill", "cold"),
    77: ("Snow grains", "bi-snow", "cold"),
    80: ("Slight rain showers", "bi-cloud-rain-fill", "rain"),
    81: ("Moderate rain showers", "bi-cloud-rain-heavy-fill", "rain"),
    82: ("Violent rain showers", "bi-cloud-lightning-rain-fill", "storm"),
    85: ("Slight snow showers", "bi-cloud-snow-fill", "cold"),
    86: ("Heavy snow showers", "bi-cloud-snow-fill", "cold"),
    95: ("Thunderstorm", "bi-cloud-lightning-rain-fill", "storm"),
    96: ("Thunderstorm with hail", "bi-cloud-lightning-rain-fill", "storm"),
    99: ("Severe thunderstorm with hail", "bi-cloud-lightning-rain-fill", "storm"),
}


class WeatherServiceError(Exception):
    """Base error with a safe, farmer-friendly message."""

    def __init__(self, user_message: str, *, log_detail: str = ""):
        super().__init__(log_detail or user_message)
        self.user_message = user_message


class LocationNotFoundError(WeatherServiceError):
    """Raised when the geocoding service finds no matching location."""


class WeatherTimeoutError(WeatherServiceError):
    """Raised when the weather API times out."""


class WeatherAPIError(WeatherServiceError):
    """Raised when the weather API fails or returns unusable data."""


def _get_timeout_tuple() -> tuple[int, int]:
    read_timeout = getattr(settings, "WEATHER_TIMEOUT_SECONDS", DEFAULT_READ_TIMEOUT_SECONDS)
    try:
        read_timeout = int(read_timeout)
    except (TypeError, ValueError):
        read_timeout = DEFAULT_READ_TIMEOUT_SECONDS
    if read_timeout <= 0:
        read_timeout = DEFAULT_READ_TIMEOUT_SECONDS
    return (DEFAULT_CONNECT_TIMEOUT_SECONDS, read_timeout)


def _get_cache_timeout() -> int:
    raw = getattr(settings, "WEATHER_CACHE_TIMEOUT_SECONDS", DEFAULT_WEATHER_CACHE_SECONDS)
    try:
        val = int(raw)
    except (TypeError, ValueError):
        return DEFAULT_WEATHER_CACHE_SECONDS
    return val if val >= 0 else DEFAULT_WEATHER_CACHE_SECONDS


def _make_cache_key(prefix: str, value: str) -> str:
    digest = hashlib.sha256(value.strip().lower().encode("utf-8")).hexdigest()[:24]
    return f"agriastra:weather:{prefix}:{digest}"


def normalize_location_query(raw: str) -> str:
    """Collapse internal whitespace and strip surrounding punctuation."""
    cleaned = " ".join((raw or "").split()).strip(" ,")
    return cleaned


def describe_weather_code(code: Any) -> dict[str, str]:
    """Return human-readable label, Bootstrap icon class, and visual tone for a WMO code."""
    try:
        numeric = int(code)
    except (TypeError, ValueError):
        return {
            "label": "Unavailable",
            "icon": "bi-cloud",
            "tone": "cloudy",
        }
    label, icon, tone = WMO_CODES.get(numeric, ("Mixed conditions", "bi-cloud-sun", "cloudy"))
    return {"label": label, "icon": icon, "tone": tone}


def _safe_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _safe_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(round(float(value)))
    except (TypeError, ValueError):
        return None



def _fetch_json(url: str, params: dict[str, Any], *, service_label: str) -> dict[str, Any]:
    cooldown_key = _make_cache_key("rate_limit", service_label)

    if cache.get(cooldown_key):
        raise WeatherAPIError(
            "The weather service has reached its daily request limit. Please try again later.",
            log_detail=f"{service_label} is in rate-limit cooldown.",
        )

    timeout_tuple = _get_timeout_tuple()

    try:
        response = requests.get(url, params=params, timeout=timeout_tuple)

    except requests.Timeout as exc:
        logger.warning("Weather %s request timed out.", service_label)
        raise WeatherTimeoutError(
            "The weather service took too long to respond. Please try again in a moment.",
            log_detail=f"{service_label} request timed out.",
        ) from exc

    except requests.RequestException as exc:
        logger.warning(
            "Weather %s network error: %s",
            service_label,
            type(exc).__name__,
        )
        raise WeatherAPIError(
            "Unable to reach the weather service right now. Please check your connection and try again.",
            log_detail=f"{service_label} network error: {type(exc).__name__}",
        ) from exc

    if response.status_code == 429:
        retry_after = response.headers.get("Retry-After", "Not provided")
        response_detail = str(response.text)[:500]
        logger.warning(
            "Weather %s rate limited (HTTP 429). Retry-After: %s. Response: %s",
            service_label,
            retry_after,
            response_detail,
        )

        cache.set(
            cooldown_key,
            True,
            timeout=DEFAULT_RATE_LIMIT_COOLDOWN_SECONDS,
        )

        raise WeatherAPIError(
            "The weather service has reached its daily request limit. Please try again later.",
            log_detail=f"{service_label} HTTP 429",
        )

    if response.status_code >= 400:
        logger.warning(
            "Weather %s returned HTTP %s.",
            service_label,
            response.status_code,
        )
        raise WeatherAPIError(
            "The weather service is currently unavailable. Please try again later.",
            log_detail=f"{service_label} HTTP {response.status_code}",
        )

    try:
        payload = response.json()
    except ValueError as exc:
        logger.warning("Weather %s returned invalid JSON.", service_label)
        raise WeatherAPIError(
            "Received an unexpected response from the weather service. Please try again.",
            log_detail=f"{service_label} invalid JSON",
        ) from exc

    if not isinstance(payload, dict):
        raise WeatherAPIError(
            "Received an unexpected response from the weather service. Please try again.",
            log_detail=f"{service_label} payload was not a JSON object",
        )

    return payload


def _format_location_entry(entry: dict[str, Any]) -> dict[str, Any]:
    name = str(entry.get("name") or "").strip()
    admin1 = str(entry.get("admin1") or "").strip()
    country = str(entry.get("country") or "").strip()
    parts = [p for p in (name, admin1, country) if p]
    display_name = ", ".join(dict.fromkeys(parts)) or name
    short_label = ", ".join(dict.fromkeys(p for p in (name, admin1) if p)) or name
    return {
        "name": name,
        "admin1": admin1,
        "country": country,
        "display_name": display_name,
        "short_label": short_label,
        "latitude": float(entry["latitude"]),
        "longitude": float(entry["longitude"]),
    }


def _candidate_queries(location_query: str) -> list[str]:
    """Build search fallbacks for inputs like 'Guntur, Andhra Pradesh'."""
    cleaned = normalize_location_query(location_query)
    if not cleaned:
        return []
    candidates = [cleaned]
    if "," in cleaned:
        first_part = cleaned.split(",", 1)[0].strip()
        if len(first_part) >= 2 and first_part.lower() != cleaned.lower():
            candidates.append(first_part)
    return candidates


def geocode_location(location_query: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Resolve a village, town, or city name to coordinates using Open-Meteo geocoding."""
    candidates = _candidate_queries(location_query)
    if not candidates:
        raise LocationNotFoundError("Please enter a valid village, town, or city name.")

    cache_key = _make_cache_key("geo", candidates[0])
    cached = cache.get(cache_key)
    if cached:
        return cached["primary"], cached["alternatives"]

    results: list[dict[str, Any]] = []
    for query in candidates:
        data = _fetch_json(
            GEOCODING_API_URL,
            {"name": query, "count": 5, "language": "en", "format": "json"},
            service_label="geocoding",
        )
        raw_results = data.get("results")
        if isinstance(raw_results, list) and raw_results:
            valid = [
                _format_location_entry(item)
                for item in raw_results
                if isinstance(item, dict)
                and _safe_float(item.get("latitude")) is not None
                and _safe_float(item.get("longitude")) is not None
                and item.get("name")
            ]
            if valid:
                # If the user gave a region hint (e.g., "Guntur, Andhra Pradesh"), prefer matching admin1/country.
                if "," in candidates[0]:
                    hint = candidates[0].split(",", 1)[1].strip().lower()
                    hint_matches = [
                        loc
                        for loc in valid
                        if hint in loc["admin1"].lower() or hint in loc["country"].lower()
                    ]
                    if hint_matches:
                        other_matches = [loc for loc in valid if loc not in hint_matches]
                        valid = hint_matches + other_matches
                results = valid
                break

    if not results:
        raise LocationNotFoundError(
            f"We couldn't find weather data for \"{candidates[0]}\". Please check the spelling or try a nearby town or city.",
            log_detail=f"Geocoding returned no results for '{candidates[0]}'.",
        )

    primary = results[0]
    seen_labels = {primary["display_name"].lower()}
    alternatives: list[dict[str, Any]] = []
    for loc in results[1:]:
        label_key = loc["display_name"].lower()
        if label_key in seen_labels:
            continue
        seen_labels.add(label_key)
        alternatives.append(loc)
        if len(alternatives) >= 3:
            break

    cache.set(
        cache_key,
        {"primary": primary, "alternatives": alternatives},
        timeout=DEFAULT_GEOCODE_CACHE_SECONDS,
    )
    return primary, alternatives


def _format_forecast_day(
    date_str: str,
    code: Any,
    temp_max: Any,
    temp_min: Any,
    rain_prob: Any,
    precip_sum: Any,
    wind_max: Any,
    index: int,
) -> dict[str, Any]:
    day_label = date_str
    short_date = date_str
    try:
        dt = datetime.strptime(date_str, "%Y-%m-%d")
        if index == 0:
            day_label = "Today"
        elif index == 1:
            day_label = "Tomorrow"
        else:
            day_label = dt.strftime("%a")
        short_date = dt.strftime("%d %b")
    except ValueError:
        pass

    cond = describe_weather_code(code)
    return {
        "date": date_str,
        "day_label": day_label,
        "short_date": short_date,
        "condition": cond["label"],
        "icon": cond["icon"],
        "tone": cond["tone"],
        "temp_max": _safe_float(temp_max),
        "temp_min": _safe_float(temp_min),
        "rain_probability": _safe_int(rain_prob),
        "precipitation_sum": _safe_float(precip_sum),
        "wind_speed_max": _safe_float(wind_max),
    }


def _parse_forecast_payload(data: dict[str, Any], location: dict[str, Any]) -> dict[str, Any]:
    current_raw = data.get("current")
    daily_raw = data.get("daily")
    if not isinstance(current_raw, dict) or not isinstance(daily_raw, dict):
        raise WeatherAPIError(
            "Weather data is temporarily incomplete for this location. Please try again shortly.",
            log_detail="Open-Meteo response missing 'current' or 'daily' block.",
        )

    cond = describe_weather_code(current_raw.get("weather_code"))
    rainfall = _safe_float(current_raw.get("rain"))
    if rainfall is None:
        rainfall = _safe_float(current_raw.get("precipitation"))

    current = {
        "temperature": _safe_float(current_raw.get("temperature_2m")),
        "feels_like": _safe_float(current_raw.get("apparent_temperature")),
        "humidity": _safe_int(current_raw.get("relative_humidity_2m")),
        "wind_speed": _safe_float(current_raw.get("wind_speed_10m")),
        "rainfall": rainfall,
        "condition": cond["label"],
        "icon": cond["icon"],
        "tone": cond["tone"],
        "observed_at": str(current_raw.get("time") or ""),
        "timezone": str(data.get("timezone") or ""),
    }

    times = daily_raw.get("time") if isinstance(daily_raw.get("time"), list) else []
    codes = daily_raw.get("weather_code") if isinstance(daily_raw.get("weather_code"), list) else []
    t_max = daily_raw.get("temperature_2m_max") if isinstance(daily_raw.get("temperature_2m_max"), list) else []
    t_min = daily_raw.get("temperature_2m_min") if isinstance(daily_raw.get("temperature_2m_min"), list) else []
    r_prob = daily_raw.get("precipitation_probability_max") if isinstance(daily_raw.get("precipitation_probability_max"), list) else []
    p_sum = daily_raw.get("precipitation_sum") if isinstance(daily_raw.get("precipitation_sum"), list) else []
    w_max = daily_raw.get("wind_speed_10m_max") if isinstance(daily_raw.get("wind_speed_10m_max"), list) else []

    forecast: list[dict[str, Any]] = []
    for i, date_str in enumerate(times[:FORECAST_DAYS]):
        forecast.append(
            _format_forecast_day(
                date_str=str(date_str),
                code=codes[i] if i < len(codes) else None,
                temp_max=t_max[i] if i < len(t_max) else None,
                temp_min=t_min[i] if i < len(t_min) else None,
                rain_prob=r_prob[i] if i < len(r_prob) else None,
                precip_sum=p_sum[i] if i < len(p_sum) else None,
                wind_max=w_max[i] if i < len(w_max) else None,
                index=i,
            )
        )

    return {
        "location": location,
        "current": current,
        "forecast": forecast,
        "recommendations": generate_farming_recommendations(current, forecast),
    }


def generate_farming_recommendations(
    current: dict[str, Any],
    forecast: list[dict[str, Any]],
) -> list[dict[str, str]]:
    """Build simple, rule-based general farming suggestions from weather metrics."""
    tips: list[dict[str, str]] = []
    temp = current.get("temperature")
    humidity = current.get("humidity")
    wind = current.get("wind_speed")
    rainfall = current.get("rainfall") or 0.0

    next_two = forecast[:2]
    next_three = forecast[:3]
    upcoming_rain_prob = max(
        (d.get("rain_probability") or 0 for d in next_two), default=0
    )
    upcoming_rain_mm = sum((d.get("precipitation_sum") or 0.0) for d in next_two)
    three_day_rain_mm = sum((d.get("precipitation_sum") or 0.0) for d in next_three)
    storm_ahead = any(d.get("tone") == "storm" for d in next_two)
    low_temp_ahead = min(
        (d.get("temp_min") for d in next_two if d.get("temp_min") is not None),
        default=None,
    )

    # 1. Rain / thunderstorm precautions
    if storm_ahead or rainfall >= 5.0 or upcoming_rain_mm >= 15.0:
        tips.append(
            {
                "category": "Rain Precaution",
                "icon": "bi-cloud-rain-heavy-fill",
                "tone": "warning",
                "title": "Prepare for heavy rain or storms",
                "detail": "Check field drainage channels to prevent waterlogging, move harvested produce to dry storage, and pause routine irrigation until the soil drains.",
            }
        )
    elif rainfall > 0 or upcoming_rain_prob >= 60 or upcoming_rain_mm >= 3.0:
        tips.append(
            {
                "category": "Rain & Drainage",
                "icon": "bi-cloud-drizzle-fill",
                "tone": "info",
                "title": "Rain likely in the next 48 hours",
                "detail": "Delay unnecessary watering and plan field operations around wet periods. Clearing bunds and outlets helps excess water drain evenly.",
            }
        )

    # 2. Spraying precautions (wind or rain)
    if (wind is not None and wind >= 18.0) or rainfall > 0 or upcoming_rain_prob >= 60:
        reasons = []
        if wind is not None and wind >= 18.0:
            reasons.append(f"wind speed is elevated ({wind:.0f} km/h)")
        if rainfall > 0 or upcoming_rain_prob >= 60:
            reasons.append("rain may wash away applications")
        reason_text = " and ".join(reasons)
        tips.append(
            {
                "category": "Spraying Guidance",
                "icon": "bi-wind",
                "tone": "warning",
                "title": "Consider postponing foliar spraying",
                "detail": f"Spraying is generally less effective right now because {reason_text}. Wait for calmer, dry conditions and always follow official product labels.",
            }
        )

    # 3. Irrigation guidance during hot / dry conditions
    if temp is not None and temp >= 35.0:
        tips.append(
            {
                "category": "Heat & Irrigation",
                "icon": "bi-thermometer-sun",
                "tone": "warning",
                "title": "High temperature stress possible",
                "detail": "Irrigate during early morning or late evening to reduce evaporation loss. Mulching around crop rows can help keep root zones cooler and retain soil moisture.",
            }
        )
    elif three_day_rain_mm < 2.0 and upcoming_rain_prob < 30:
        tips.append(
            {
                "category": "Irrigation Guidance",
                "icon": "bi-droplet-half",
                "tone": "info",
                "title": "Dry spell expected over the next few days",
                "detail": "Check soil moisture near the root zone and plan light, timely irrigation based on your crop stage. Drip or mulch methods help conserve water.",
            }
        )

    # 4. High humidity fungal precaution
    if humidity is not None and humidity >= 80:
        tips.append(
            {
                "category": "Crop Protection",
                "icon": "bi-shield-check",
                "tone": "info",
                "title": "Monitor leaves in high humidity",
                "detail": "Warm, humid air can encourage fungal leaf issues. Inspect lower leaves regularly for spots or yellowing, and avoid overhead watering late in the evening.",
            }
        )

    # 5. Cold precaution
    if (temp is not None and temp <= 10.0) or (low_temp_ahead is not None and low_temp_ahead <= 8.0):
        tips.append(
            {
                "category": "Cold Precaution",
                "icon": "bi-thermometer-snow",
                "tone": "info",
                "title": "Cool temperatures expected",
                "detail": "Young seedlings and tender crops may be sensitive to chilly nights. Light irrigation or protective covers can help reduce cold stress where suitable.",
            }
        )

    # 6. Default balanced suggestion if conditions are mild
    if not tips:
        tips.append(
            {
                "category": "Field Conditions",
                "icon": "bi-sun-fill",
                "tone": "success",
                "title": "Generally favorable conditions for routine work",
                "detail": "Weather looks relatively calm right now. Good window for scouting crops, weeding, soil checks, or scheduled irrigation based on local field needs.",
            }
        )

    return tips


def get_weather_for_location(location_query: str) -> dict[str, Any]:
    """Fetch geocoded location, current weather, 7-day forecast, and general farming tips."""
    primary, alternatives = geocode_location(location_query)

    lat = round(primary["latitude"], 3)
    lon = round(primary["longitude"], 3)
    weather_cache_key = _make_cache_key("forecast", f"{lat}:{lon}")

    cached_weather = cache.get(weather_cache_key)
    if cached_weather:
        logger.info("Weather cache hit for (%s, %s).", lat, lon)
        return {
            **cached_weather,
            "location": primary,
            "alternatives": alternatives,
            "from_cache": True,
        }

    params = {
        "latitude": primary["latitude"],
        "longitude": primary["longitude"],
        "current": ",".join(
            [
                "temperature_2m",
                "apparent_temperature",
                "relative_humidity_2m",
                "wind_speed_10m",
                "precipitation",
                "rain",
                "weather_code",
            ]
        ),
        "daily": ",".join(
            [
                "weather_code",
                "temperature_2m_max",
                "temperature_2m_min",
                "precipitation_sum",
                "precipitation_probability_max",
                "wind_speed_10m_max",
            ]
        ),
        "wind_speed_unit": "kmh",
        "timezone": "auto",
        "forecast_days": FORECAST_DAYS,
    }

    raw_data = _fetch_json(FORECAST_API_URL, params, service_label="forecast")
    parsed = _parse_forecast_payload(raw_data, primary)

    cache_ttl = _get_cache_timeout()
    if cache_ttl > 0:
        cache.set(weather_cache_key, parsed, timeout=cache_ttl)

    logger.info("Weather fetched live from Open-Meteo for (%s, %s).", lat, lon)
    return {
        **parsed,
        "alternatives": alternatives,
        "from_cache": False,
    }

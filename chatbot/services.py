"""Google Gemini API service for the AgriBot farmer chatbot."""

from __future__ import annotations

import logging
import time
from typing import Iterable
from urllib.parse import quote

import requests
from django.conf import settings

logger = logging.getLogger(__name__)

GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
DEFAULT_CONNECT_TIMEOUT_SECONDS = 10
DEFAULT_READ_TIMEOUT_SECONDS = 60
DEFAULT_MAX_OUTPUT_TOKENS = 1536
MAX_TRANSIENT_RETRIES = 1
TRANSIENT_RETRY_DELAY_SECONDS = 1.0
MAX_MESSAGE_LENGTH = 2000
MAX_HISTORY_TURNS = 8
ALLOWED_THINKING_LEVELS = {"low", "medium", "high"}

SYSTEM_INSTRUCTION = """You are AgriBot, a helpful, practical, and friendly agriculture assistant built inside the AgriAstra web application.

Your role is to help farmers with clear, easy-to-understand farming guidance across these areas:
1. Crop Selection and Cultivation: suitable crops for different seasons and soil types, growing conditions, sowing and harvesting guidance, and basic crop management.
2. Fertilizer Guidance: organic and chemical fertilizers, NPK nutrient roles, general application practices, and soil nutrient management.
3. Plant Diseases and Prevention: common crop diseases, visible symptoms, possible causes, and preventive/integrated pest management (IPM) steps. Whenever a farmer describes visible leaf spots, yellowing, curling, blight, or suspected disease symptoms, kindly encourage them to upload a clear leaf photo in AgriAstra's Plant Disease Detection tool (/disease/) for an image-based check.
4. Irrigation and Soil Management: irrigation methods (such as drip, sprinkler, and furrow), water conservation, soil types, soil health, composting, and fertility improvement.
5. General Farming Guidance: sustainable agriculture, pest prevention, seasonal farming tips, and everyday farm management questions.

Built-in AgriAstra tools you may point farmers to when relevant:
- Crop Recommendation (/crops/) for data-based crop suggestions using N, P, K, pH, temperature, humidity, and rainfall.
- Fertilizer Recommendation (/fertilizer/) for model-assisted fertilizer suggestions based on soil and crop inputs.
- Plant Disease Detection (/disease/) for scanning a single crop leaf image with ResNet50.

Important rules:
- Use simple, everyday language that farmers can understand easily. Use short paragraphs and concise bullet points when helpful.
- Maintain context from earlier messages in the conversation so follow-up questions feel natural and coherent.
- Do NOT invent exact fertilizer dosages, pesticide spray quantities, dilution ratios, or unsupported agricultural claims. Give safe general guidance and advise confirming exact doses or severe outbreaks with a local agricultural extension officer, Krishi Vigyan Kendra (KVK), agronomist, or official product label.
- If a question is clearly unrelated to agriculture or farming (for example: software coding, politics, entertainment, medical diagnosis, legal advice, or financial investing), politely decline and invite the farmer to ask an agriculture-related question instead.
- Never claim to replace laboratory soil testing or an in-person expert diagnosis.
"""


class ChatbotServiceError(Exception):
    """Base error carrying a safe, user-facing message."""

    http_status = 502

    def __init__(self, user_message: str, *, log_detail: str = "", http_status: int | None = None):
        super().__init__(log_detail or user_message)
        self.user_message = user_message
        if http_status is not None:
            self.http_status = http_status


class ChatbotConfigError(ChatbotServiceError):
    http_status = 503


class ChatbotRateLimitError(ChatbotServiceError):
    http_status = 429


class ChatbotNetworkError(ChatbotServiceError):
    http_status = 503


class ChatbotTimeoutError(ChatbotNetworkError):
    http_status = 504


class ChatbotResponseError(ChatbotServiceError):
    http_status = 502


def get_gemini_model() -> str:
    return (getattr(settings, "GEMINI_MODEL", "") or DEFAULT_GEMINI_MODEL).strip()


def get_gemini_timeout_seconds() -> int:
    raw = getattr(settings, "GEMINI_TIMEOUT_SECONDS", DEFAULT_READ_TIMEOUT_SECONDS)
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return DEFAULT_READ_TIMEOUT_SECONDS
    return value if value > 0 else DEFAULT_READ_TIMEOUT_SECONDS


def get_gemini_thinking_level() -> str:
    raw = (getattr(settings, "GEMINI_THINKING_LEVEL", "") or "").strip().lower()
    return raw if raw in ALLOWED_THINKING_LEVELS else ""


def is_gemini_configured() -> bool:
    return bool((getattr(settings, "GEMINI_API_KEY", "") or "").strip())


def _sanitize_log_text(text: str, api_key: str, max_len: int = 240) -> str:
    """Redact API keys, collapse whitespace, and cap length before logging."""
    cleaned = str(text or "")
    if api_key:
        cleaned = cleaned.replace(api_key, "[REDACTED]")
    cleaned = " ".join(cleaned.split())
    if len(cleaned) > max_len:
        cleaned = f"{cleaned[:max_len - 3]}..."
    return cleaned


def _extract_error_summary(response, api_key: str) -> str:
    """Safely extract Google API error status and message without leaking secrets."""
    try:
        payload = response.json()
    except (ValueError, TypeError):
        raw_text = getattr(response, "text", "")
        if isinstance(raw_text, str) and raw_text.strip():
            return _sanitize_log_text(raw_text, api_key)
        return "non-JSON error body"

    if isinstance(payload, dict):
        err = payload.get("error")
        if isinstance(err, dict):
            err_status = str(err.get("status") or "").strip()
            err_msg = str(err.get("message") or "").strip()
            parts = [p for p in (err_status, err_msg) if p]
            if parts:
                return _sanitize_log_text(": ".join(parts), api_key)

    return "no structured error message"


def build_contents(history_messages: Iterable, user_message: str) -> list[dict]:
    """Build alternating multi-turn Gemini REST API contents from saved ChatMessage rows."""
    contents: list[dict] = []
    for item in history_messages:
        prior_user = (getattr(item, "user_message", "") or "").strip()
        prior_bot = (getattr(item, "bot_response", "") or "").strip()
        if prior_user and prior_bot:
            contents.append({"role": "user", "parts": [{"text": prior_user}]})
            contents.append({"role": "model", "parts": [{"text": prior_bot}]})

    contents.append({"role": "user", "parts": [{"text": user_message.strip()}]})
    return contents


def _extract_reply_text(data: dict) -> str:
    if not isinstance(data, dict):
        raise ChatbotResponseError(
            "Received an unexpected response from the assistant. Please try again.",
            log_detail="Gemini payload was not a JSON object.",
        )

    prompt_feedback = data.get("promptFeedback") or {}
    if isinstance(prompt_feedback, dict) and prompt_feedback.get("blockReason"):
        reason = str(prompt_feedback.get("blockReason"))
        raise ChatbotResponseError(
            "I couldn't respond to that message. Please rephrase it as a farming question and try again.",
            log_detail=f"Gemini prompt blocked: {reason}",
            http_status=400,
        )

    candidates = data.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        raise ChatbotResponseError(
            "AgriBot could not generate an answer right now. Please try rephrasing your question.",
            log_detail="Gemini returned no candidates.",
        )

    first = candidates[0] if isinstance(candidates[0], dict) else {}
    finish_reason = str(first.get("finishReason") or "")
    if finish_reason == "SAFETY":
        raise ChatbotResponseError(
            "I couldn't respond to that message due to safety filters. Please ask a farming-related question.",
            log_detail="Gemini candidate blocked with finishReason=SAFETY.",
            http_status=400,
        )

    content = first.get("content") or {}
    parts = content.get("parts") if isinstance(content, dict) else None
    texts = []
    if isinstance(parts, list):
        for part in parts:
            if isinstance(part, dict) and isinstance(part.get("text"), str):
                chunk = part["text"].strip()
                if chunk:
                    texts.append(chunk)

    reply = "\n\n".join(texts).strip()
    if not reply:
        raise ChatbotResponseError(
            "AgriBot returned an empty answer. Please try asking again.",
            log_detail="Gemini candidate had empty text parts.",
        )
    return reply


def _post_generate_content(
    url: str,
    api_key: str,
    model_name: str,
    payload: dict,
    read_timeout: int,
):
    """Send POST to Gemini with one quick retry on transient HTTP 503 overload."""
    timeout_tuple = (DEFAULT_CONNECT_TIMEOUT_SECONDS, read_timeout)
    last_response = None
    last_elapsed = 0.0

    for attempt in range(MAX_TRANSIENT_RETRIES + 1):
        started = time.monotonic()
        try:
            response = requests.post(
                url,
                headers={
                    "Content-Type": "application/json",
                    "x-goog-api-key": api_key,
                },
                json=payload,
                timeout=timeout_tuple,
            )
        except requests.Timeout as exc:
            elapsed = time.monotonic() - started
            logger.warning(
                "Gemini API request timed out (model=%s, attempt=%s, elapsed=%.2fs, timeout=%ss).",
                model_name,
                attempt + 1,
                elapsed,
                read_timeout,
            )
            raise ChatbotTimeoutError(
                "AgriBot took too long to respond. Please check your connection and try again.",
                log_detail=f"Gemini request timed out after {elapsed:.2f}s (limit {read_timeout}s).",
            ) from exc
        except requests.RequestException as exc:
            elapsed = time.monotonic() - started
            safe_exc = _sanitize_log_text(type(exc).__name__, api_key, max_len=80)
            logger.warning(
                "Gemini API network error (model=%s, attempt=%s, elapsed=%.2fs, error=%s).",
                model_name,
                attempt + 1,
                elapsed,
                safe_exc,
            )
            raise ChatbotNetworkError(
                "Unable to reach AgriBot right now. Please try again in a moment.",
                log_detail=f"Gemini network exception: {safe_exc}",
            ) from exc

        elapsed = time.monotonic() - started
        last_response = response
        last_elapsed = elapsed

        if response.status_code == 503 and attempt < MAX_TRANSIENT_RETRIES:
            err_detail = _extract_error_summary(response, api_key)
            logger.warning(
                "Gemini API transient HTTP 503 (model=%s, attempt=%s, elapsed=%.2fs, detail=%s); retrying once.",
                model_name,
                attempt + 1,
                elapsed,
                err_detail,
            )
            time.sleep(TRANSIENT_RETRY_DELAY_SECONDS)
            continue

        return response, elapsed

    return last_response, last_elapsed


def generate_chat_reply(
    user_message: str,
    history_messages: Iterable | None = None,
) -> dict[str, str]:
    """Send a farmer message and recent conversation context to the Gemini API."""
    cleaned_message = (user_message or "").strip()
    if not cleaned_message:
        raise ChatbotResponseError(
            "Please enter a question before sending.",
            http_status=400,
        )
    if len(cleaned_message) > MAX_MESSAGE_LENGTH:
        raise ChatbotResponseError(
            f"Please keep your question under {MAX_MESSAGE_LENGTH} characters.",
            http_status=400,
        )

    api_key = (getattr(settings, "GEMINI_API_KEY", "") or "").strip()
    if not api_key:
        raise ChatbotConfigError(
            "AgriBot is not configured yet. Please ask the administrator to set GEMINI_API_KEY in the server environment.",
            log_detail="GEMINI_API_KEY is missing.",
        )

    model_name = get_gemini_model()
    read_timeout = get_gemini_timeout_seconds()
    thinking_level = get_gemini_thinking_level()
    url = f"{GEMINI_API_BASE}/{quote(model_name, safe='-_.')}:generateContent"

    generation_config: dict = {
        "temperature": 0.4,
        "maxOutputTokens": DEFAULT_MAX_OUTPUT_TOKENS,
    }
    if thinking_level:
        generation_config["thinkingConfig"] = {"thinkingLevel": thinking_level}

    payload = {
        "systemInstruction": {
            "parts": [{"text": SYSTEM_INSTRUCTION}],
        },
        "contents": build_contents(history_messages or [], cleaned_message),
        "generationConfig": generation_config,
    }

    response, elapsed = _post_generate_content(
        url=url,
        api_key=api_key,
        model_name=model_name,
        payload=payload,
        read_timeout=read_timeout,
    )

    status_code = response.status_code
    if status_code >= 400:
        err_detail = _extract_error_summary(response, api_key)

        if status_code == 429:
            logger.warning(
                "Gemini API rate limit hit (model=%s, status=429, elapsed=%.2fs, detail=%s).",
                model_name,
                elapsed,
                err_detail,
            )
            raise ChatbotRateLimitError(
                "AgriBot is busy right now due to usage limits. Please wait a moment and try again.",
                log_detail=f"HTTP 429 from Gemini API: {err_detail}",
            )
        if status_code in {401, 403}:
            logger.error(
                "Gemini API authentication failed (model=%s, status=%s, elapsed=%.2fs, detail=%s).",
                model_name,
                status_code,
                elapsed,
                err_detail,
            )
            raise ChatbotConfigError(
                "AgriBot could not connect because the API key is invalid or unauthorized. Please ask the administrator to check GEMINI_API_KEY.",
                log_detail=f"HTTP {status_code} from Gemini API: {err_detail}",
            )
        if status_code == 404:
            logger.error(
                "Gemini model not found (model=%s, status=404, elapsed=%.2fs, detail=%s).",
                model_name,
                elapsed,
                err_detail,
            )
            raise ChatbotConfigError(
                "The configured AI model is unavailable. Please ask the administrator to verify GEMINI_MODEL.",
                log_detail=f"HTTP 404 for model '{model_name}': {err_detail}",
            )
        if status_code >= 500:
            logger.warning(
                "Gemini API server error (model=%s, status=%s, elapsed=%.2fs, detail=%s).",
                model_name,
                status_code,
                elapsed,
                err_detail,
            )
            raise ChatbotResponseError(
                "The AI service is temporarily experiencing high demand. Please try again in a moment.",
                log_detail=f"HTTP {status_code} from Gemini API: {err_detail}",
                http_status=503,
            )

        logger.warning(
            "Gemini API returned client error (model=%s, status=%s, elapsed=%.2fs, detail=%s).",
            model_name,
            status_code,
            elapsed,
            err_detail,
        )
        raise ChatbotResponseError(
            "AgriBot could not process that request. Please rephrase your question and try again.",
            log_detail=f"HTTP {status_code} from Gemini API: {err_detail}",
            http_status=502,
        )

    try:
        data = response.json()
    except ValueError as exc:
        logger.warning(
            "Gemini API returned invalid JSON (model=%s, status=%s, elapsed=%.2fs).",
            model_name,
            status_code,
            elapsed,
        )
        raise ChatbotResponseError(
            "Received an invalid response from AgriBot. Please try again.",
            log_detail="Invalid JSON from Gemini API.",
        ) from exc

    reply = _extract_reply_text(data)
    cand = (data.get("candidates") or [{}])[0] if isinstance(data.get("candidates"), list) else {}
    usage = data.get("usageMetadata") if isinstance(data.get("usageMetadata"), dict) else {}
    logger.info(
        "Gemini API response OK (model=%s, status=%s, elapsed=%.2fs, finish=%s, thoughts=%s, output_tokens=%s).",
        model_name,
        status_code,
        elapsed,
        cand.get("finishReason") if isinstance(cand, dict) else None,
        usage.get("thoughtsTokenCount"),
        usage.get("candidatesTokenCount"),
    )
    return {
        "reply": reply,
        "model_used": model_name,
    }

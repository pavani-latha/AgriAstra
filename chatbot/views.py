import json
import logging
import time

from django.contrib import messages
from django.contrib.auth.decorators import login_required
from django.http import JsonResponse
from django.shortcuts import redirect, render
from django.utils import timezone
from django.views.decorators.http import require_POST

from .models import ChatMessage
from .services import (
    MAX_HISTORY_TURNS,
    MAX_MESSAGE_LENGTH,
    ChatbotServiceError,
    generate_chat_reply,
    get_gemini_model,
    get_gemini_timeout_seconds,
    is_gemini_configured,
)

logger = logging.getLogger(__name__)

CHAT_DISPLAY_LIMIT = 100

SUGGESTED_QUESTIONS = [
    "Which crop is suitable for black soil?",
    "How can I improve soil fertility?",
    "Why are my tomato leaves turning yellow?",
    "What are the benefits of organic fertilizers?",
    "Which irrigation method saves the most water?",
    "What crops grow well during the Kharif season?",
]


def _format_timestamp_ist(dt) -> str:
    local_dt = timezone.localtime(dt)
    return f"{local_dt:%d %b %Y, %I:%M %p} IST"


def _wants_json(request) -> bool:
    accept = request.headers.get("Accept", "")
    requested_with = request.headers.get("X-Requested-With", "")
    return "application/json" in accept or requested_with == "XMLHttpRequest"


def _extract_message_from_request(request) -> tuple[str | None, str | None]:
    """Return (message, error_message) from either a JSON body or form POST."""
    content_type = request.content_type or ""
    if "application/json" in content_type:
        try:
            body = json.loads(request.body.decode("utf-8") if request.body else "{}")
        except (UnicodeDecodeError, ValueError):
            return None, "Invalid request format. Please send a valid JSON message."
        if not isinstance(body, dict):
            return None, "Invalid request payload. Please try again."
        raw = body.get("message", "")
        if not isinstance(raw, str):
            return None, "Your message must be plain text."
        return raw.strip(), None

    raw = request.POST.get("message", "")
    return str(raw).strip(), None


@login_required
def chatbot_home(request):
    """Display the AgriBot chat interface with only the logged-in farmer's history."""
    base_qs = ChatMessage.objects.filter(farmer=request.user)
    total_messages = base_qs.count()

    if total_messages > CHAT_DISPLAY_LIMIT:
        recent_qs = base_qs.order_by("-created_at", "-id")[:CHAT_DISPLAY_LIMIT]
        chat_messages = list(reversed(recent_qs))
        has_more_history = True
    else:
        chat_messages = list(base_qs.order_by("created_at", "id"))
        has_more_history = False

    return render(
        request,
        "chatbot/home.html",
        {
            "chat_messages": chat_messages,
            "total_messages": total_messages,
            "has_more_history": has_more_history,
            "chat_display_limit": CHAT_DISPLAY_LIMIT,
            "suggested_questions": SUGGESTED_QUESTIONS,
            "max_message_length": MAX_MESSAGE_LENGTH,
            "is_configured": is_gemini_configured(),
            "gemini_model": get_gemini_model(),
            "gemini_timeout_seconds": get_gemini_timeout_seconds(),
        },
    )


@login_required
@require_POST
def send_message(request):
    """Accept a farmer question, call Gemini with recent context, and persist the turn."""
    started = time.monotonic()
    gemini_called = False
    logger.info(
        "chatbot.send_message START user_id=%s content_type=%s",
        request.user.pk,
        (request.content_type or "unknown").split(";")[0].strip(),
    )

    message_text, parse_error = _extract_message_from_request(request)
    if parse_error:
        logger.warning(
            "chatbot.send_message END user_id=%s status=400 gemini_called=False reason=parse_error elapsed=%.2fs",
            request.user.pk,
            time.monotonic() - started,
        )
        return JsonResponse({"error": parse_error}, status=400)

    if not message_text:
        logger.warning(
            "chatbot.send_message END user_id=%s status=400 gemini_called=False reason=empty_message elapsed=%.2fs",
            request.user.pk,
            time.monotonic() - started,
        )
        return JsonResponse(
            {"error": "Please enter a question before sending."},
            status=400,
        )

    if len(message_text) > MAX_MESSAGE_LENGTH:
        logger.warning(
            "chatbot.send_message END user_id=%s status=400 gemini_called=False reason=message_too_long msg_len=%s elapsed=%.2fs",
            request.user.pk,
            len(message_text),
            time.monotonic() - started,
        )
        return JsonResponse(
            {"error": f"Please keep your question under {MAX_MESSAGE_LENGTH} characters."},
            status=400,
        )

    # Strictly scope conversation context to the currently logged-in farmer.
    db_read_start = time.monotonic()
    recent_history = list(
        reversed(
            ChatMessage.objects.filter(farmer=request.user).order_by("-created_at", "-id")[
                :MAX_HISTORY_TURNS
            ]
        )
    )
    db_read_elapsed = time.monotonic() - db_read_start

    gemini_start = time.monotonic()
    gemini_called = True
    try:
        result = generate_chat_reply(message_text, history_messages=recent_history)
    except ChatbotServiceError as exc:
        logger.warning(
            "chatbot.send_message END user_id=%s status=%s gemini_called=True model=%s db_read=%.2fs gemini=%.2fs elapsed=%.2fs error_type=%s",
            request.user.pk,
            exc.http_status,
            get_gemini_model(),
            db_read_elapsed,
            time.monotonic() - gemini_start,
            time.monotonic() - started,
            type(exc).__name__,
        )
        return JsonResponse({"error": exc.user_message}, status=exc.http_status)
    except Exception:
        logger.exception(
            "Unexpected error in chatbot.send_message (user_id=%s, gemini_called=%s, elapsed=%.2fs).",
            request.user.pk,
            gemini_called,
            time.monotonic() - started,
        )
        return JsonResponse(
            {"error": "Something went wrong while generating a reply. Please try again."},
            status=500,
        )
    gemini_elapsed = time.monotonic() - gemini_start

    db_write_start = time.monotonic()
    record = ChatMessage.objects.create(
        farmer=request.user,
        user_message=message_text,
        bot_response=result["reply"],
        model_used=result["model_used"],
    )
    db_write_elapsed = time.monotonic() - db_write_start

    logger.info(
        "chatbot.send_message END user_id=%s status=200 gemini_called=True model=%s msg_len=%s history_turns=%s db_read=%.2fs gemini=%.2fs db_write=%.2fs elapsed=%.2fs",
        request.user.pk,
        record.model_used,
        len(message_text),
        len(recent_history),
        db_read_elapsed,
        gemini_elapsed,
        db_write_elapsed,
        time.monotonic() - started,
    )

    return JsonResponse(
        {
            "id": record.id,
            "user_message": record.user_message,
            "bot_response": record.bot_response,
            "model_used": record.model_used,
            "timestamp": _format_timestamp_ist(record.created_at),
        },
        status=200,
    )


@login_required
@require_POST
def clear_chat(request):
    """Delete all saved chat messages belonging to the logged-in farmer."""
    deleted_count, _ = ChatMessage.objects.filter(farmer=request.user).delete()

    if _wants_json(request):
        return JsonResponse({"cleared": True, "deleted_count": deleted_count})

    if deleted_count:
        messages.success(request, "Your chat history has been cleared.")
    else:
        messages.info(request, "Your chat history is already empty.")
    return redirect("chatbot:home")

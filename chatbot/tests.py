import json
from datetime import datetime, timezone as dt_timezone
from unittest import mock

import requests
from django.conf import settings
from django.contrib.auth import get_user_model
from django.test import TestCase, override_settings
from django.urls import reverse

from .admin import ChatMessageAdmin
from .models import ChatMessage
from .services import (
    DEFAULT_CONNECT_TIMEOUT_SECONDS,
    DEFAULT_MAX_OUTPUT_TOKENS,
    MAX_HISTORY_TURNS,
    MAX_MESSAGE_LENGTH,
    ChatbotConfigError,
    ChatbotNetworkError,
    ChatbotRateLimitError,
    ChatbotResponseError,
    ChatbotTimeoutError,
    build_contents,
    generate_chat_reply,
    is_gemini_configured,
)

User = get_user_model()


def _mock_response(status_code=200, json_data=None, raise_json=False):
    resp = mock.Mock()
    resp.status_code = status_code
    if raise_json:
        resp.json.side_effect = ValueError("No JSON object")
    else:
        resp.json.return_value = json_data if json_data is not None else {}
    return resp


def _gemini_ok_payload(text="Black soil is well suited for cotton, soybean, and wheat."):
    return {
        "candidates": [
            {
                "content": {
                    "role": "model",
                    "parts": [{"text": text}],
                },
                "finishReason": "STOP",
            }
        ]
    }


class GeminiServiceTests(TestCase):
    def test_is_gemini_configured_reflects_setting(self):
        with override_settings(GEMINI_API_KEY=""):
            self.assertFalse(is_gemini_configured())
        with override_settings(GEMINI_API_KEY="test-key-value"):
            self.assertTrue(is_gemini_configured())

    def test_missing_api_key_raises_config_error(self):
        with override_settings(GEMINI_API_KEY=""):
            with self.assertRaises(ChatbotConfigError) as ctx:
                generate_chat_reply("Which crop suits black soil?")
        self.assertIn("GEMINI_API_KEY", ctx.exception.user_message)

    def test_empty_and_too_long_messages_rejected(self):
        with override_settings(GEMINI_API_KEY="test-key"):
            with self.assertRaises(ChatbotResponseError):
                generate_chat_reply("   ")
            with self.assertRaises(ChatbotResponseError):
                generate_chat_reply("a" * (MAX_MESSAGE_LENGTH + 1))

    def test_build_contents_preserves_turn_order(self):
        m1 = ChatMessage(user_message="What is NPK?", bot_response="Nitrogen, Phosphorus, Potassium.")
        m2 = ChatMessage(user_message="Which helps roots?", bot_response="Phosphorus supports root growth.")
        contents = build_contents([m1, m2], "How do I add it organically?")
        self.assertEqual(len(contents), 5)
        self.assertEqual([c["role"] for c in contents], ["user", "model", "user", "model", "user"])
        self.assertEqual(contents[0]["parts"][0]["text"], "What is NPK?")
        self.assertEqual(contents[3]["parts"][0]["text"], "Phosphorus supports root growth.")
        self.assertEqual(contents[4]["parts"][0]["text"], "How do I add it organically?")

    @override_settings(
        GEMINI_API_KEY="super-secret-test-key",
        GEMINI_MODEL="gemini-3.8-flash",
        GEMINI_TIMEOUT_SECONDS=60,
        GEMINI_THINKING_LEVEL="low",
    )
    def test_generate_chat_reply_sends_header_system_instruction_and_history(self):
        prior = [ChatMessage(user_message="Hi", bot_response="Hello! How can I help with your farm?")]
        with mock.patch("chatbot.services.requests.post", return_value=_mock_response(200, _gemini_ok_payload())) as post_mock:
            result = generate_chat_reply("Which crop is suitable for black soil?", history_messages=prior)

        self.assertEqual(result["model_used"], "gemini-3.8-flash")
        self.assertIn("cotton", result["reply"].lower())

        args, kwargs = post_mock.call_args
        called_url = args[0]
        # Key must be sent in header, never leaked in query string
        self.assertNotIn("super-secret-test-key", called_url)
        self.assertEqual(kwargs["headers"]["x-goog-api-key"], "super-secret-test-key")
        self.assertEqual(kwargs["timeout"], (DEFAULT_CONNECT_TIMEOUT_SECONDS, 60))
        self.assertIn("systemInstruction", kwargs["json"])
        sys_text = kwargs["json"]["systemInstruction"]["parts"][0]["text"]
        self.assertIn("/disease/", sys_text)
        self.assertEqual(kwargs["json"]["generationConfig"]["maxOutputTokens"], DEFAULT_MAX_OUTPUT_TOKENS)
        self.assertEqual(kwargs["json"]["generationConfig"]["thinkingConfig"], {"thinkingLevel": "low"})
        self.assertEqual(len(kwargs["json"]["contents"]), 3)

    @override_settings(GEMINI_API_KEY="secret-key-123", GEMINI_THINKING_LEVEL="")
    def test_thinking_config_omitted_when_unset(self):
        with mock.patch("chatbot.services.requests.post", return_value=_mock_response(200, _gemini_ok_payload())) as post_mock:
            generate_chat_reply("Which crop suits black soil?")
        gen_cfg = post_mock.call_args.kwargs["json"]["generationConfig"]
        self.assertNotIn("thinkingConfig", gen_cfg)

    @override_settings(GEMINI_API_KEY="secret-key-123", GEMINI_TIMEOUT_SECONDS=45)
    def test_timeout_and_network_errors(self):
        with mock.patch("chatbot.services.requests.post", side_effect=requests.Timeout("timed out")):
            with self.assertRaises(ChatbotTimeoutError) as ctx:
                generate_chat_reply("Tell me about compost.")
            self.assertEqual(ctx.exception.http_status, 504)
            self.assertNotIn("secret-key-123", ctx.exception.user_message)

        with mock.patch("chatbot.services.requests.post", side_effect=requests.ConnectionError("dns failed")):
            with self.assertRaises(ChatbotNetworkError) as ctx:
                generate_chat_reply("Tell me about drip irrigation.")
            self.assertEqual(ctx.exception.http_status, 503)

    @override_settings(GEMINI_API_KEY="secret-key-123")
    def test_transient_503_retries_once_and_recovers(self):
        overload_resp = _mock_response(
            503,
            {"error": {"code": 503, "status": "UNAVAILABLE", "message": "High demand secret-key-123"}},
        )
        with mock.patch("chatbot.services.time.sleep") as sleep_mock:
            with mock.patch(
                "chatbot.services.requests.post",
                side_effect=[overload_resp, _mock_response(200, _gemini_ok_payload())],
            ) as post_mock:
                with self.assertLogs("chatbot.services", level="INFO") as logs:
                    result = generate_chat_reply("Which crop suits black soil?")

        self.assertEqual(post_mock.call_count, 2)
        sleep_mock.assert_called_once()
        self.assertIn("cotton", result["reply"].lower())
        joined_logs = "\n".join(logs.output)
        self.assertIn("503", joined_logs)
        self.assertIn("UNAVAILABLE", joined_logs)
        self.assertNotIn("secret-key-123", joined_logs)
        self.assertIn("[REDACTED]", joined_logs)

    @override_settings(GEMINI_API_KEY="secret-key-123")
    def test_persistent_503_fails_after_single_retry(self):
        overload_resp = _mock_response(
            503,
            {"error": {"code": 503, "status": "UNAVAILABLE", "message": "Model overloaded"}},
        )
        with mock.patch("chatbot.services.time.sleep"):
            with mock.patch("chatbot.services.requests.post", side_effect=[overload_resp, overload_resp]) as post_mock:
                with self.assertRaises(ChatbotResponseError) as ctx:
                    generate_chat_reply("Which crop suits black soil?")
        self.assertEqual(post_mock.call_count, 2)
        self.assertEqual(ctx.exception.http_status, 503)

    @override_settings(GEMINI_API_KEY="secret-key-123")
    def test_http_error_mapping_never_leaks_api_key(self):
        cases = [
            (429, ChatbotRateLimitError),
            (401, ChatbotConfigError),
            (403, ChatbotConfigError),
            (404, ChatbotConfigError),
            (500, ChatbotResponseError),
            (400, ChatbotResponseError),
        ]
        for status, exc_cls in cases:
            with self.subTest(status=status):
                err_body = {
                    "error": {
                        "code": status,
                        "status": "TEST_ERR",
                        "message": "Failure detail mentioning secret-key-123",
                    }
                }
                with mock.patch("chatbot.services.requests.post", return_value=_mock_response(status, err_body)):
                    with self.assertLogs("chatbot.services", level="WARNING") as logs:
                        with self.assertRaises(exc_cls) as ctx:
                            generate_chat_reply("How to improve soil fertility?")
                    self.assertNotIn("secret-key-123", ctx.exception.user_message)
                    self.assertNotIn("secret-key-123", str(ctx.exception))
                    joined_logs = "\n".join(logs.output)
                    self.assertIn(str(status), joined_logs)
                    self.assertNotIn("secret-key-123", joined_logs)

    @override_settings(GEMINI_API_KEY="secret-key-123")
    def test_blocked_empty_and_invalid_json_responses(self):
        bad_payloads = [
            _mock_response(200, raise_json=True),
            _mock_response(200, {"promptFeedback": {"blockReason": "SAFETY"}}),
            _mock_response(200, {"candidates": []}),
            _mock_response(200, {"candidates": [{"finishReason": "SAFETY"}]}),
            _mock_response(200, {"candidates": [{"content": {"parts": [{"text": "   "}]}}]}),
        ]
        for fake_resp in bad_payloads:
            with mock.patch("chatbot.services.requests.post", return_value=fake_resp):
                with self.assertRaises(ChatbotResponseError):
                    generate_chat_reply("Test question")


class ChatbotViewTests(TestCase):
    def setUp(self):
        self.farmer_a = User.objects.create_user(username="chat_farmer_a", password="StrongPassword!1")
        self.farmer_b = User.objects.create_user(username="chat_farmer_b", password="StrongPassword!2")

    def test_unauthenticated_access_redirects_to_login(self):
        res_home = self.client.get(reverse("chatbot:home"))
        self.assertEqual(res_home.status_code, 302)
        self.assertTrue(res_home["Location"].startswith("/accounts/login/"))

        res_send = self.client.post(
            reverse("chatbot:send"),
            data=json.dumps({"message": "Hello"}),
            content_type="application/json",
        )
        self.assertEqual(res_send.status_code, 302)
        self.assertTrue(res_send["Location"].startswith("/accounts/login/"))

        res_clear = self.client.post(reverse("chatbot:clear"))
        self.assertEqual(res_clear.status_code, 302)
        self.assertTrue(res_clear["Location"].startswith("/accounts/login/"))

    def test_dashboard_and_navbar_integrate_chatbot_route(self):
        self.client.force_login(self.farmer_a)
        dash = self.client.get(reverse("dashboard:home"))
        self.assertEqual(dash.status_code, 200)
        self.assertContains(dash, reverse("chatbot:home"))
        self.assertContains(dash, "Open Farmer Chatbot")
        self.assertNotContains(dash, "Coming Soon")

        page = self.client.get(reverse("chatbot:home"))
        self.assertEqual(page.status_code, 200)
        self.assertContains(page, 'class="nav-link active"')

    @override_settings(GEMINI_API_KEY="never-show-this-key-in-html", GEMINI_TIMEOUT_SECONDS=60)
    def test_chatbot_home_renders_ui_without_exposing_api_key(self):
        self.client.force_login(self.farmer_a)
        response = self.client.get(reverse("chatbot:home"))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "csrfmiddlewaretoken")
        self.assertContains(response, 'data-timeout-seconds="60"')
        self.assertContains(response, "AbortController")
        self.assertContains(response, "Welcome, chat_farmer_a!")
        self.assertContains(response, "Which crop is suitable for black soil?")
        self.assertContains(response, "How can I improve soil fertility?")
        self.assertContains(response, "Why are my tomato leaves turning yellow?")
        self.assertContains(response, "What are the benefits of organic fertilizers?")
        self.assertContains(response, "AgriBot is thinking")
        self.assertContains(response, "Clear Chat")
        self.assertContains(response, reverse("disease_detection:detect"))
        self.assertContains(response, reverse("crop_recommendation:recommend"))
        self.assertContains(response, reverse("fertilizer_recommendation:recommend"))
        self.assertNotContains(response, "never-show-this-key-in-html")
        self.assertNotContains(response, "Gemini API key not configured yet")

    @override_settings(GEMINI_API_KEY="")
    def test_chatbot_home_shows_config_warning_when_key_missing(self):
        self.client.force_login(self.farmer_a)
        response = self.client.get(reverse("chatbot:home"))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Gemini API key not configured yet")

    @override_settings(GEMINI_API_KEY="never-log-this-api-key")
    def test_send_message_json_saves_history_and_returns_ist(self):
        self.client.force_login(self.farmer_a)
        fake_reply = {
            "reply": "Use **compost**, green manure, and crop rotation to boost soil fertility.",
            "model_used": "gemini-3.5-flash-lite",
        }
        with mock.patch("chatbot.views.generate_chat_reply", return_value=fake_reply) as gen_mock:
            with self.assertLogs("chatbot.views", level="INFO") as logs:
                response = self.client.post(
                    reverse("chatbot:send"),
                    data=json.dumps({"message": "How can I improve soil fertility?"}),
                    content_type="application/json",
                )

        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["user_message"], "How can I improve soil fertility?")
        self.assertEqual(data["bot_response"], fake_reply["reply"])
        self.assertIn("IST", data["timestamp"])
        self.assertEqual(ChatMessage.objects.count(), 1)
        record = ChatMessage.objects.get()
        self.assertEqual(record.farmer, self.farmer_a)
        self.assertEqual(record.model_used, "gemini-3.5-flash-lite")
        gen_mock.assert_called_once()
        joined_logs = "\n".join(logs.output)
        self.assertIn("chatbot.send_message START", joined_logs)
        self.assertIn("chatbot.send_message END", joined_logs)
        self.assertIn("gemini_called=True", joined_logs)
        self.assertIn("status=200", joined_logs)
        self.assertNotIn("never-log-this-api-key", joined_logs)
        self.assertNotIn("How can I improve soil fertility?", joined_logs)

    def test_send_message_form_encoded_supported(self):
        self.client.force_login(self.farmer_a)
        with mock.patch(
            "chatbot.views.generate_chat_reply",
            return_value={"reply": "Drip irrigation saves significant water.", "model_used": "gemini-2.5-flash"},
        ):
            response = self.client.post(
                reverse("chatbot:send"),
                data={"message": "Which irrigation method saves water?"},
            )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(ChatMessage.objects.count(), 1)

    def test_follow_up_passes_only_current_users_recent_history(self):
        ChatMessage.objects.create(
            farmer=self.farmer_b,
            user_message="Farmer B private question",
            bot_response="Farmer B private answer",
            model_used="gemini-2.5-flash",
        )
        for i in range(MAX_HISTORY_TURNS + 2):
            ChatMessage.objects.create(
                farmer=self.farmer_a,
                user_message=f"Question {i}",
                bot_response=f"Answer {i}",
                model_used="gemini-2.5-flash",
            )

        self.client.force_login(self.farmer_a)
        with mock.patch(
            "chatbot.views.generate_chat_reply",
            return_value={"reply": "Here is a follow-up answer.", "model_used": "gemini-2.5-flash"},
        ) as gen_mock:
            response = self.client.post(
                reverse("chatbot:send"),
                data=json.dumps({"message": "Tell me more about that."}),
                content_type="application/json",
            )

        self.assertEqual(response.status_code, 200)
        passed_history = gen_mock.call_args.kwargs["history_messages"]
        self.assertEqual(len(passed_history), MAX_HISTORY_TURNS)
        self.assertTrue(all(msg.farmer_id == self.farmer_a.id for msg in passed_history))
        self.assertEqual(passed_history[0].user_message, "Question 2")
        self.assertEqual(passed_history[-1].user_message, f"Question {MAX_HISTORY_TURNS + 1}")

    def test_empty_invalid_and_oversized_messages_rejected_without_saving(self):
        self.client.force_login(self.farmer_a)
        url = reverse("chatbot:send")

        cases = [
            (json.dumps({"message": "   "}), "application/json"),
            ("{invalid json", "application/json"),
            (json.dumps(["not", "a", "dict"]), "application/json"),
            (json.dumps({"message": 12345}), "application/json"),
            (json.dumps({"message": "x" * (MAX_MESSAGE_LENGTH + 1)}), "application/json"),
        ]
        for body, ctype in cases:
            with self.subTest(body=body[:20]):
                res = self.client.post(url, data=body, content_type=ctype)
                self.assertEqual(res.status_code, 400)
                self.assertIn("error", res.json())

        self.assertEqual(ChatMessage.objects.count(), 0)

    def test_get_requests_to_post_only_endpoints_return_405(self):
        self.client.force_login(self.farmer_a)
        self.assertEqual(self.client.get(reverse("chatbot:send")).status_code, 405)
        self.assertEqual(self.client.get(reverse("chatbot:clear")).status_code, 405)

    def test_api_failure_returns_friendly_error_and_does_not_save(self):
        self.client.force_login(self.farmer_a)
        with mock.patch(
            "chatbot.views.generate_chat_reply",
            side_effect=ChatbotRateLimitError("AgriBot is busy right now."),
        ):
            res = self.client.post(
                reverse("chatbot:send"),
                data=json.dumps({"message": "How do I manage aphids?"}),
                content_type="application/json",
            )
        self.assertEqual(res.status_code, 429)
        self.assertEqual(res.json()["error"], "AgriBot is busy right now.")
        self.assertEqual(ChatMessage.objects.count(), 0)

    def test_strict_user_isolation_and_clear_chat(self):
        ChatMessage.objects.create(
            farmer=self.farmer_a,
            user_message="Tomato yellow leaves question",
            bot_response="Check watering and upload a leaf image at /disease/.",
            model_used="gemini-2.5-flash",
        )
        ChatMessage.objects.create(
            farmer=self.farmer_b,
            user_message="Rice paddy fertilizer question",
            bot_response="Split nitrogen applications carefully.",
            model_used="gemini-2.5-flash",
        )

        # Farmer A sees only own message
        self.client.force_login(self.farmer_a)
        home_a = self.client.get(reverse("chatbot:home"))
        self.assertContains(home_a, "Tomato yellow leaves question")
        self.assertNotContains(home_a, "Rice paddy fertilizer question")

        # Farmer B sees only own message
        self.client.force_login(self.farmer_b)
        home_b = self.client.get(reverse("chatbot:home"))
        self.assertContains(home_b, "Rice paddy fertilizer question")
        self.assertNotContains(home_b, "Tomato yellow leaves question")

        # Farmer A clears own chat via AJAX; Farmer B's remains intact
        self.client.force_login(self.farmer_a)
        clear_res = self.client.post(
            reverse("chatbot:clear"),
            HTTP_ACCEPT="application/json",
        )
        self.assertEqual(clear_res.status_code, 200)
        self.assertEqual(clear_res.json(), {"cleared": True, "deleted_count": 1})
        self.assertEqual(ChatMessage.objects.filter(farmer=self.farmer_a).count(), 0)
        self.assertEqual(ChatMessage.objects.filter(farmer=self.farmer_b).count(), 1)

        # Farmer B clears own chat via standard form POST redirect
        self.client.force_login(self.farmer_b)
        clear_form_res = self.client.post(reverse("chatbot:clear"), follow=True)
        self.assertEqual(clear_form_res.status_code, 200)
        self.assertContains(clear_form_res, "Your chat history has been cleared.")
        self.assertEqual(ChatMessage.objects.count(), 0)

    def test_xss_payload_escaped_and_ist_timestamp_rendered(self):
        self.assertEqual(settings.TIME_ZONE, "Asia/Kolkata")
        msg = ChatMessage.objects.create(
            farmer=self.farmer_a,
            user_message="<script>alert('xss-user')</script>",
            bot_response="<img src=x onerror=alert('xss-bot')>",
            model_used="gemini-2.5-flash",
        )
        known_utc = datetime(2026, 12, 20, 6, 15, 0, tzinfo=dt_timezone.utc)
        ChatMessage.objects.filter(pk=msg.pk).update(created_at=known_utc)

        self.client.force_login(self.farmer_a)
        res = self.client.get(reverse("chatbot:home"))
        self.assertNotContains(res, "<script>alert('xss-user')</script>")
        self.assertNotContains(res, "<img src=x onerror=alert('xss-bot')>")
        self.assertContains(res, "&lt;script&gt;alert")
        self.assertContains(res, "20 Dec 2026, 11:45 AM IST")

    def test_model_str_and_admin_preview(self):
        long_q = "What is the best organic fertilizer practice for improving sandy loam soil fertility?"
        msg = ChatMessage.objects.create(
            farmer=self.farmer_a,
            user_message=long_q,
            bot_response="Compost and cover crops help retain moisture and nutrients.",
        )
        self.assertIn("chat_farmer_a:", str(msg))
        self.assertTrue(str(msg).split(" (")[0].endswith("..."))
        admin_preview = ChatMessageAdmin(ChatMessage, None).short_user_message(msg)
        self.assertTrue(admin_preview.endswith("..."))
        self.assertLessEqual(len(admin_preview), 80)

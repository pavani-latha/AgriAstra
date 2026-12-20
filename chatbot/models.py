from django.conf import settings
from django.db import models


class ChatMessage(models.Model):
    """Stores a single farmer question and AgriBot (Gemini) reply."""

    farmer = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.CASCADE,
        related_name="chat_messages",
    )
    user_message = models.TextField()
    bot_response = models.TextField()
    model_used = models.CharField(max_length=80, blank=True, default="")
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["created_at", "id"]
        indexes = [
            models.Index(fields=["farmer", "created_at"]),
        ]

    def __str__(self) -> str:
        snippet = self.user_message[:50]
        if len(self.user_message) > 50:
            snippet += "..."
        return f"{self.farmer.username}: {snippet} ({self.created_at:%Y-%m-%d})"

from django.contrib import admin

from .models import ChatMessage


@admin.register(ChatMessage)
class ChatMessageAdmin(admin.ModelAdmin):
    list_display = ("farmer", "short_user_message", "model_used", "created_at")
    list_filter = ("model_used", "created_at")
    search_fields = ("farmer__username", "user_message", "bot_response")
    readonly_fields = ("created_at",)

    @admin.display(description="User message")
    def short_user_message(self, obj: ChatMessage) -> str:
        text = obj.user_message.strip()
        return text if len(text) <= 80 else f"{text[:77]}..."

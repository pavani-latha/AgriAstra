from django.contrib import admin

from .models import CommunityPost, PostComment, PostLike


@admin.register(CommunityPost)
class CommunityPostAdmin(admin.ModelAdmin):
    list_display = ("id", "author", "short_content", "has_image", "created_at", "updated_at")
    list_filter = ("created_at",)
    search_fields = ("author__username", "content")
    readonly_fields = ("created_at", "updated_at")

    @admin.display(description="Content")
    def short_content(self, obj: CommunityPost) -> str:
        text = obj.content.strip().replace("\n", " ")
        return text if len(text) <= 70 else f"{text[:67]}..."

    @admin.display(boolean=True, description="Image")
    def has_image(self, obj: CommunityPost) -> bool:
        return bool(obj.image)


@admin.register(PostLike)
class PostLikeAdmin(admin.ModelAdmin):
    list_display = ("post", "user", "created_at")
    list_filter = ("created_at",)
    search_fields = ("user__username",)
    readonly_fields = ("created_at",)


@admin.register(PostComment)
class PostCommentAdmin(admin.ModelAdmin):
    list_display = ("id", "post", "author", "short_content", "created_at")
    list_filter = ("created_at",)
    search_fields = ("author__username", "content")
    readonly_fields = ("created_at", "updated_at")

    @admin.display(description="Content")
    def short_content(self, obj: PostComment) -> str:
        text = obj.content.strip().replace("\n", " ")
        return text if len(text) <= 60 else f"{text[:57]}..."

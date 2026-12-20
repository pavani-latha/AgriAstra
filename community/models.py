import uuid
from datetime import timedelta
from pathlib import Path

from django.conf import settings
from django.db import models
from django.utils import timezone


def community_image_upload_path(instance, filename: str) -> str:
    """Store uploaded community post images under safe UUID filenames grouped by year/month."""
    ext = Path(filename).suffix.lower()
    if ext not in {".jpg", ".jpeg", ".png", ".webp"}:
        ext = ".jpg"
    now = timezone.localtime(timezone.now())
    return f"community_posts/{now:%Y/%m}/{uuid.uuid4().hex}{ext}"


class CommunityPost(models.Model):
    """A text and optional image post shared by a registered farmer."""

    author = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.CASCADE,
        related_name="community_posts",
    )
    content = models.TextField(max_length=2000)
    image = models.ImageField(
        upload_to=community_image_upload_path,
        blank=True,
        null=True,
    )
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ["-created_at", "-id"]
        indexes = [
            models.Index(fields=["-created_at"]),
            models.Index(fields=["author", "-created_at"]),
        ]
        verbose_name = "Community Post"
        verbose_name_plural = "Community Posts"

    def __str__(self) -> str:
        snippet = self.content.strip().replace("\n", " ")
        if len(snippet) > 50:
            snippet = f"{snippet[:47]}..."
        return f"{self.author.username}: {snippet}"

    @property
    def is_edited(self) -> bool:
        if not self.created_at or not self.updated_at:
            return False
        return (self.updated_at - self.created_at) > timedelta(seconds=2)


class PostLike(models.Model):
    """Tracks a single like by a farmer on a community post."""

    post = models.ForeignKey(
        CommunityPost,
        on_delete=models.CASCADE,
        related_name="likes",
    )
    user = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.CASCADE,
        related_name="community_likes",
    )
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        constraints = [
            models.UniqueConstraint(
                fields=["post", "user"],
                name="unique_post_like_per_user",
            ),
        ]
        indexes = [
            models.Index(fields=["post", "user"]),
        ]
        verbose_name = "Post Like"
        verbose_name_plural = "Post Likes"

    def __str__(self) -> str:
        return f"{self.user.username} liked post #{self.post_id}"


class PostComment(models.Model):
    """A comment posted by a registered farmer on a community post."""

    post = models.ForeignKey(
        CommunityPost,
        on_delete=models.CASCADE,
        related_name="comments",
    )
    author = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.CASCADE,
        related_name="community_comments",
    )
    content = models.TextField(max_length=1000)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ["created_at", "id"]
        indexes = [
            models.Index(fields=["post", "created_at"]),
            models.Index(fields=["author", "created_at"]),
        ]
        verbose_name = "Post Comment"
        verbose_name_plural = "Post Comments"

    def __str__(self) -> str:
        snippet = self.content.strip().replace("\n", " ")
        if len(snippet) > 40:
            snippet = f"{snippet[:37]}..."
        return f"{self.author.username} on #{self.post_id}: {snippet}"

    @property
    def is_edited(self) -> bool:
        if not self.created_at or not self.updated_at:
            return False
        return (self.updated_at - self.created_at) > timedelta(seconds=2)

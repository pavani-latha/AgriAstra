from urllib.parse import urlparse

from django.contrib import messages
from django.contrib.auth import get_user_model
from django.contrib.auth.decorators import login_required
from django.core.exceptions import ObjectDoesNotExist, PermissionDenied
from django.core.paginator import Paginator
from django.db import IntegrityError, transaction
from django.db.models import Count, Prefetch
from django.http import JsonResponse
from django.shortcuts import get_object_or_404, redirect, render
from django.urls import reverse
from django.utils import timezone
from django.views.decorators.http import require_POST

from .forms import (
    MAX_COMMENT_LENGTH,
    MAX_POST_LENGTH,
    MAX_UPLOAD_SIZE_MB,
    CommunityPostForm,
    PostCommentForm,
)
from .models import CommunityPost, PostComment, PostLike

User = get_user_model()

POSTS_PER_PAGE = 8
PROFILE_POSTS_PER_PAGE = 6


def _wants_json(request) -> bool:
    accept = request.headers.get("Accept", "")
    requested_with = request.headers.get("X-Requested-With", "")
    return "application/json" in accept or requested_with == "XMLHttpRequest"


def _delete_stored_file(storage, name: str) -> None:
    if not storage or not name:
        return
    try:
        if storage.exists(name):
            storage.delete(name)
    except OSError:
        pass


def _safe_next_url(request, fallback_url: str) -> str:
    """Only allow same-origin relative redirects."""
    candidate = (request.POST.get("next") or request.GET.get("next") or "").strip()
    if not candidate:
        return fallback_url
    parsed = urlparse(candidate)
    if not parsed.scheme and not parsed.netloc and candidate.startswith("/"):
        return candidate
    return fallback_url


def _format_timestamp_ist(dt) -> str:
    local_dt = timezone.localtime(dt)
    return f"{local_dt:%d %b %Y, %I:%M %p} IST"


def _base_posts_queryset():
    comments_qs = PostComment.objects.select_related(
        "author", "author__farmer_profile"
    ).order_by("created_at", "id")
    return (
        CommunityPost.objects.select_related("author", "author__farmer_profile")
        .annotate(
            likes_count=Count("likes", distinct=True),
            comments_count=Count("comments", distinct=True),
        )
        .prefetch_related(Prefetch("comments", queryset=comments_qs))
        .order_by("-created_at", "-id")
    )


def _attach_liked_flags(posts, user) -> None:
    post_ids = [post.id for post in posts]
    if not post_ids:
        return
    liked_ids = set(
        PostLike.objects.filter(user=user, post_id__in=post_ids).values_list(
            "post_id", flat=True
        )
    )
    for post in posts:
        post.is_liked = post.id in liked_ids


def _render_feed(request, post_form=None, status: int = 200):
    posts_qs = _base_posts_queryset()
    paginator = Paginator(posts_qs, POSTS_PER_PAGE)
    page_obj = paginator.get_page(request.GET.get("page"))
    _attach_liked_flags(page_obj.object_list, request.user)

    community_stats = {
        "posts_count": CommunityPost.objects.count(),
        "comments_count": PostComment.objects.count(),
        "farmers_count": (
            CommunityPost.objects.values("author_id").distinct().count()
        ),
    }

    return render(
        request,
        "community/feed.html",
        {
            "page_obj": page_obj,
            "post_form": post_form or CommunityPostForm(),
            "comment_form": PostCommentForm(),
            "community_stats": community_stats,
            "max_upload_mb": MAX_UPLOAD_SIZE_MB,
            "max_post_length": MAX_POST_LENGTH,
            "max_comment_length": MAX_COMMENT_LENGTH,
        },
        status=status,
    )


@login_required
def feed(request):
    """Display paginated farmer community feed (newest first)."""
    return _render_feed(request)


@login_required
@require_POST
def create_post(request):
    """Create a new community post belonging to the authenticated farmer."""
    form = CommunityPostForm(request.POST, request.FILES)
    if form.is_valid():
        post = form.save(commit=False)
        post.author = request.user
        uploaded_image = (
            form.cleaned_data.get("image") if "image" in request.FILES else None
        )
        if uploaded_image:
            uploaded_image.seek(0)
            post.image = uploaded_image
        else:
            post.image = None
        post.save()
        messages.success(request, "Your post has been shared with the community!")
        return redirect("community:feed")

    return _render_feed(request, post_form=form, status=400)


@login_required
def post_detail(request, pk: int):
    """Display a single post with its full comment thread."""
    post = get_object_or_404(_base_posts_queryset(), pk=pk)
    _attach_liked_flags([post], request.user)
    return render(
        request,
        "community/post_detail.html",
        {
            "post": post,
            "comment_form": PostCommentForm(),
            "max_comment_length": MAX_COMMENT_LENGTH,
        },
    )


@login_required
def edit_post(request, pk: int):
    """Allow only the post's author to edit its content or attached image."""
    post = get_object_or_404(CommunityPost, pk=pk)
    if post.author_id != request.user.pk:
        raise PermissionDenied("You can only edit your own posts.")

    if request.method == "POST":
        old_image_name = post.image.name if post.image else ""
        old_storage = post.image.storage if old_image_name else None

        form = CommunityPostForm(request.POST, request.FILES, instance=post)
        if form.is_valid():
            uploaded_image = (
                form.cleaned_data.get("image") if "image" in request.FILES else None
            )
            remove_image = form.cleaned_data.get("remove_image")

            updated_post = form.save(commit=False)
            updated_post.author = request.user

            delete_old = False
            if uploaded_image:
                uploaded_image.seek(0)
                updated_post.image = uploaded_image
                delete_old = bool(old_image_name)
            elif remove_image:
                updated_post.image = None
                delete_old = bool(old_image_name)
            else:
                updated_post.image.name = old_image_name

            updated_post.save()
            if delete_old:
                _delete_stored_file(old_storage, old_image_name)

            messages.success(request, "Your post has been updated.")
            return redirect("community:post_detail", pk=updated_post.pk)

        post.refresh_from_db()
    else:
        form = CommunityPostForm(instance=post)

    return render(
        request,
        "community/post_edit.html",
        {
            "post": post,
            "form": form,
            "max_upload_mb": MAX_UPLOAD_SIZE_MB,
            "max_post_length": MAX_POST_LENGTH,
        },
    )


@login_required
@require_POST
def delete_post(request, pk: int):
    """Allow only the post's author to delete it."""
    post = get_object_or_404(CommunityPost, pk=pk)
    if post.author_id != request.user.pk:
        raise PermissionDenied("You can only delete your own posts.")

    image_name = post.image.name if post.image else ""
    storage = post.image.storage if image_name else None
    post.delete()
    if image_name:
        _delete_stored_file(storage, image_name)

    messages.success(request, "Your post has been deleted.")
    return redirect("community:feed")


@login_required
@require_POST
def toggle_like(request, pk: int):
    """Toggle like/unlike for the authenticated farmer without allowing duplicates."""
    post = get_object_or_404(CommunityPost, pk=pk)

    with transaction.atomic():
        existing = PostLike.objects.filter(post=post, user=request.user).first()
        if existing:
            existing.delete()
            liked = False
        else:
            try:
                with transaction.atomic():
                    PostLike.objects.create(post=post, user=request.user)
                liked = True
            except IntegrityError:
                liked = True

    likes_count = PostLike.objects.filter(post=post).count()
    if _wants_json(request):
        return JsonResponse(
            {
                "post_id": post.pk,
                "liked": liked,
                "likes_count": likes_count,
            }
        )

    fallback = reverse("community:post_detail", kwargs={"pk": post.pk})
    return redirect(_safe_next_url(request, fallback))


@login_required
@require_POST
def add_comment(request, pk: int):
    """Add a comment from the authenticated farmer to a post."""
    post = get_object_or_404(CommunityPost, pk=pk)
    form = PostCommentForm(request.POST)

    if form.is_valid():
        comment = form.save(commit=False)
        comment.post = post
        comment.author = request.user
        comment.save()
        comments_count = PostComment.objects.filter(post=post).count()

        if _wants_json(request):
            try:
                profile = request.user.farmer_profile
                avatar_url = profile.profile_picture.url if profile.profile_picture else ""
            except ObjectDoesNotExist:
                avatar_url = ""
            full_name = request.user.get_full_name().strip() or request.user.username
            first = (request.user.first_name or "").strip()
            last = (request.user.last_name or "").strip()
            initials = (
                f"{first[0]}{last[0]}".upper()
                if first and last
                else (first[:2] if first else request.user.username[:2]).upper()
            )
            return JsonResponse(
                {
                    "id": comment.pk,
                    "post_id": post.pk,
                    "content": comment.content,
                    "author_username": request.user.username,
                    "author_display_name": full_name,
                    "author_initials": initials,
                    "author_avatar_url": avatar_url,
                    "author_profile_url": reverse(
                        "community:farmer_profile",
                        kwargs={"username": request.user.username},
                    ),
                    "edit_url": reverse(
                        "community:edit_comment", kwargs={"pk": comment.pk}
                    ),
                    "delete_url": reverse(
                        "community:delete_comment", kwargs={"pk": comment.pk}
                    ),
                    "timestamp": _format_timestamp_ist(comment.created_at),
                    "comments_count": comments_count,
                },
                status=201,
            )

        messages.success(request, "Your comment has been added.")
        fallback = reverse("community:post_detail", kwargs={"pk": post.pk})
        return redirect(_safe_next_url(request, fallback))

    if _wants_json(request):
        error_msg = " ".join(form.errors.get("content", ["Invalid comment."]))
        return JsonResponse({"error": error_msg}, status=400)

    messages.error(request, " ".join(form.errors.get("content", ["Please write a valid comment."])))
    fallback = reverse("community:post_detail", kwargs={"pk": post.pk})
    return redirect(_safe_next_url(request, fallback))


@login_required
def edit_comment(request, pk: int):
    """Allow only the comment's author to edit it."""
    comment = get_object_or_404(
        PostComment.objects.select_related("post", "author"), pk=pk
    )
    if comment.author_id != request.user.pk:
        raise PermissionDenied("You can only edit your own comments.")

    if request.method == "POST":
        form = PostCommentForm(request.POST, instance=comment)
        if form.is_valid():
            updated = form.save(commit=False)
            updated.author = request.user
            updated.save()
            messages.success(request, "Your comment has been updated.")
            return redirect("community:post_detail", pk=comment.post_id)
    else:
        form = PostCommentForm(instance=comment)

    return render(
        request,
        "community/comment_edit.html",
        {
            "comment": comment,
            "post": comment.post,
            "form": form,
            "max_comment_length": MAX_COMMENT_LENGTH,
        },
    )


@login_required
@require_POST
def delete_comment(request, pk: int):
    """Allow only the comment's author to delete it."""
    comment = get_object_or_404(PostComment, pk=pk)
    if comment.author_id != request.user.pk:
        raise PermissionDenied("You can only delete your own comments.")

    post_id = comment.post_id
    comment.delete()
    messages.success(request, "Your comment has been deleted.")
    fallback = reverse("community:post_detail", kwargs={"pk": post_id})
    return redirect(_safe_next_url(request, fallback))


@login_required
def farmer_public_profile(request, username: str):
    """Read-only public view of a farmer's profile (hides private email, phone, and history)."""
    farmer = get_object_or_404(User, username=username)
    try:
        profile = farmer.farmer_profile
    except ObjectDoesNotExist:
        profile = None

    posts_qs = _base_posts_queryset().filter(author=farmer)
    paginator = Paginator(posts_qs, PROFILE_POSTS_PER_PAGE)
    page_obj = paginator.get_page(request.GET.get("page"))
    _attach_liked_flags(page_obj.object_list, request.user)

    public_stats = {
        "posts_count": CommunityPost.objects.filter(author=farmer).count(),
        "comments_count": PostComment.objects.filter(author=farmer).count(),
        "likes_received": PostLike.objects.filter(post__author=farmer).count(),
    }

    # Explicit non-sensitive dictionary so private fields (email, phone_number) cannot leak.
    public_profile = {
        "username": farmer.username,
        "display_name": (
            profile.display_name
            if profile
            else (farmer.get_full_name().strip() or farmer.username)
        ),
        "initials": (
            profile.initials
            if profile
            else (farmer.username[:2] or "F").upper()
        ),
        "profile_picture_url": (
            profile.profile_picture.url
            if (profile and profile.profile_picture)
            else ""
        ),
        "bio": profile.bio if profile else "",
        "farm_name": profile.farm_name if profile else "",
        "location": profile.location if profile else "",
        "formatted_land_size": profile.formatted_land_size if profile else "",
        "soil_type": profile.soil_type if profile else "",
        "preferred_crops_list": profile.preferred_crops_list if profile else [],
        "member_since": farmer.date_joined,
        "is_own_profile": farmer.pk == request.user.pk,
    }

    return render(
        request,
        "community/public_profile.html",
        {
            "public_profile": public_profile,
            "public_stats": public_stats,
            "page_obj": page_obj,
            "comment_form": PostCommentForm(),
            "max_comment_length": MAX_COMMENT_LENGTH,
        },
    )

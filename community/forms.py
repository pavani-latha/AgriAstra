from pathlib import Path

from django import forms
from django.core.exceptions import ValidationError
from PIL import Image, UnidentifiedImageError

from .models import CommunityPost, PostComment

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}
MAX_UPLOAD_SIZE_MB = 5
MAX_UPLOAD_SIZE_BYTES = MAX_UPLOAD_SIZE_MB * 1024 * 1024
MIN_DIMENSION = 32
MAX_PIXELS = 25_000_000
MAX_POST_LENGTH = 2000
MAX_COMMENT_LENGTH = 1000


class CommunityPostForm(forms.ModelForm):
    """Validates farmer community post content and optional image uploads."""

    content = forms.CharField(
        label="Share with the community",
        max_length=MAX_POST_LENGTH,
        required=True,
        error_messages={
            "required": "Please write something before sharing your post.",
            "max_length": f"Posts must be {MAX_POST_LENGTH} characters or fewer.",
        },
        widget=forms.Textarea(
            attrs={
                "class": "form-control community-textarea",
                "rows": 3,
                "maxlength": MAX_POST_LENGTH,
                "placeholder": "Ask a question, share a crop update, or exchange a farming tip...",
            }
        ),
    )
    # Use FileField so size and extension checks run before Pillow parses bytes.
    image = forms.FileField(
        label="Attach Photo (Optional)",
        required=False,
        help_text=f"JPG, JPEG, PNG, or WEBP • Max {MAX_UPLOAD_SIZE_MB} MB.",
        widget=forms.FileInput(
            attrs={
                "class": "form-control d-none",
                "id": "postImageInput",
                "accept": ".jpg,.jpeg,.png,.webp,image/jpeg,image/png,image/webp",
            }
        ),
    )
    remove_image = forms.BooleanField(
        label="Remove attached photo",
        required=False,
        widget=forms.CheckboxInput(
            attrs={
                "class": "form-check-input",
                "id": "removePostImage",
            }
        ),
    )

    class Meta:
        model = CommunityPost
        fields = ("content", "image")

    def clean_content(self) -> str:
        text = (self.cleaned_data.get("content") or "").strip()
        if not text:
            raise ValidationError("Please write something before sharing your post.")
        if len(text) > MAX_POST_LENGTH:
            raise ValidationError(
                f"Posts must be {MAX_POST_LENGTH} characters or fewer."
            )
        return text

    def clean_image(self):
        # Only validate newly uploaded files; never re-process existing FieldFile instances.
        upload = self.files.get("image")
        if not upload:
            return None

        if upload.size > MAX_UPLOAD_SIZE_BYTES:
            size_mb = upload.size / (1024 * 1024)
            raise ValidationError(
                f"Image file is too large ({size_mb:.1f} MB). Maximum allowed size is {MAX_UPLOAD_SIZE_MB} MB."
            )

        ext = Path(upload.name).suffix.lower()
        if ext not in ALLOWED_EXTENSIONS:
            raise ValidationError(
                "Unsupported file format. Please upload a JPG, JPEG, PNG, or WEBP image."
            )

        try:
            upload.seek(0)
            with Image.open(upload) as img:
                img_format = (img.format or "").upper()
                width, height = img.size
                img.verify()
        except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
            raise ValidationError(
                "The uploaded file is corrupted or not a valid image. Please upload another photo."
            )
        finally:
            upload.seek(0)

        if img_format not in ALLOWED_FORMATS:
            raise ValidationError(
                "Unsupported image content. Only real JPEG, PNG, and WEBP images are accepted."
            )

        if width < MIN_DIMENSION or height < MIN_DIMENSION:
            raise ValidationError(
                f"Image resolution is too small ({width}×{height} px). Please upload a clearer photo (at least {MIN_DIMENSION}×{MIN_DIMENSION} px)."
            )

        if width * height > MAX_PIXELS:
            raise ValidationError(
                "Image dimensions are too large. Please resize the photo and try again."
            )

        return upload


class PostCommentForm(forms.ModelForm):
    """Validates farmer comments on community posts."""

    content = forms.CharField(
        label="Comment",
        max_length=MAX_COMMENT_LENGTH,
        required=True,
        error_messages={
            "required": "Please write a comment before posting.",
            "max_length": f"Comments must be {MAX_COMMENT_LENGTH} characters or fewer.",
        },
        widget=forms.Textarea(
            attrs={
                "class": "form-control community-comment-input",
                "rows": 1,
                "maxlength": MAX_COMMENT_LENGTH,
                "placeholder": "Write a helpful reply...",
            }
        ),
    )

    class Meta:
        model = PostComment
        fields = ("content",)

    def clean_content(self) -> str:
        text = (self.cleaned_data.get("content") or "").strip()
        if not text:
            raise ValidationError("Please write a comment before posting.")
        if len(text) > MAX_COMMENT_LENGTH:
            raise ValidationError(
                f"Comments must be {MAX_COMMENT_LENGTH} characters or fewer."
            )
        return text

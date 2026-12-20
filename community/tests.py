import io
import shutil
import tempfile
from pathlib import Path

from django.contrib.auth import get_user_model
from django.core.files.uploadedfile import SimpleUploadedFile
from django.db import IntegrityError, transaction
from django.test import TestCase, override_settings
from django.urls import reverse
from PIL import Image

from accounts.models import FarmerProfile

from .forms import MAX_UPLOAD_SIZE_BYTES, CommunityPostForm, PostCommentForm
from .models import CommunityPost, PostComment, PostLike

User = get_user_model()


def _make_image_bytes(fmt: str = "PNG", size: tuple[int, int] = (128, 128), color=(46, 125, 79)) -> bytes:
    buf = io.BytesIO()
    img = Image.new("RGB", size, color=color)
    img.save(buf, format=fmt)
    return buf.getvalue()


def _make_uploaded_image(name: str = "field.png", fmt: str = "PNG", size: tuple[int, int] = (128, 128)) -> SimpleUploadedFile:
    content_type = {
        "PNG": "image/png",
        "JPEG": "image/jpeg",
        "WEBP": "image/webp",
    }[fmt]
    return SimpleUploadedFile(name, _make_image_bytes(fmt=fmt, size=size), content_type=content_type)


class CommunityFormTests(TestCase):
    def test_valid_text_and_image_post_form(self):
        for name, fmt in (("a.jpg", "JPEG"), ("b.png", "PNG"), ("c.webp", "WEBP")):
            form = CommunityPostForm(
                data={"content": "  Healthy paddy crop this season!  "},
                files={"image": _make_uploaded_image(name=name, fmt=fmt)},
            )
            self.assertTrue(form.is_valid(), f"{name}: {form.errors}")
            self.assertEqual(form.cleaned_data["content"], "Healthy paddy crop this season!")

    def test_empty_and_too_long_post_rejected(self):
        self.assertFalse(CommunityPostForm(data={"content": "   "}).is_valid())
        self.assertFalse(CommunityPostForm(data={"content": "x" * 2001}).is_valid())

    def test_invalid_post_images_rejected(self):
        cases = [
            (SimpleUploadedFile("notes.txt", b"hello", content_type="text/plain"), "Unsupported file format"),
            (SimpleUploadedFile("fake.jpg", b"not-an-image", content_type="image/jpeg"), "corrupted or not a valid"),
            (
                SimpleUploadedFile(
                    "huge.jpg",
                    b"\xff\xd8\xff" + b"0" * (MAX_UPLOAD_SIZE_BYTES + 1024),
                    content_type="image/jpeg",
                ),
                "too large",
            ),
            (_make_uploaded_image(name="tiny.png", fmt="PNG", size=(16, 16)), "too small"),
        ]
        for upload, expected in cases:
            with self.subTest(name=upload.name):
                form = CommunityPostForm(data={"content": "Photo post"}, files={"image": upload})
                self.assertFalse(form.is_valid())
                self.assertIn(expected, " ".join(form.errors["image"]))

    def test_comment_form_validation(self):
        self.assertTrue(PostCommentForm(data={"content": "  Great tip!  "}).is_valid())
        self.assertFalse(PostCommentForm(data={"content": "   "}).is_valid())
        self.assertFalse(PostCommentForm(data={"content": "c" * 1001}).is_valid())


class CommunityViewTests(TestCase):
    def setUp(self):
        self.temp_media = tempfile.mkdtemp()
        self.media_override = override_settings(MEDIA_ROOT=self.temp_media)
        self.media_override.enable()

        self.farmer_a = User.objects.create_user(
            username="comm_farmer_a",
            password="StrongPassword!1",
            first_name="Arjun",
            last_name="Reddy",
            email="arjun_private@example.com",
        )
        profile_a = self.farmer_a.farmer_profile
        profile_a.phone_number = "+91 9876500001"
        profile_a.farm_name = "Green Meadow"
        profile_a.location = "Guntur, AP"
        profile_a.soil_type = "Black"
        profile_a.land_size = 5
        profile_a.preferred_crops = "Cotton, Chilli"
        profile_a.bio = "Growing sustainable cotton."
        profile_a.save()

        self.farmer_b = User.objects.create_user(
            username="comm_farmer_b",
            password="StrongPassword!2",
            first_name="Meena",
            last_name="Devi",
            email="meena_private@example.com",
        )

    def tearDown(self):
        self.media_override.disable()
        shutil.rmtree(self.temp_media, ignore_errors=True)

    def test_unauthenticated_access_redirects_to_login(self):
        post = CommunityPost.objects.create(author=self.farmer_a, content="Hello farmers")
        comment = PostComment.objects.create(post=post, author=self.farmer_a, content="Nice")

        get_urls = [
            reverse("community:feed"),
            reverse("community:post_detail", kwargs={"pk": post.pk}),
            reverse("community:edit_post", kwargs={"pk": post.pk}),
            reverse("community:edit_comment", kwargs={"pk": comment.pk}),
            reverse("community:farmer_profile", kwargs={"username": self.farmer_a.username}),
        ]
        for url in get_urls:
            resp = self.client.get(url)
            self.assertEqual(resp.status_code, 302)
            self.assertTrue(resp["Location"].startswith("/accounts/login/"))

        post_urls = [
            reverse("community:create_post"),
            reverse("community:delete_post", kwargs={"pk": post.pk}),
            reverse("community:toggle_like", kwargs={"pk": post.pk}),
            reverse("community:add_comment", kwargs={"pk": post.pk}),
            reverse("community:delete_comment", kwargs={"pk": comment.pk}),
        ]
        for url in post_urls:
            resp = self.client.post(url, data={"content": "Blocked"})
            self.assertEqual(resp.status_code, 302)
            self.assertTrue(resp["Location"].startswith("/accounts/login/"))

    def test_feed_empty_state_navbar_and_dashboard_integration(self):
        self.client.force_login(self.farmer_a)
        dash = self.client.get(reverse("dashboard:home"))
        self.assertEqual(dash.status_code, 200)
        self.assertContains(dash, reverse("community:feed"))
        self.assertContains(dash, "Open Community")

        feed = self.client.get(reverse("community:feed"))
        self.assertEqual(feed.status_code, 200)
        self.assertContains(feed, "No community posts yet")
        self.assertContains(feed, "csrfmiddlewaretoken")
        self.assertContains(feed, 'class="nav-link active"')

    def test_feed_ordering_and_pagination(self):
        for i in range(10):
            CommunityPost.objects.create(author=self.farmer_a, content=f"Farmer post #{i}")

        self.client.force_login(self.farmer_a)
        page1 = self.client.get(reverse("community:feed"))
        self.assertEqual(page1.status_code, 200)
        # Newest first: post #9 on page 1, post #0 on page 2
        self.assertContains(page1, "Farmer post #9")
        self.assertNotContains(page1, "Farmer post #0")
        self.assertContains(page1, "Page 1 of 2")

        page2 = self.client.get(reverse("community:feed") + "?page=2")
        self.assertEqual(page2.status_code, 200)
        self.assertContains(page2, "Farmer post #0")
        self.assertContains(page2, "Page 2 of 2")

    def test_create_edit_delete_post_and_image_lifecycle(self):
        self.client.force_login(self.farmer_a)

        # Create post with image
        img1 = _make_uploaded_image("crop1.png", "PNG", (128, 128))
        res = self.client.post(
            reverse("community:create_post"),
            data={"content": "First drip irrigation test!", "image": img1},
            follow=True,
        )
        self.assertEqual(res.status_code, 200)
        self.assertEqual(CommunityPost.objects.count(), 1)
        post = CommunityPost.objects.get()
        first_path = Path(post.image.path)
        self.assertTrue(first_path.is_file())
        self.assertContains(res, "First drip irrigation test!")
        self.assertContains(res, "Arjun Reddy")
        self.assertContains(res, "IST")

        # Edit text only -> keeps existing image
        self.client.post(
            reverse("community:edit_post", kwargs={"pk": post.pk}),
            data={"content": "Updated drip irrigation results."},
            follow=True,
        )
        post.refresh_from_db()
        self.assertEqual(post.content, "Updated drip irrigation results.")
        self.assertEqual(Path(post.image.path), first_path)
        self.assertTrue(first_path.is_file())

        # Invalid replacement image -> keeps existing image and rejects
        bad_img = SimpleUploadedFile("bad.txt", b"text", content_type="text/plain")
        bad_res = self.client.post(
            reverse("community:edit_post", kwargs={"pk": post.pk}),
            data={"content": "Should not save", "image": bad_img},
        )
        self.assertEqual(bad_res.status_code, 200)
        self.assertContains(bad_res, "Unsupported file format")
        post.refresh_from_db()
        self.assertEqual(Path(post.image.path), first_path)

        # Remove image checkbox deletes image file
        self.client.post(
            reverse("community:edit_post", kwargs={"pk": post.pk}),
            data={"content": "Text only now", "remove_image": "on"},
            follow=True,
        )
        post.refresh_from_db()
        self.assertFalse(bool(post.image))
        self.assertFalse(first_path.exists())

        # Delete post with a new image removes both row and file
        img2 = _make_uploaded_image("crop2.jpg", "JPEG", (128, 128))
        self.client.post(
            reverse("community:edit_post", kwargs={"pk": post.pk}),
            data={"content": "To be deleted", "image": img2},
        )
        post.refresh_from_db()
        second_path = Path(post.image.path)
        self.assertTrue(second_path.is_file())

        del_res = self.client.post(reverse("community:delete_post", kwargs={"pk": post.pk}), follow=True)
        self.assertEqual(del_res.status_code, 200)
        self.assertEqual(CommunityPost.objects.count(), 0)
        self.assertFalse(second_path.exists())

    def test_post_ownership_enforced(self):
        post = CommunityPost.objects.create(author=self.farmer_a, content="Farmer A post")
        self.client.force_login(self.farmer_b)

        self.assertEqual(self.client.get(reverse("community:edit_post", kwargs={"pk": post.pk})).status_code, 403)
        self.assertEqual(
            self.client.post(reverse("community:edit_post", kwargs={"pk": post.pk}), data={"content": "Tampered"}).status_code,
            403,
        )
        self.assertEqual(self.client.post(reverse("community:delete_post", kwargs={"pk": post.pk})).status_code, 403)
        post.refresh_from_db()
        self.assertEqual(post.content, "Farmer A post")

    def test_likes_toggle_and_duplicate_prevention(self):
        post = CommunityPost.objects.create(author=self.farmer_a, content="Mulching tip")

        # Database unique constraint prevents duplicates (use savepoint inside TestCase transaction)
        PostLike.objects.create(post=post, user=self.farmer_b)
        with self.assertRaises(IntegrityError):
            with transaction.atomic():
                PostLike.objects.create(post=post, user=self.farmer_b)

        # Toggle via AJAX: currently liked -> unlike
        self.client.force_login(self.farmer_b)
        url = reverse("community:toggle_like", kwargs={"pk": post.pk})
        res1 = self.client.post(url, HTTP_ACCEPT="application/json")
        self.assertEqual(res1.status_code, 200)
        self.assertEqual(res1.json(), {"post_id": post.pk, "liked": False, "likes_count": 0})

        # Toggle again -> like
        res2 = self.client.post(url, HTTP_ACCEPT="application/json")
        self.assertEqual(res2.status_code, 200)
        self.assertEqual(res2.json(), {"post_id": post.pk, "liked": True, "likes_count": 1})

    def test_comments_crud_and_ownership(self):
        post = CommunityPost.objects.create(author=self.farmer_a, content="When to sow wheat?")

        # Farmer B adds comment via AJAX
        self.client.force_login(self.farmer_b)
        add_res = self.client.post(
            reverse("community:add_comment", kwargs={"pk": post.pk}),
            data={"content": "In November after temperatures cool down."},
            HTTP_ACCEPT="application/json",
        )
        self.assertEqual(add_res.status_code, 201)
        payload = add_res.json()
        self.assertEqual(payload["comments_count"], 1)
        self.assertEqual(payload["author_display_name"], "Meena Devi")
        comment = PostComment.objects.get(pk=payload["id"])

        # Empty comment rejected
        bad_res = self.client.post(
            reverse("community:add_comment", kwargs={"pk": post.pk}),
            data={"content": "   "},
            HTTP_ACCEPT="application/json",
        )
        self.assertEqual(bad_res.status_code, 400)

        # Farmer A cannot edit or delete Farmer B's comment
        self.client.force_login(self.farmer_a)
        self.assertEqual(self.client.get(reverse("community:edit_comment", kwargs={"pk": comment.pk})).status_code, 403)
        self.assertEqual(
            self.client.post(reverse("community:edit_comment", kwargs={"pk": comment.pk}), data={"content": "Hacked"}).status_code,
            403,
        )
        self.assertEqual(self.client.post(reverse("community:delete_comment", kwargs={"pk": comment.pk})).status_code, 403)

        # Farmer B edits and deletes own comment
        self.client.force_login(self.farmer_b)
        self.client.post(
            reverse("community:edit_comment", kwargs={"pk": comment.pk}),
            data={"content": "Late October to November works well."},
            follow=True,
        )
        comment.refresh_from_db()
        self.assertEqual(comment.content, "Late October to November works well.")

        self.client.post(reverse("community:delete_comment", kwargs={"pk": comment.pk}), follow=True)
        self.assertEqual(PostComment.objects.count(), 0)

    def test_public_profile_hides_private_contact_details(self):
        CommunityPost.objects.create(author=self.farmer_a, content="Public cotton update")
        self.client.force_login(self.farmer_b)

        res = self.client.get(reverse("community:farmer_profile", kwargs={"username": self.farmer_a.username}))
        self.assertEqual(res.status_code, 200)
        # Safe public details shown
        self.assertContains(res, "Arjun Reddy")
        self.assertContains(res, "Green Meadow")
        self.assertContains(res, "Guntur, AP")
        self.assertContains(res, "Black Soil")
        self.assertContains(res, "Cotton")
        self.assertContains(res, "Public cotton update")
        # Private details MUST NOT appear
        self.assertNotContains(res, "arjun_private@example.com")
        self.assertNotContains(res, "+91 9876500001")
        self.assertNotContains(res, "9876500001")

    def test_legacy_user_without_profile_renders_in_feed_and_public_profile(self):
        FarmerProfile.objects.filter(user=self.farmer_b).delete()
        CommunityPost.objects.create(author=self.farmer_b, content="Legacy farmer post")

        self.client.force_login(self.farmer_a)
        feed = self.client.get(reverse("community:feed"))
        self.assertEqual(feed.status_code, 200)
        self.assertContains(feed, "Legacy farmer post")

        pub = self.client.get(reverse("community:farmer_profile", kwargs={"username": self.farmer_b.username}))
        self.assertEqual(pub.status_code, 200)
        self.assertContains(pub, "Meena Devi")

    def test_xss_escaped_in_posts_and_comments(self):
        post = CommunityPost.objects.create(
            author=self.farmer_a,
            content="<script>alert('post-xss')</script>",
        )
        PostComment.objects.create(
            post=post,
            author=self.farmer_b,
            content="<img src=x onerror=alert('comment-xss')>",
        )
        self.client.force_login(self.farmer_a)
        res = self.client.get(reverse("community:post_detail", kwargs={"pk": post.pk}))
        self.assertNotContains(res, "<script>alert('post-xss')</script>")
        self.assertNotContains(res, "<img src=x onerror=alert('comment-xss')>")
        self.assertContains(res, "&lt;script&gt;alert")

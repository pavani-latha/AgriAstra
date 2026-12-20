from django.contrib import messages
from django.contrib.auth import login, logout
from django.contrib.auth.decorators import login_required
from django.contrib.auth.forms import AuthenticationForm, UserCreationForm
from django.shortcuts import redirect, render
from django.views.decorators.http import require_POST

from chatbot.models import ChatMessage
from crop_recommendation.models import CropRecommendation
from disease_detection.models import DiseaseDetection
from fertilizer_recommendation.models import FertilizerRecommendation

from .forms import (
    MAX_UPLOAD_SIZE_MB,
    FarmerProfileForm,
    UserPersonalDetailsForm,
)
from .models import FarmerProfile


def register_view(request):
    if request.method == "POST":
        form = UserCreationForm(request.POST)

        if form.is_valid():
            form.save()
            messages.success(request, "Registration successful! Please log in.")
            return redirect("accounts:login")
    else:
        form = UserCreationForm()

    return render(request, "accounts/register.html", {"form": form})


def login_view(request):
    if request.method == "POST":
        form = AuthenticationForm(request, data=request.POST)

        if form.is_valid():
            user = form.get_user()
            login(request, user)
            return redirect("dashboard:home")
    else:
        form = AuthenticationForm()

    return render(request, "accounts/login.html", {"form": form})


@require_POST
def logout_view(request):
    logout(request)
    messages.info(request, "You have been logged out.")
    return redirect("accounts:login")


def _get_or_create_profile(user) -> FarmerProfile:
    profile, _ = FarmerProfile.objects.get_or_create(user=user)
    return profile


def _delete_stored_file(storage, name: str) -> None:
    """Safely remove an obsolete profile picture file from storage."""
    if not storage or not name:
        return
    try:
        if storage.exists(name):
            storage.delete(name)
    except OSError:
        pass


@login_required
def profile_view(request):
    """Display the authenticated farmer's own profile and farm summary."""
    profile = _get_or_create_profile(request.user)
    stats = {
        "crops_count": CropRecommendation.objects.filter(farmer=request.user).count(),
        "fertilizers_count": FertilizerRecommendation.objects.filter(farmer=request.user).count(),
        "scans_count": DiseaseDetection.objects.filter(farmer=request.user).count(),
        "chats_count": ChatMessage.objects.filter(farmer=request.user).count(),
    }
    return render(
        request,
        "accounts/profile.html",
        {
            "profile": profile,
            "stats": stats,
        },
    )


@login_required
def edit_profile_view(request):
    """Edit and save strictly the authenticated farmer's own profile."""
    profile = _get_or_create_profile(request.user)

    if request.method == "POST":
        old_picture_name = profile.profile_picture.name if profile.profile_picture else ""
        old_storage = profile.profile_picture.storage if old_picture_name else None

        user_form = UserPersonalDetailsForm(request.POST, instance=request.user)
        profile_form = FarmerProfileForm(request.POST, request.FILES, instance=profile)
        if user_form.is_valid() and profile_form.is_valid():
            uploaded_picture = (
                profile_form.cleaned_data.get("profile_picture")
                if "profile_picture" in request.FILES
                else None
            )
            remove_picture = profile_form.cleaned_data.get("remove_profile_picture")

            user_form.save()
            updated_profile = profile_form.save(commit=False)
            updated_profile.user = request.user

            delete_old = False
            if uploaded_picture:
                uploaded_picture.seek(0)
                updated_profile.profile_picture = uploaded_picture
                delete_old = bool(old_picture_name)
            elif remove_picture:
                updated_profile.profile_picture = None
                delete_old = bool(old_picture_name)
            else:
                # Preserve existing picture when no new file is uploaded.
                updated_profile.profile_picture.name = old_picture_name

            updated_profile.save()
            if delete_old:
                _delete_stored_file(old_storage, old_picture_name)

            messages.success(request, "Your profile has been updated successfully.")
            return redirect("accounts:profile")
        # Reload persisted profile so invalid submissions still display the saved picture.
        profile.refresh_from_db()
    else:
        user_form = UserPersonalDetailsForm(instance=request.user)
        profile_form = FarmerProfileForm(instance=profile)

    return render(
        request,
        "accounts/profile_edit.html",
        {
            "profile": profile,
            "user_form": user_form,
            "profile_form": profile_form,
            "max_upload_mb": MAX_UPLOAD_SIZE_MB,
        },
    )

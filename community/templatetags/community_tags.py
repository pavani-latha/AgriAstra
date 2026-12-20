from django import template
from django.core.exceptions import ObjectDoesNotExist

register = template.Library()


def _safe_profile(user):
    if not user:
        return None
    try:
        return user.farmer_profile
    except ObjectDoesNotExist:
        return None


@register.filter
def farmer_display_name(user) -> str:
    if not user:
        return "Farmer"
    full_name = user.get_full_name().strip()
    return full_name or user.username


@register.filter
def farmer_initials(user) -> str:
    if not user:
        return "F"
    first = (user.first_name or "").strip()
    last = (user.last_name or "").strip()
    if first and last:
        return f"{first[0]}{last[0]}".upper()
    if first:
        return first[:2].upper()
    return (user.username or "F")[:2].upper()


@register.filter
def farmer_avatar_url(user) -> str:
    profile = _safe_profile(user)
    if profile and profile.profile_picture:
        return profile.profile_picture.url
    return ""


@register.filter
def farmer_location(user) -> str:
    profile = _safe_profile(user)
    if profile and profile.location:
        return profile.location
    return ""

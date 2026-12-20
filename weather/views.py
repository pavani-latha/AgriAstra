from django.contrib.auth.decorators import login_required
from django.core.exceptions import ObjectDoesNotExist
from django.shortcuts import render

from .forms import LocationSearchForm
from .services import WeatherServiceError, get_weather_for_location


def _get_saved_farm_location(user) -> str:
    try:
        profile = user.farmer_profile
    except ObjectDoesNotExist:
        return ""
    return (profile.location or "").strip()


@login_required
def weather_home(request):
    """Display current weather, 7-day forecast, and general farming suggestions."""
    saved_location = _get_saved_farm_location(request.user)
    raw_query = request.GET.get("location")
    use_saved = request.GET.get("use_saved") == "1"

    weather_data = None
    error_message = ""
    searched_location = ""
    using_saved_location = False

    if use_saved:
        if saved_location:
            form = LocationSearchForm(data={"location": saved_location})
            using_saved_location = True
        else:
            form = LocationSearchForm()
            error_message = (
                "You haven't saved a farm location in your profile yet. "
                "Add one in Edit Profile or search for a town or city above."
            )
    elif raw_query is not None:
        form = LocationSearchForm(data={"location": raw_query})
        using_saved_location = bool(
            saved_location and raw_query.strip().lower() == saved_location.lower()
        )
    elif saved_location:
        form = LocationSearchForm(data={"location": saved_location})
        using_saved_location = True
    else:
        form = LocationSearchForm()

    if form.is_bound and form.is_valid():
        searched_location = form.cleaned_data["location"]
        try:
            weather_data = get_weather_for_location(searched_location)
        except WeatherServiceError as exc:
            error_message = exc.user_message
    elif form.is_bound and not form.is_valid():
        error_message = " ".join(form.errors.get("location", []))

    return render(
        request,
        "weather/home.html",
        {
            "form": form,
            "saved_location": saved_location,
            "searched_location": searched_location,
            "using_saved_location": using_saved_location,
            "weather": weather_data,
            "error_message": error_message,
        },
    )

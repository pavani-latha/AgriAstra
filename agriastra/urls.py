"""Root URL configuration for AgriAstra."""

from django.conf import settings
from django.conf.urls.static import static
from django.contrib import admin
from django.urls import include, path

urlpatterns = [
    path("admin/", admin.site.urls),
    path("", include("dashboard.urls")),
    path("accounts/", include("accounts.urls")),
    path("crops/", include("crop_recommendation.urls")),
    path("fertilizer/", include("fertilizer_recommendation.urls")),
    path("disease/", include("disease_detection.urls")),
    path("chatbot/", include("chatbot.urls")),
    path("community/", include("community.urls")),
    path("weather/", include("weather.urls")),
]

# Serve uploaded media files during local development only.
if settings.DEBUG:
    urlpatterns += static(settings.MEDIA_URL, document_root=settings.MEDIA_ROOT)

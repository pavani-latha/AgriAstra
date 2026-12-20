from django.urls import path

from . import views

app_name = "disease_detection"

urlpatterns = [
    path("", views.detect_disease, name="detect"),
    path("result/<int:pk>/", views.detection_result, name="result"),
    path("history/", views.detection_history, name="history"),
]

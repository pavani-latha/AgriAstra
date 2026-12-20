from django.urls import path

from . import views

app_name = "fertilizer_recommendation"

urlpatterns = [
    path("", views.recommend_fertilizer, name="recommend"),
    path("result/<int:pk>/", views.fertilizer_result, name="result"),
    path("history/", views.fertilizer_history, name="history"),
]

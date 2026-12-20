from django.urls import path

from . import views

app_name = "crop_recommendation"

urlpatterns = [
    path("", views.recommend_crop, name="recommend"),
    path("result/<int:pk>/", views.recommendation_result, name="result"),
    path("history/", views.recommendation_history, name="history"),
]

from django.urls import path
from . import views

app_name = "detector"

urlpatterns = [
    path("", views.index, name="index"),
    path("api/analyze/", views.analyze, name="analyze"),
    path("api/history/", views.history, name="history"),
    path("api/status/", views.status, name="status"),
]

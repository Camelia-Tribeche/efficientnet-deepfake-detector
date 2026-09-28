from django.contrib import admin
from .models import AnalysisResult


@admin.register(AnalysisResult)
class AnalysisResultAdmin(admin.ModelAdmin):
    list_display = ("video_name", "ensemble_probability", "n_models_used", "created_at")
    readonly_fields = [f.name for f in AnalysisResult._meta.fields]
    ordering = ("-created_at",)

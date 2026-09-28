from django.db import models


class AnalysisResult(models.Model):
    video_name = models.CharField(max_length=255)
    profile = models.CharField(max_length=50, default="faceforensics")
    ensemble_probability = models.FloatField()
    threshold_used = models.FloatField(default=0.37)
    aggregation = models.CharField(max_length=20, default="mean")
    n_models_used = models.PositiveIntegerField(default=1)
    model_names = models.CharField(max_length=500, blank=True)
    n_frames_scanned = models.PositiveIntegerField(default=0)
    n_faces_detected = models.PositiveIntegerField(default=0)
    per_frame_probs_json = models.TextField(blank=True)
    per_model_json = models.TextField(blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]

    def verdict(self, threshold=None):
        t = threshold if threshold is not None else self.threshold_used
        return "fake" if self.ensemble_probability >= t else "real"

    def __str__(self):
        return f"{self.video_name} ({self.ensemble_probability:.3f}) - {self.created_at:%Y-%m-%d %H:%M}"

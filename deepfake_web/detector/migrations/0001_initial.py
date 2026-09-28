from django.db import migrations, models


class Migration(migrations.Migration):

    initial = True

    dependencies = []

    operations = [
        migrations.CreateModel(
            name="AnalysisResult",
            fields=[
                ("id", models.BigAutoField(auto_created=True, primary_key=True, serialize=False, verbose_name="ID")),
                ("video_name", models.CharField(max_length=255)),
                ("profile", models.CharField(default="faceforensics", max_length=50)),
                ("ensemble_probability", models.FloatField()),
                ("threshold_used", models.FloatField(default=0.37)),
                ("aggregation", models.CharField(default="mean", max_length=20)),
                ("n_models_used", models.PositiveIntegerField(default=1)),
                ("model_names", models.CharField(blank=True, max_length=500)),
                ("n_frames_scanned", models.PositiveIntegerField(default=0)),
                ("n_faces_detected", models.PositiveIntegerField(default=0)),
                ("per_frame_probs_json", models.TextField(blank=True)),
                ("per_model_json", models.TextField(blank=True)),
                ("created_at", models.DateTimeField(auto_now_add=True)),
            ],
            options={
                "ordering": ["-created_at"],
            },
        ),
    ]

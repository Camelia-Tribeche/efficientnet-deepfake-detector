import json
import tempfile
from pathlib import Path

from django.conf import settings
from django.http import JsonResponse
from django.shortcuts import render
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_http_methods

from .models import AnalysisResult
from .ml.inference import analyze_video, list_profiles, get_models


def index(request):
    return render(request, "detector/index.html", {})


@csrf_exempt
@require_http_methods(["POST"])
def analyze(request):
    video_file = request.FILES.get("video")
    aggregation = request.POST.get("aggregation", "mean")
    if aggregation not in ("mean", "median"):
        aggregation = "mean"
    profile = request.POST.get("profile", settings.DEFAULT_PROFILE)
    if profile not in settings.MODEL_PROFILES:
        profile = settings.DEFAULT_PROFILE

    if not video_file:
        return JsonResponse({"error": "no_video", "message": "Aucun fichier video recu."}, status=400)

    max_size = getattr(settings, "MAX_UPLOAD_SIZE_BYTES", 200 * 1024 * 1024)
    if video_file.size > max_size:
        return JsonResponse({
            "error": "file_too_large",
            "message": f"Fichier trop volumineux (max {max_size // (1024*1024)} Mo).",
        }, status=400)

    suffix = Path(video_file.name).suffix or ".mp4"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        for chunk in video_file.chunks():
            tmp.write(chunk)
        tmp_path = tmp.name

    try:
        result = analyze_video(tmp_path, profile=profile, aggregation=aggregation)
    except ValueError as e:
        return JsonResponse({"error": "analysis_failed", "message": str(e)}, status=422)
    except RuntimeError as e:
        return JsonResponse({"error": "server_not_ready", "message": str(e)}, status=503)
    finally:
        Path(tmp_path).unlink(missing_ok=True)

    record = AnalysisResult.objects.create(
        video_name=video_file.name,
        profile=result["profile"],
        ensemble_probability=result["ensemble_prob"],
        threshold_used=result["default_threshold"],
        aggregation=aggregation,
        n_models_used=len(result["per_model"]),
        model_names=", ".join(m["name"] for m in result["per_model"]),
        n_frames_scanned=result["n_frames_scanned"],
        n_faces_detected=result["n_faces_detected"],
        per_frame_probs_json=json.dumps(result["frame_probs_ensemble"]),
        per_model_json=json.dumps([
            {"name": m["name"], "video_prob": m["video_prob"]} for m in result["per_model"]
        ]),
    )

    return JsonResponse({
        "id": record.id,
        "video_name": record.video_name,
        "profile": result["profile"],
        "ensemble_probability": result["ensemble_prob"],
        "default_threshold": result["default_threshold"],
        "aggregation": aggregation,
        "n_models_used": len(result["per_model"]),
        "per_model": [
            {"name": m["name"], "video_prob": m["video_prob"], "frame_probs": m["frame_probs"]}
            for m in result["per_model"]
        ],
        "frame_probs_ensemble": result["frame_probs_ensemble"],
        "n_frames_scanned": result["n_frames_scanned"],
        "n_faces_detected": result["n_faces_detected"],
        "created_at": record.created_at.isoformat(),
    })


def history(request):
    items = []
    for r in AnalysisResult.objects.all()[:50]:
        items.append({
            "id": r.id,
            "video_name": r.video_name,
            "profile": r.profile,
            "ensemble_probability": r.ensemble_probability,
            "threshold_used": r.threshold_used,
            "verdict": r.verdict(),
            "aggregation": r.aggregation,
            "n_models_used": r.n_models_used,
            "model_names": r.model_names,
            "n_frames_scanned": r.n_frames_scanned,
            "created_at": r.created_at.isoformat(),
        })
    return JsonResponse({"results": items})


def status(request):
    """Permet au frontend de savoir quels profils sont reellement charges
    (fichiers .pt presents) avant d'autoriser un upload."""
    profiles = list_profiles()
    if not profiles:
        return JsonResponse({"ready": False, "message": "Aucun modele trouve sur le serveur."}, status=503)
    return JsonResponse({"ready": True, "profiles": profiles, "default_profile": settings.DEFAULT_PROFILE})

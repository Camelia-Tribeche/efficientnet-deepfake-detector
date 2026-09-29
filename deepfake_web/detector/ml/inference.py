"""
inference.py
-------------
Charge les modeles (par profil de detection) une seule fois chacun
(cache module-level), extrait les visages d'une video (MTCNN), fait
tourner l'inference frame par frame, et agrege en une decision video --
meme logique que predict_video.py / evaluate.py du projet d'entrainement
(moyenne des probabilites par defaut, mediane disponible en option).

Deux profils sont disponibles (voir settings.MODEL_PROFILES) :
  - "faceforensics" : ensemble a 3 modeles entraines sur FaceForensics++
    enrichi de DFDC. Seuil optimal mesure : 0.37.
  - "celebdf"        : ensemble a 2 modeles entraines sur Celeb-DF v2.
    Seuil par defaut 0.13, entre les seuils optimaux des deux modeles
    (0.12 et 0.15), non optimise specifiquement pour l'ensemble.

Le seuil n'affecte que le VERDICT, jamais la probabilite brute retournee :
le frontend peut donc rejouer le verdict pour un autre seuil sans
re-appeler le backend.
"""
import statistics
import threading

import cv2
import torch
from PIL import Image
from torchvision import transforms

from .model_def import build_model
from django.conf import settings

FRAME_STRIDE = 15
MAX_FRAMES = 25

_lock = threading.Lock()
_cache = {}          # profile_name -> {"models": [...], ...}
_mtcnn_cache = {}     # device -> MTCNN instance (partage entre profils)


def _get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _build_transform(image_size, grayscale):
    norm = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    tf = [transforms.Resize((image_size, image_size))]
    if grayscale:
        tf.append(transforms.Grayscale(num_output_channels=3))
    tf += [transforms.ToTensor(), norm]
    return transforms.Compose(tf)


def _load_one(path, display_name, device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = build_model(ckpt["model_name"], pretrained=False, dropout=ckpt.get("dropout", 0.4))
    model.load_state_dict(ckpt["model_state"])
    model.to(device)
    model.eval()
    return {
        "display_name": display_name,
        "model": model,
        "transform": _build_transform(ckpt.get("image_size", 224), ckpt.get("grayscale", False)),
        "image_size": ckpt.get("image_size", 224),
    }


def list_profiles():
    """Renvoie les profils dont au moins un checkpoint existe sur disque,
    avec leur libelle et seuil par defaut -- utilise par la vue /api/status/
    pour informer le frontend de ce qui est reellement disponible."""
    available = {}
    for key, cfg in settings.MODEL_PROFILES.items():
        n_found = sum(1 for c in cfg["checkpoints"] if c["path"].exists())
        if n_found > 0:
            available[key] = {
                "label": cfg["label"],
                "default_threshold": cfg["default_threshold"],
                "n_models": n_found,
            }
    return available


def get_models(profile=None):
    """Charge (une seule fois, en cache) tous les checkpoints existants du
    profil demande. Thread-safe."""
    profile = profile or settings.DEFAULT_PROFILE
    if profile not in settings.MODEL_PROFILES:
        raise ValueError(f"Profil inconnu : {profile}")

    with _lock:
        if profile in _cache:
            return _cache[profile], _cache["_mtcnn"], _cache["_device"]

        device = _get_device()
        cfg = settings.MODEL_PROFILES[profile]
        loaded = [
            _load_one(c["path"], c["display_name"], device)
            for c in cfg["checkpoints"] if c["path"].exists()
        ]
        if not loaded:
            raise RuntimeError(
                f"Aucun checkpoint trouve pour le profil '{profile}'. "
                f"Placez les fichiers .pt attendus dans le dossier models/."
            )

        if "_mtcnn" not in _cache:
            from facenet_pytorch import MTCNN
            _cache["_mtcnn"] = MTCNN(image_size=224, margin=0, keep_all=False,
                                      post_process=False, device=device)
            _cache["_device"] = device

        _cache[profile] = loaded
        return loaded, _cache["_mtcnn"], _cache["_device"]


def _crop_face(mtcnn, frame_rgb, margin=0.2):
    img = Image.fromarray(frame_rgb)
    boxes, probs = mtcnn.detect(img)
    if boxes is None or len(boxes) == 0:
        return None
    best_idx = probs.argmax()
    x1, y1, x2, y2 = boxes[best_idx]
    w, h = x2 - x1, y2 - y1
    x1 -= w * margin
    y1 -= h * margin
    x2 += w * margin
    y2 += h * margin
    x1, y1 = max(0, int(x1)), max(0, int(y1))
    x2, y2 = min(img.width, int(x2)), min(img.height, int(y2))
    if x2 <= x1 or y2 <= y1:
        return None
    return img.crop((x1, y1, x2, y2))


def analyze_video(video_path, profile=None, aggregation="mean",
                   frame_stride=None, max_frames=None):
    """Retourne un dict avec les probabilites par modele, l'ensemble, et le
    sparkline par frame, pour le profil demande. Ne calcule AUCUN verdict
    ici -- le seuil est applique cote appelant puis rejouable cote
    frontend sans re-analyse."""
    profile = profile or settings.DEFAULT_PROFILE
    cfg = settings.MODEL_PROFILES[profile]
    frame_stride = frame_stride or cfg.get("frame_stride", FRAME_STRIDE)
    max_frames = max_frames or cfg.get("max_frames", MAX_FRAMES)
    models_list, mtcnn, device = get_models(profile)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError("Impossible d'ouvrir ce fichier video.")

    per_model_frame_probs = [[] for _ in models_list]
    frame_idx, saved, n_scanned = 0, 0, 0

    with torch.no_grad():
        while cap.isOpened() and saved < max_frames:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_idx % frame_stride == 0:
                n_scanned += 1
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                face = _crop_face(mtcnn, frame_rgb)
                if face is not None:
                    for i, m in enumerate(models_list):
                        face_resized = face.resize((m["image_size"], m["image_size"]))
                        x = m["transform"](face_resized).unsqueeze(0).to(device)
                        prob = torch.sigmoid(m["model"](x)).item()
                        per_model_frame_probs[i].append(prob)
                    saved += 1
            frame_idx += 1
    cap.release()

    n_faces = len(per_model_frame_probs[0]) if per_model_frame_probs else 0
    if n_faces == 0:
        raise ValueError("Aucun visage detecte dans cette video -- impossible d'analyser.")

    def agg(values):
        return statistics.median(values) if aggregation == "median" else statistics.mean(values)

    per_model_result = []
    for i, m in enumerate(models_list):
        per_model_result.append({
            "name": m["display_name"],
            "frame_probs": per_model_frame_probs[i],
            "video_prob": agg(per_model_frame_probs[i]),
        })

    ensemble_prob = agg([r["video_prob"] for r in per_model_result])

    max_len = max(len(p) for p in per_model_frame_probs)
    frame_probs_ensemble = []
    for idx in range(max_len):
        vals = [p[idx] for p in per_model_frame_probs if idx < len(p)]
        frame_probs_ensemble.append(sum(vals) / len(vals))

    return {
        "profile": profile,
        "default_threshold": settings.MODEL_PROFILES[profile]["default_threshold"],
        "per_model": per_model_result,
        "ensemble_prob": ensemble_prob,
        "frame_probs_ensemble": frame_probs_ensemble,
        "n_faces_detected": n_faces,
        "n_frames_scanned": n_scanned,
    }

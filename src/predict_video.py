"""
predict_video.py
------------------
Fait tourner le meilleur modèle sauvegardé sur UNE vidéo réelle, en dehors
du dataset (celle que veut voir l'encadrant : un "test réel", pas juste
une évaluation sur le test set déjà connu du pipeline).

Réutilise exactement la même chaîne de traitement que l'entraînement/
l'évaluation (MTCNN pour détecter/recadrer le visage, mêmes transforms de
normalisation) pour que la prédiction soit cohérente avec ce que le
modèle a appris -- pas une inférence "à la main" qui introduirait un
biais de prétraitement différent.

Usage :
    python predict_video.py --video ma_video.mp4 \
        --checkpoint ../outputs/effnet_b0_final.pt \
        --frame_stride 15 --max_frames 25
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from facenet_pytorch import MTCNN
from PIL import Image

from dataset import build_transforms
from model import build_model


def crop_face(mtcnn, frame_rgb, margin=0.2):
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=str, required=True,
                         help="Chemin vers la vidéo réelle à tester (.mp4)")
    parser.add_argument("--checkpoint", type=str, required=True,
                         help="Checkpoint du meilleur modèle sauvegardé (.pt)")
    parser.add_argument("--frame_stride", type=int, default=15,
                         help="Même valeur que celle utilisée à l'entraînement "
                              "(défaut aligné sur la recette v4)")
    parser.add_argument("--max_frames", type=int, default=25,
                         help="Nombre max de frames analysées")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    ckpt = torch.load(args.checkpoint, map_location=device)
    model_name = ckpt["model_name"]
    image_size = ckpt.get("image_size", 224)
    grayscale = ckpt.get("grayscale", False)
    dropout = ckpt.get("dropout", 0.4)

    model = build_model(model_name, pretrained=False, dropout=dropout)
    model.load_state_dict(ckpt["model_state"])
    model.to(device)
    model.eval()
    print(f"Modèle chargé : {model_name} (checkpoint: {args.checkpoint})")

    transform = build_transforms(image_size, train=False, grayscale=grayscale)
    mtcnn = MTCNN(image_size=image_size, margin=0, keep_all=False,
                  post_process=False, device=device)

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise FileNotFoundError(f"Impossible d'ouvrir la vidéo : {args.video}")

    frame_idx, saved = 0, 0
    frame_probs = []

    with torch.no_grad():
        while cap.isOpened() and saved < args.max_frames:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_idx % args.frame_stride == 0:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                face = crop_face(mtcnn, frame_rgb)
                if face is not None:
                    face = face.resize((image_size, image_size))
                    x = transform(face).unsqueeze(0).to(device)
                    prob = torch.sigmoid(model(x)).item()
                    frame_probs.append(prob)
                    saved += 1
                    print(f"  frame {frame_idx}: P(fake) = {prob:.4f}")
            frame_idx += 1
    cap.release()

    if not frame_probs:
        print("\n[!] Aucun visage détecté dans cette vidéo -- impossible de conclure.")
        return

    video_prob = float(np.mean(frame_probs))
    verdict = "FAKE" if video_prob > 0.5 else "REAL"

    print(f"\n{'='*50}")
    print(f"Vidéo testée   : {args.video}")
    print(f"Frames traitées: {len(frame_probs)}")
    print(f"P(fake) moyenne: {video_prob:.4f}")
    print(f"Verdict         : {verdict}")
    print(f"{'='*50}")


if __name__ == "__main__":
    main()
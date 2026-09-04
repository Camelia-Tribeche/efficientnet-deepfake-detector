"""
extract_frames.py
------------------
STEP 1 de l'article (Pokroy & Egorov 2021) : on baisse la fréquence de la
vidéo (on ne garde qu'une frame toutes les N), on détecte le visage avec
MTCNN, on le recadre, et on sauvegarde chaque visage comme une image JPG.

Chaque image de sortie est nommée :
    <split>/<label>/<video_id>__f<frame_idx>.jpg
ce qui permet, au moment de l'évaluation, de regrouper les frames par
video_id pour reconstituer une prédiction par vidéo (STEP 5 de l'article).

Usage:
    python extract_frames.py --manifest ../manifest.csv --dst ../data_frames \
        --frame_stride 30 --max_frames_per_video 15 --image_size 224
"""

import argparse
import csv
from pathlib import Path

import cv2
import torch
from facenet_pytorch import MTCNN
from PIL import Image
from tqdm import tqdm


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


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


def extract_from_video(mtcnn, video_path, frame_stride, max_frames, image_size):
    cap = cv2.VideoCapture(str(video_path))
    faces = []
    frame_idx = 0
    saved = 0
    while cap.isOpened() and saved < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % frame_stride == 0:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            face = crop_face(mtcnn, frame_rgb)
            if face is not None:
                face = face.resize((image_size, image_size))
                faces.append((frame_idx, face))
                saved += 1
        frame_idx += 1
    cap.release()
    return faces


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=str, required=True,
                         help="CSV produit par prepare_data.py")
    parser.add_argument("--dst", type=str, required=True,
                         help="Dossier de sortie (aura train/val/test/real|fake/)")
    parser.add_argument("--frame_stride", type=int, default=30,
                         help="On garde 1 frame toutes les N (article: 30)")
    parser.add_argument("--max_frames_per_video", type=int, default=15,
                         help="Nombre max de frames (visages) gardés par vidéo")
    parser.add_argument("--image_size", type=int, default=224)
    args = parser.parse_args()

    device = get_device()
    print(f"Device: {device}")
    mtcnn = MTCNN(image_size=args.image_size, margin=0, keep_all=False,
                  post_process=False, device=device)

    with open(args.manifest, newline="") as f:
        rows = list(csv.DictReader(f))

    dst_root = Path(args.dst)
    stats = {}

    for row in tqdm(rows, desc="Vidéos"):
        video_path = Path(row["video_path"])
        label = "fake" if int(row["label"]) == 1 else "real"
        split = row["split"]
        video_id = video_path.stem

        out_dir = dst_root / split / label
        out_dir.mkdir(parents=True, exist_ok=True)

        if not video_path.exists():
            print(f"[!] Introuvable, ignorée: {video_path}")
            continue

        faces = extract_from_video(mtcnn, video_path, args.frame_stride,
                                    args.max_frames_per_video, args.image_size)

        for frame_idx, face in faces:
            out_path = out_dir / f"{video_id}__f{frame_idx}.jpg"
            face.save(out_path)

        key = (split, label)
        stats[key] = stats.get(key, 0) + len(faces)

    print("\nRésumé (nombre de frames/visages extraits) :")
    for (split, label), n in sorted(stats.items()):
        print(f"  {split}/{label}: {n} images")


if __name__ == "__main__":
    main()

"""
extract_frames.py (reprise via progress.csv + --device cpu)
----------------------------------------------------------------
STEP 1 de l'article (Pokroy & Egorov 2021) : on baisse la fréquence de la
vidéo (on ne garde qu'une frame toutes les N), on détecte le visage avec
MTCNN, on le recadre, et on sauvegarde chaque visage comme une image JPG.

Chaque image de sortie est nommée :
    <split>/<label>/<video_id>__f<frame_idx>.jpg
(inchangé — compatible avec les frames déjà extraites précédemment).

REPRISE : fichier de progression, pas un scan du dossier de sortie
    Un fichier <dst>/.progress.csv retient chaque vidéo déjà traitée avec
    succès (split, label, video_id), écrit ligne par ligne juste APRÈS
    que ses frames aient été sauvegardées (jamais avant). Au relancement,
    ces vidéos sont sautées automatiquement.

    Pourquoi pas un scan de dossier (glob/iterdir) comme avant : sur
    Google Drive, la liste d'un dossier contenant des dizaines de
    milliers de fichiers s'est révélée peu fiable (listing parfois
    incomplet). Un petit fichier CSV à lire est beaucoup plus sûr,
    quelle que soit la taille du dossier de sortie.

    Utilisez --no_resume pour ignorer le fichier de progression et tout
    retraiter (ex: si vous avez changé --frame_stride ou --image_size).

--device cpu : force l'exécution sur CPU, utile quand le quota GPU
    gratuit (Colab/Kaggle) est épuisé. Plus lent, mais permet de
    continuer à avancer sans attendre.

Usage:
    python extract_frames.py --manifest ../manifest.csv --dst ../data_frames \
        --frame_stride 30 --max_frames_per_video 15 --image_size 224 \
        --device cpu
"""

import argparse
import csv
from pathlib import Path

import cv2
import torch
from facenet_pytorch import MTCNN
from PIL import Image
from tqdm import tqdm


def get_device(requested: str):
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def load_progress(progress_path: Path):
    """Retourne un set de clés (split, label, video_id) déjà traitées."""
    done = set()
    if progress_path.exists():
        with open(progress_path, newline="") as f:
            for row in csv.reader(f):
                if row:
                    done.add(tuple(row))
    return done


def mark_done(progress_path: Path, key):
    """Ajoute une ligne au fichier de progression (écriture immédiate,
    APRÈS que les frames aient été sauvegardées sur disque)."""
    with open(progress_path, "a", newline="") as f:
        csv.writer(f).writerow(key)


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
    parser.add_argument("--device", type=str, default="auto",
                         choices=["auto", "cpu", "cuda"],
                         help="'cpu' pour forcer le CPU si le quota GPU est épuisé")
    parser.add_argument("--no_resume", action="store_true",
                         help="Ignore le fichier de progression et retraite tout")
    args = parser.parse_args()

    device = get_device(args.device)
    print(f"Device: {device}")
    if device.type == "cpu":
        print("Mode CPU: plus lent, mais permet de continuer sans "
              "dépendre du quota GPU.")

    mtcnn = MTCNN(image_size=args.image_size, margin=0, keep_all=False,
                  post_process=False, device=device)

    with open(args.manifest, newline="") as f:
        rows = list(csv.DictReader(f))

    dst_root = Path(args.dst)
    dst_root.mkdir(parents=True, exist_ok=True)
    progress_path = dst_root / ".progress.csv"

    done_keys = set() if args.no_resume else load_progress(progress_path)
    if done_keys:
        print(f"Reprise: {len(done_keys)} vidéos déjà traitées, seront sautées.")

    stats = {}
    n_skipped = 0
    n_missing = 0
    n_processed = 0

    for row in tqdm(rows, desc="Vidéos"):
        video_path = Path(row["video_path"])
        label = "fake" if int(row["label"]) == 1 else "real"
        split = row["split"]
        video_id = video_path.stem
        key = (split, label, video_id)

        if key in done_keys:
            n_skipped += 1
            continue

        out_dir = dst_root / split / label
        out_dir.mkdir(parents=True, exist_ok=True)

        if not video_path.exists():
            print(f"[!] Introuvable, ignorée (sera retentée au prochain "
                  f"lancement): {video_path}")
            n_missing += 1
            continue

        faces = extract_from_video(mtcnn, video_path, args.frame_stride,
                                    args.max_frames_per_video, args.image_size)

        for frame_idx, face in faces:
            out_path = out_dir / f"{video_id}__f{frame_idx}.jpg"
            face.save(out_path)

        mark_done(progress_path, key)  # écrit tout de suite, pas à la fin

        n_processed += 1
        stat_key = (split, label)
        stats[stat_key] = stats.get(stat_key, 0) + len(faces)

    print(f"\nVidéos déjà traitées (sautées, reprise) : {n_skipped}")
    print(f"Vidéos introuvables sur disque : {n_missing}")
    print(f"Vidéos traitées cette fois : {n_processed}")
    print("Nouvelles frames extraites lors de cette exécution :")
    for (split, label), n in sorted(stats.items()):
        print(f"  {split}/{label}: {n} images")
    print(f"\nProgression totale sauvegardée dans {progress_path}")


if __name__ == "__main__":
    main()
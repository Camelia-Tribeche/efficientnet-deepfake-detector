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
    succès (split, label, video_id, n_faces), écrit ligne par ligne juste
    APRÈS que ses frames aient été sauvegardées (jamais avant). Au
    relancement, ces vidéos sont sautées automatiquement — qu'elles aient
    produit 0 ou plusieurs visages (voir ci-dessous pourquoi 0 est aussi
    marqué "fait").

    Pourquoi pas un scan de dossier (glob/iterdir) comme avant : sur
    Google Drive, la liste d'un dossier contenant des dizaines de
    milliers de fichiers s'est révélée peu fiable (listing parfois
    incomplet). Un petit fichier CSV à lire est beaucoup plus sûr,
    quelle que soit la taille du dossier de sortie.

    Utilisez --no_resume pour ignorer le fichier de progression et tout
    retraiter (ex: si vous avez changé --frame_stride ou --image_size).

    Compatibilité : les anciennes lignes de .progress.csv à 3 colonnes
    (split,label,video_id, sans n_faces — écrites par une version
    antérieure de ce script, ou par backfill_progress.py) sont toujours
    acceptées et traitées comme "déjà fait, nombre de visages inconnu".

FIX (2024) — vidéos à 0 visage détecté :
    Avant ce correctif, mark_done() était appelé même quand
    extract_from_video() ne trouvait AUCUN visage (MTCNN échoue sur
    certaines vidéos : mauvais éclairage, visage trop petit/de profil,
    frame_stride qui tombe mal, etc.). Ces vidéos étaient donc marquées
    "traitées" pour toujours, sans qu'on s'en rende compte, ce qui peut
    silencieusement réduire (et déséquilibrer) le dataset final sans
    aucun avertissement.
    Maintenant :
      - le nombre de visages trouvés est écrit dans .progress.csv
        (colonne n_faces), donc on peut auditer après coup ;
      - chaque vidéo à 0 visage affiche un avertissement immédiat ;
      - la liste des vidéos à 0 visage est aussi dupliquée dans
        <dst>/zero_face_videos.txt (une ligne "split,label,video_id" par
        vidéo), pour repérage facile sans avoir à parser le CSV ;
      - le résumé final compte séparément "vidéos traitées avec au moins
        un visage" et "vidéos traitées mais à 0 visage (exclues du
        dataset)", pour les runs précédents ET le run courant.
    Ces vidéos restent marquées "fait" (on ne les retraite pas
    automatiquement à chaque lancement, ce qui serait un gaspillage de
    temps si le problème est intrinsèque à la vidéo) mais
    on n'est plus dans le noir : si le compte de 0-visage est élevé ou
    déséquilibré entre real/fake, on peut ajuster --frame_stride /
    --max_frames_per_video et relancer avec --no_resume, ou éditer
    .progress.csv / zero_face_videos.txt pour ne retraiter que ces
    vidéos-là.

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
    """Retourne un dict {(split, label, video_id): n_faces_or_None}.

    n_faces_or_None vaut :
      - un entier >= 0 si la ligne vient de cette version du script
        (colonne n_faces présente) ;
      - None si la ligne vient d'une version antérieure / de
        backfill_progress.py (3 colonnes seulement, nombre de visages
        inconnu — on suppose alors qu'elle a au moins 1 visage, pour ne
        pas casser la compatibilité avec des runs déjà faits).
    """
    done = {}
    if progress_path.exists():
        with open(progress_path, newline="") as f:
            for row in csv.reader(f):
                if not row:
                    continue
                if len(row) >= 4:
                    split, label, video_id, n_faces = row[0], row[1], row[2], row[3]
                    try:
                        done[(split, label, video_id)] = int(n_faces)
                    except ValueError:
                        done[(split, label, video_id)] = None
                else:
                    split, label, video_id = row[0], row[1], row[2]
                    done[(split, label, video_id)] = None
    return done


def mark_done(progress_path: Path, key, n_faces: int):
    """Ajoute une ligne au fichier de progression (écriture immédiate,
    APRÈS que les frames aient été sauvegardées sur disque). Inclut
    désormais le nombre de visages trouvés pour permettre l'audit des
    vidéos à 0 visage plus tard."""
    with open(progress_path, "a", newline="") as f:
        csv.writer(f).writerow((*key, n_faces))


def mark_zero_face(zero_face_path: Path, key):
    """Ajoute la vidéo à la liste lisible des vidéos à 0 visage détecté."""
    with open(zero_face_path, "a", newline="") as f:
        f.write(",".join(key) + "\n")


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
    zero_face_path = dst_root / "zero_face_videos.txt"

    done_map = {} if args.no_resume else load_progress(progress_path)
    if done_map:
        print(f"Reprise: {len(done_map)} vidéos déjà traitées, seront sautées.")

    stats = {}
    n_skipped = 0
    n_missing = 0
    n_processed = 0
    n_zero_face_this_run = 0

    for row in tqdm(rows, desc="Vidéos"):
        video_path = Path(row["video_path"])
        label = "fake" if int(row["label"]) == 1 else "real"
        split = row["split"]
        video_id = video_path.stem
        key = (split, label, video_id)

        if key in done_map:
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

        n_faces = len(faces)
        mark_done(progress_path, key, n_faces)  # écrit tout de suite, pas à la fin

        if n_faces == 0:
            n_zero_face_this_run += 1
            mark_zero_face(zero_face_path, key)
            print(f"[!] 0 visage détecté pour {video_id} ({split}/{label}) — "
                  f"vidéo marquée comme traitée mais EXCLUE du dataset. "
                  f"Ajustez --frame_stride/--max_frames_per_video et relancez "
                  f"avec --no_resume si ce n'est pas voulu.")

        n_processed += 1
        stat_key = (split, label)
        stats[stat_key] = stats.get(stat_key, 0) + n_faces

    # Audit global (runs précédents + run courant) des vidéos à 0 visage.
    n_zero_face_total = sum(1 for v in done_map.values() if v == 0) + n_zero_face_this_run
    n_ok_total = sum(1 for v in done_map.values() if v is not None and v > 0) + \
        sum(1 for v in done_map.values() if v is None) + \
        (n_processed - n_zero_face_this_run)

    print(f"\nVidéos déjà traitées (sautées, reprise) : {n_skipped}")
    print(f"Vidéos introuvables sur disque : {n_missing}")
    print(f"Vidéos traitées cette fois : {n_processed} "
          f"(dont {n_zero_face_this_run} à 0 visage)")
    print("Nouvelles frames extraites lors de cette exécution :")
    for (split, label), n in sorted(stats.items()):
        print(f"  {split}/{label}: {n} images")
    print(f"\n[Audit] Vidéos à 0 visage détecté (toutes exécutions confondues) : "
          f"{n_zero_face_total} — voir {zero_face_path}")
    if n_zero_face_total > 0:
        print("  Ces vidéos sont marquées 'traitées' mais ne contribuent AUCUNE "
              "frame au dataset final. Vérifiez qu'elles ne sont pas "
              "concentrées sur une seule classe (real/fake) avant d'entraîner.")
    print(f"\nProgression totale sauvegardée dans {progress_path}")


if __name__ == "__main__":
    main()
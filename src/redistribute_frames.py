"""
redistribute_frames.py
-----------------------
Re-répartit les frames DÉJÀ EXTRAITES (par extract_frames.py) entre
train/val/test au niveau VIDÉO, SANS refaire la détection de visages
(MTCNN) -- donc rapide (secondes), contrairement à une ré-extraction
complète.

Corrige le bug de split de prepare_data.py (certaines méthodes de
deepfake absentes de certains splits) en déplaçant les fichiers .jpg
déjà sur disque vers le bon dossier, selon un split stratifié par
(label, method) calculé au niveau vidéo (toutes les frames d'une même
vidéo restent groupées ensemble -- pas de fuite de données entre
splits).

Met aussi à jour manifest.csv (colonne split) et régénère
.progress.csv pour rester cohérent avec la nouvelle répartition.

Usage:
    python redistribute_frames.py --dst ../data_frames --manifest ../manifest.csv \
        --val_frac 0.15 --test_frac 0.15 --seed 42

    # Pour voir ce qui serait fait sans rien déplacer :
    python redistribute_frames.py --dst ../data_frames --manifest ../manifest.csv \
        --dry_run
"""
import argparse
import csv
import random
import shutil
from collections import defaultdict
from pathlib import Path


def parse_frame_filename(jpg_path, label=None):
    """Retourne (method, video_id) depuis 'method__video_id__f<idx>.jpg'.
    Gère aussi l'ancien format 'video_id__f<idx>.jpg' pour label == 'real'
    (sans ambiguïté possible car une seule méthode source: youtube).
    Renvoie (None, None) si le nom ne suit aucun de ces formats."""
    parts = jpg_path.stem.split("__")
    if len(parts) >= 3 and parts[-1].startswith("f"):
        method = parts[0]
        video_id = "__".join(parts[1:-1])
        return method, video_id
    if len(parts) == 2 and parts[-1].startswith("f") and label == "real":
        video_id = parts[0]
        return "youtube", video_id
    return None, None

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dst", required=True, help="Dossier data_frames existant")
    parser.add_argument("--manifest", required=True, help="manifest.csv à mettre à jour")
    parser.add_argument("--val_frac", type=float, default=0.15)
    parser.add_argument("--test_frac", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry_run", action="store_true",
                         help="Affiche ce qui serait fait sans déplacer les fichiers")
    args = parser.parse_args()

    random.seed(args.seed)
    dst = Path(args.dst)

    # 1. Scanner tous les .jpg existants et grouper par (label, method, video_id)
    groups = defaultdict(list)  # (label, method, video_id) -> [(current_split, jpg_path), ...]
    n_ignored = 0
    for split in ("train", "val", "test"):
        for label in ("real", "fake"):
            folder = dst / split / label
            if not folder.exists():
                continue
            for jpg in folder.glob("*.jpg"):
                method, video_id = parse_frame_filename(jpg, label=label)
                if method is None:
                    n_ignored += 1
                    continue
                groups[(label, method, video_id)].append((split, jpg))

    if n_ignored:
        print(f"[!] {n_ignored} fichiers dans un ancien format ignorés (non déplacés).")
    print(f"{len(groups)} vidéos distinctes trouvées sur disque.")

    # 2. Split stratifié par (label, method), au niveau vidéo
    by_lm = defaultdict(list)
    for (label, method, video_id) in groups:
        by_lm[(label, method)].append(video_id)

    new_split_of = {}  # (label, method, video_id) -> new_split
    for (label, method), vids in by_lm.items():
        vids = sorted(vids)  # ordre déterministe avant shuffle
        random.shuffle(vids)
        n = len(vids)
        n_test = int(n * args.test_frac)
        n_val = int(n * args.val_frac)
        n_train = n - n_val - n_test
        for v in vids[:n_train]:
            new_split_of[(label, method, v)] = "train"
        for v in vids[n_train:n_train + n_val]:
            new_split_of[(label, method, v)] = "val"
        for v in vids[n_train + n_val:]:
            new_split_of[(label, method, v)] = "test"

    # 3. Déplacer les fichiers dont le split change
    n_moved, n_unchanged = 0, 0
    for (label, method, video_id), files in groups.items():
        new_split = new_split_of[(label, method, video_id)]
        for old_split, jpg in files:
            if old_split == new_split:
                n_unchanged += 1
                continue
            dest_dir = dst / new_split / label
            dest_dir.mkdir(parents=True, exist_ok=True)
            dest_path = dest_dir / jpg.name
            n_moved += 1
            if args.dry_run:
                print(f"[dry-run] {jpg} -> {dest_path}")
            else:
                shutil.move(str(jpg), str(dest_path))

    print(f"\n{n_moved} fichiers déplacés, {n_unchanged} déjà au bon endroit.")

    if args.dry_run:
        print("Dry-run : rien n'a été modifié (manifest/progress non touchés).")
        return

    # 4. Mettre à jour manifest.csv (colonne split) pour rester cohérent
    manifest_path = Path(args.manifest)
    with open(manifest_path, newline="") as f:
        rows = list(csv.DictReader(f))

    n_updated = 0
    for row in rows:
        video_id = Path(row["video_path"]).stem
        label = "fake" if int(row["label"]) == 1 else "real"
        method = row["method"]
        key = (label, method, video_id)
        if key in new_split_of and row["split"] != new_split_of[key]:
            row["split"] = new_split_of[key]
            n_updated += 1

    with open(manifest_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["video_path", "label", "method", "split"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"manifest.csv mis à jour ({n_updated} lignes de split changées).")

    # 5. Régénérer .progress.csv pour qu'il reflète la nouvelle répartition
    progress_path = dst / ".progress.csv"
    with open(progress_path, "w", newline="") as f:
        writer = csv.writer(f)
        for (label, method, video_id), new_split in new_split_of.items():
            writer.writerow([new_split, label, method, video_id])
    print(f".progress.csv régénéré ({len(new_split_of)} vidéos).")

    # 6. Stats finales (vidéos par split x méthode)
    print("\n--- Répartition finale (vidéos) ---")
    counts = defaultdict(int)
    for (label, method, video_id), split in new_split_of.items():
        counts[(split, method)] += 1
    for k in sorted(counts):
        print(k, counts[k])


if __name__ == "__main__":
    main()
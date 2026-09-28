"""
backfill_progress.py
--------------------
À lancer UNE SEULE FOIS si l'extraction a démarré avec l'ancienne version de
extract_frames.py (sans reprise). Reconstruit .progress.csv à partir des
frames déjà présentes dans data_frames/, pour que extract_frames.py sache
quelles vidéos sauter.

Limite : la dernière vidéo traitée avant l'interruption est marquée
"terminée" même si elle n'a que quelques frames (perte négligeable : une
vidéo sur des milliers).

Usage:
    python backfill_progress.py --dst ../data_frames
"""

import argparse
import csv
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dst", type=str, required=True,
                         help="Dossier data_frames existant")
    args = parser.parse_args()

    dst_root = Path(args.dst)
    progress_path = dst_root / ".progress.csv"

    done_keys = set()
    for split in ("train", "val", "test"):
        for label in ("real", "fake"):
            folder = dst_root / split / label
            if not folder.exists():
                continue
            for jpg in folder.glob("*.jpg"):
                parts = jpg.stem.split("__")
                if len(parts) == 3 and parts[-1].startswith("f"):
                    # Nouveau format : "<method>__<video_id>__f<idx>.jpg"
                    method, video_id, _frame = parts
                elif len(parts) == 2 and parts[-1].startswith("f") and label == "real":
                    # Ancien format "<video_id>__f<idx>.jpg", SANS ambiguïté
                    # uniquement pour "real" : une seule méthode possible
                    # (youtube), donc pas de risque de collision entre
                    # méthodes comme c'est le cas pour "fake".
                    video_id, _frame = parts
                    method = "youtube"
                else:
                    # Ancien format sous "fake" : ambigu (plusieurs méthodes
                    # partagent le même video_id), donc on ne peut pas
                    # backfiller ces fichiers en confiance -- ignorés.
                    continue
                done_keys.add((split, label, method, video_id))

    with open(progress_path, "w", newline="") as f:
        writer = csv.writer(f)
        for key in sorted(done_keys):
            writer.writerow(key)

    print(f"{len(done_keys)} vidéos marquées comme déjà traitées.")
    print(f"Fichier écrit: {progress_path}")
    print("Vous pouvez maintenant relancer extract_frames.py normalement, "
          "il sautera automatiquement ces vidéos.")


if __name__ == "__main__":
    main()
"""
backfill_progress.py
----------------------
À lancer UNE SEULE FOIS si vous aviez déjà commencé l'extraction avec
l'ancienne version de extract_frames.py (sans reprise). Ce script regarde
les frames déjà présentes dans data_frames/ et reconstruit le fichier
.progress.csv, pour que la nouvelle version de extract_frames.py sache
quelles vidéos sauter.

Note : si la toute dernière vidéo traitée avant l'interruption n'avait
que quelques frames au lieu du maximum prévu, elle sera quand même
marquée "terminée" ici (on perd donc potentiellement quelques frames
pour UNE seule vidéo sur des milliers — négligeable).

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
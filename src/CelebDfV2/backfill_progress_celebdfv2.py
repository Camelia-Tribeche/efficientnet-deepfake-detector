"""
backfill_progress.py
---------------------
À lancer UNE SEULE FOIS avant de réutiliser extract_frames.py (version
progress.csv) sur des frames déjà extraites avec l'ancienne version
(scan de dossier). Reconstruit .progress.csv à partir des fichiers .jpg
déjà présents sur disque, pour que le nouveau mécanisme de reprise
sache que ce travail est déjà fait et ne le refasse pas.

Usage:
    python backfill_progress.py --manifest ../manifest.csv --dst ../data_frames
"""
import argparse
import csv
from pathlib import Path
from collections import defaultdict

parser = argparse.ArgumentParser()
parser.add_argument("--manifest", type=str, required=True)
parser.add_argument("--dst", type=str, required=True)
args = parser.parse_args()

with open(args.manifest, newline="") as f:
    rows = list(csv.DictReader(f))

dst_root = Path(args.dst)

# Un seul scan par dossier (split/label) -> set de video_id présents
present = defaultdict(set)
for split in {r["split"] for r in rows}:
    for label in ("real", "fake"):
        out_dir = dst_root / split / label
        if not out_dir.exists():
            continue
        for p in out_dir.iterdir():
            if p.suffix == ".jpg" and "__f" in p.stem:
                present[(split, label)].add(p.stem.split("__f")[0])

progress_path = dst_root / ".progress.csv"
n_written = 0
with open(progress_path, "w", newline="") as f:
    writer = csv.writer(f)
    for row in rows:
        video_id = Path(row["video_path"]).stem
        label = "fake" if int(row["label"]) == 1 else "real"
        split = row["split"]
        if video_id in present.get((split, label), set()):
            writer.writerow((split, label, video_id))
            n_written += 1

print(f"{n_written} vidéos marquées comme déjà traitées dans {progress_path}")
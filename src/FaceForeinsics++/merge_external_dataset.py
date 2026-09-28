"""
merge_external_dataset.py
-------------------------
Enrichit le dataset avec des sources externes, en gardant un label binaire
unifié Real=0 / Fake=1.

Ajoute des images déjà recadrées (<root>/real/*.png, <root>/fake/*.png,
format du dataset DFDC pré-extrait) dans data_frames/train ou data_frames/val,
avec un préfixe --source_tag pour éviter toute collision avec les vidéos
FaceForensics++ existantes. Pas de ré-entraînement complet sur un nouveau
manifest.

test/ n'est JAMAIS modifié : il reste 100% FaceForensics++ pour que les
métriques restent comparables aux runs précédents. La généralisation réelle
se mesure séparément avec cross_dataset_eval.py.

Usage :
    python merge_external_dataset.py \
        --external_root /kaggle/working/dfdc_sample/train \
        --dst ../data_frames --target_split train \
        --source_tag dfdc --n_real 2000 --n_fake 2000

    python merge_external_dataset.py \
        --external_root /kaggle/working/dfdc_sample/validation \
        --dst ../data_frames --target_split val \
        --source_tag dfdc --n_real 400 --n_fake 400
"""
import argparse
import random
import shutil
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--external_root", type=str, required=True,
                         help="Dossier externe avec real/ et fake/ (images déjà recadrées)")
    parser.add_argument("--dst", type=str, required=True,
                         help="Dossier data_frames existant (le même que celui de train.py)")
    parser.add_argument("--target_split", type=str, required=True,
                         choices=["train", "val"],
                         help="Où ajouter ces images -- jamais 'test', volontairement")
    parser.add_argument("--source_tag", type=str, required=True,
                         help="Préfixe unique pour ce dataset externe (ex: 'dfdc', "
                              "'celebdf') -- évite toute collision de nom avec les "
                              "vidéos FaceForensics++ déjà présentes")
    parser.add_argument("--n_real", type=int, default=None,
                         help="Nombre d'images real à ajouter (None = toutes)")
    parser.add_argument("--n_fake", type=int, default=None,
                         help="Nombre d'images fake à ajouter (None = toutes)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    external_root = Path(args.external_root)
    dst_root = Path(args.dst) / args.target_split

    for label_name, n_target in (("real", args.n_real), ("fake", args.n_fake)):
        src_dir = external_root / label_name
        if not src_dir.exists():
            print(f"[!] {src_dir} introuvable, ignoré.")
            continue

        files = sorted(src_dir.glob("*.png")) + sorted(src_dir.glob("*.jpg"))
        if not files:
            print(f"[!] Aucune image dans {src_dir}, ignoré.")
            continue

        if n_target is not None and len(files) > n_target:
            files = random.sample(files, n_target)

        dst_dir = dst_root / label_name
        dst_dir.mkdir(parents=True, exist_ok=True)

        n_copied = 0
        for f in files:
            # Nommage compatible avec le parsing existant de dataset.py
            # (stem.split("__f")[0] == video_id) : chaque image externe
            # devient sa propre "micro-vidéo" à une seule frame, préfixée
            # par source_tag pour ne jamais collisionner avec FF++.
            dest_name = f"{args.source_tag}__{f.stem}__f0{f.suffix}"
            shutil.copy(f, dst_dir / dest_name)
            n_copied += 1

        print(f"{label_name}: {n_copied} images copiées vers {dst_dir}")

    print(f"\nFait. Relancez train.py normalement sur {args.dst} -- "
          f"le dataset enrichi sera pris en compte automatiquement, "
          f"chaque image externe comptant comme 1 vidéo à 1 frame.")


if __name__ == "__main__":
    main()
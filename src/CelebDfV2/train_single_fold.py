"""
train_single_fold.py
---------------------
Entraîne UN SEUL fold de la validation croisée, en isolation, dans une
nouvelle session Kaggle si la session précédente n'a pas eu le temps de
finir tous les folds.

Pourquoi ça marche : get_kfold_video_splits(..., seed=X) utilise
StratifiedKFold(shuffle=True, random_state=X), donc avec le même --seed
et le même --kfold, les folds générés sont EXACTEMENT les mêmes à chaque
appel, dans le même ordre. Le "fold 5" généré ici est donc identique au
"fold 5" qui aurait été généré si la session originale avait continué.

Usage (identique aux mêmes arguments que le run original, + --fold_index) :
    python train_single_fold.py --data_frames_root /kaggle/input/celebdf-extracted-frames/data_frames \
        --model efficientnet_b0 --kfold 5 --fold_index 5 \
        --epochs 300 --patience 20 --scheduler plateau --seed 42 \
        --image_size 224 \
        --out /kaggle/working/outputs/effnet_rgb_cv.pt

--fold_index est 1-indexé (1 à --kfold), comme l'affichage "Fold i/K" du
script original, pour rester cohérent avec les noms de fichiers déjà
produits (effnet_rgb_cv_fold1.pt, ..._fold5.pt).

Une fois TOUS les folds entraînés (certains dans une session, d'autres
dans une autre), utilisez merge_cv_summary.py pour reconstituer le
résumé (moyenne/écart-type) comme si --kfold avait tourné d'une traite.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from dataset import get_kfold_video_splits, FrameListDataset, build_transforms
from train import train_one_fold, set_seed  # réutilise la logique existante


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_frames_root", type=str, required=True)
    parser.add_argument("--model", type=str, default="efficientnet_b0",
                         choices=["efficientnet_b0", "resnet18"])
    parser.add_argument("--kfold", type=int, required=True,
                         help="Nombre TOTAL de folds (doit être identique à "
                              "la valeur utilisée dans le run original, sinon "
                              "les folds générés ne correspondront pas)")
    parser.add_argument("--fold_index", type=int, required=True,
                         help="Quel fold entraîner, 1-indexé (1 à --kfold)")
    parser.add_argument("--image_size", type=int, default=224)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--scheduler", type=str, default="plateau",
                         choices=["plateau", "cosine"])
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42,
                         help="DOIT être identique au --seed du run original "
                              "pour régénérer les mêmes folds")
    parser.add_argument("--grayscale", action="store_true")
    parser.add_argument("--freeze_backbone", action="store_true")
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--out", type=str, default="../outputs/model.pt",
                         help="Même --out que le run original (le suffixe "
                              "_fold<i> est ajouté automatiquement, comme "
                              "dans train.py)")
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--scheduler_patience", type=int, default=5)
    args = parser.parse_args()

    if not (1 <= args.fold_index <= args.kfold):
        raise ValueError(f"--fold_index doit être entre 1 et --kfold "
                          f"({args.kfold}), reçu {args.fold_index}")

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}  |  seed={args.seed}  |  scheduler={args.scheduler}")
    print(f"Entraînement du fold {args.fold_index}/{args.kfold} uniquement "
          f"(les autres folds ne sont pas régénérés/entraînés ici)")

    # Régénère TOUS les folds (déterministe avec le même seed), mais on ne
    # garde que celui qui nous intéresse -> identique à ce que produirait
    # --kfold complet, juste sans refaire le travail des autres folds.
    folds = get_kfold_video_splits(args.data_frames_root, k=args.kfold, seed=args.seed)
    train_samples, val_samples = folds[args.fold_index - 1]

    print(f"Fold {args.fold_index}: {len(train_samples)} frames train / "
          f"{len(val_samples)} frames val")

    train_tf = build_transforms(args.image_size, train=True, grayscale=args.grayscale)
    val_tf = build_transforms(args.image_size, train=False, grayscale=args.grayscale)
    train_set = FrameListDataset(train_samples, train_tf)
    val_set = FrameListDataset(val_samples, val_tf)

    out_path = Path(args.out)
    fold_out = out_path.with_name(f"{out_path.stem}_fold{args.fold_index}{out_path.suffix}")

    best_val_loss, best_val_acc, _history = train_one_fold(
        args, train_set, val_set, device, fold_out,
        fold_tag=f"fold{args.fold_index}"
    )

    # Sauvegarde le résultat de CE fold isolément, pour que
    # merge_cv_summary.py puisse le récupérer plus tard sans avoir à
    # reparser les logs.
    result_path = out_path.with_name(
        f"{out_path.stem}_fold{args.fold_index}.result.json")
    with open(result_path, "w") as f:
        json.dump({
            "fold": args.fold_index,
            "best_val_loss": best_val_loss,
            "best_val_acc": best_val_acc,
        }, f, indent=2)
    print(f"\nRésultat du fold {args.fold_index} sauvegardé dans {result_path}")


if __name__ == "__main__":
    main()
"""
merge_cv_summary.py
--------------------
Combine les résultats de folds entraînés séparément (via
train_single_fold.py, potentiellement dans des sessions Kaggle
différentes) en un seul résumé, dans le même format que celui que
train.py --kfold produit normalement en un seul run continu.

Usage :
    python merge_cv_summary.py --out /kaggle/working/outputs/effnet_rgb_cv.pt --kfold 5

Cherche automatiquement <out_stem>_fold1.result.json ... _fold<K>.result.json
(écrits par train_single_fold.py) et échoue clairement si un fold manque.
"""

import argparse
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=str, required=True,
                         help="Même --out utilisé pour chaque fold (sans le "
                              "suffixe _fold<i>)")
    parser.add_argument("--kfold", type=int, required=True)
    args = parser.parse_args()

    out_path = Path(args.out)
    fold_results = []
    missing = []

    for i in range(1, args.kfold + 1):
        result_path = out_path.with_name(f"{out_path.stem}_fold{i}.result.json")
        if not result_path.exists():
            missing.append(i)
            continue
        with open(result_path) as f:
            fold_results.append(json.load(f))

    if missing:
        raise FileNotFoundError(
            f"Fold(s) manquant(s) : {missing}. Attendu un fichier "
            f"{out_path.stem}_fold<i>.result.json pour chaque fold de 1 à "
            f"{args.kfold} avant de pouvoir fusionner le résumé. "
            f"Entraînez les folds manquants avec train_single_fold.py "
            f"(--fold_index correspondant) avant de relancer ce script."
        )

    losses = [r["best_val_loss"] for r in fold_results]
    accs = [r["best_val_acc"] for r in fold_results]
    summary = {
        "kfold": args.kfold,
        "folds": fold_results,
        "mean_val_loss": float(np.mean(losses)),
        "std_val_loss": float(np.std(losses)),
        "mean_val_acc": float(np.mean(accs)),
        "std_val_acc": float(np.std(accs)),
    }

    print("===== Résumé validation croisée (fusionné) =====")
    print(json.dumps(summary, indent=2))

    summary_path = out_path.with_suffix(".cv_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nRésumé sauvegardé dans {summary_path}")


if __name__ == "__main__":
    main()
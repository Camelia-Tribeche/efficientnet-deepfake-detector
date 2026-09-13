"""
reconstruct_fold_results.py
----------------------------
Si un fold a été entraîné par le run original `train.py --kfold` (pas par
train_single_fold.py), il n'a PAS de fichier <out>_fold<i>.result.json —
seulement <out>_fold<i>.pt (meilleur modèle) et <out>_fold<i>.history.json
(historique complet des epochs).

Ce script reconstruit le .result.json manquant à partir du .history.json,
en reprenant EXACTEMENT la même logique que train_one_fold() : le
"meilleur" epoch est celui avec le val_loss minimum (pas le val_acc
maximum), et best_val_acc est le val_acc correspondant à CET epoch précis
(pas le meilleur val_acc toutes epochs confondues, qui pourrait être un
epoch différent).

Usage :
    python reconstruct_fold_results.py --out /kaggle/working/outputs/effnet_rgb_cv.pt --folds 1 2 3
"""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=str, required=True,
                         help="Même --out utilisé pour le run original "
                              "(sans le suffixe _fold<i>)")
    parser.add_argument("--folds", type=int, nargs="+", required=True,
                         help="Indices des folds à reconstruire, ex: 1 2 3")
    args = parser.parse_args()

    out_path = Path(args.out)

    for i in args.folds:
        history_path = out_path.with_name(f"{out_path.stem}_fold{i}.history.json")
        if not history_path.exists():
            print(f"[!] Fold {i}: {history_path} introuvable, ignoré.")
            continue

        with open(history_path) as f:
            history = json.load(f)

        val_losses = history["val_loss"]
        val_accs = history["val_acc"]

        best_idx = min(range(len(val_losses)), key=lambda k: val_losses[k])
        best_val_loss = val_losses[best_idx]
        best_val_acc = val_accs[best_idx]

        result_path = out_path.with_name(f"{out_path.stem}_fold{i}.result.json")
        with open(result_path, "w") as f:
            json.dump({
                "fold": i,
                "best_val_loss": best_val_loss,
                "best_val_acc": best_val_acc,
            }, f, indent=2)

        print(f"Fold {i}: best_val_loss={best_val_loss:.4f} "
              f"best_val_acc={best_val_acc:.4f} (epoch {best_idx + 1}) "
              f"-> {result_path}")


if __name__ == "__main__":
    main()
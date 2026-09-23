"""
ensemble_evaluate.py
-----------------------
Généralise l'ensembling à N modèles (au lieu de 2 fixes dans evaluate.py).
Combine par moyenne simple des probabilités video-level de chaque modèle,
et compare le résultat combiné à chaque modèle pris individuellement.

Chaque modèle peut avoir été entraîné sur un dataset différent (FF++,
multi-dataset, Celeb-DF...) tant qu'il a été construit avec build_model()
et suit le même format de checkpoint (model_state, model_name, image_size,
dropout, grayscale) -- c'est le cas de tous les checkpoints produits par
train.py dans ce projet, y compris ceux entraînés avec la recette de
train_single_fold.py (même model.py/build_model() sous-jacent).

Usage (3 modèles ou plus, séparés par des virgules, avec un nom court
pour chacun) :
    python ensemble_evaluate.py \
        --data_frames_root ../data_frames \
        --checkpoints effnet_multidataset=../outputs/effnet_b0_multidataset.pt,resnet_multidataset=../outputs/resnet18_multidataset.pt,effnet_celebdf=../outputs/effnet_b0_celebdf.pt \
        --out_dir ../outputs
"""
import argparse
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import auc, roc_curve
from torch.utils.data import DataLoader

from dataset import DeepfakeFrameDataset
from evaluate import (aggregate_by_video, compute_metrics,
                       get_frame_predictions, load_model, plot_confusion_matrix)


def parse_checkpoints(spec):
    """'nom1=chemin1,nom2=chemin2,...' -> [(nom1, chemin1), ...]"""
    out = []
    for part in spec.split(","):
        part = part.strip()
        if "=" not in part:
            raise ValueError(f"Format attendu 'nom=chemin', reçu : {part}")
        name, path = part.split("=", 1)
        out.append((name.strip(), path.strip()))
    return out


def evaluate_one(name, checkpoint_path, data_frames_root, device, batch_size):
    import torch
    model, ckpt = load_model(checkpoint_path, device)
    image_size = ckpt.get("image_size", 224)
    grayscale = ckpt.get("grayscale", False)

    test_set = DeepfakeFrameDataset(Path(data_frames_root) / "test",
                                     image_size=image_size, train=False, grayscale=grayscale)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=2)

    frame_labels, frame_probs, video_ids = get_frame_predictions(model, test_loader, device)
    video_labels, video_probs, video_ids_sorted = aggregate_by_video(frame_labels, frame_probs, video_ids)
    return video_labels, video_probs, video_ids_sorted


def main():
    import torch
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_frames_root", type=str, required=True,
                         help="Doit contenir un test/ commun à tous les modèles "
                              "(même jeu de test pour une comparaison valide)")
    parser.add_argument("--checkpoints", type=str, required=True,
                         help="Format: nom1=chemin1,nom2=chemin2,... (2 modèles ou plus)")
    parser.add_argument("--out_dir", type=str, default="../outputs")
    parser.add_argument("--batch_size", type=int, default=32)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    specs = parse_checkpoints(args.checkpoints)
    if len(specs) < 2:
        raise ValueError("Au moins 2 modèles sont nécessaires pour un ensemble.")

    results = {}
    ref_video_ids = None
    for name, path in specs:
        print(f"\n--- Évaluation de {name} ({path}) ---")
        labels, probs, video_ids_sorted = evaluate_one(name, path, args.data_frames_root, device, args.batch_size)
        if ref_video_ids is None:
            ref_video_ids = video_ids_sorted
        elif video_ids_sorted != ref_video_ids:
            raise ValueError(
                f"Le modèle {name} n'a pas été évalué sur le même ensemble de vidéos "
                f"que les précédents -- assurez-vous que --data_frames_root pointe "
                f"vers le MÊME test/ pour tous les modèles."
            )
        m = compute_metrics(labels, probs)
        results[name] = {"labels": labels, "probs": probs, "metrics": m}
        print(f"  accuracy={m['accuracy']:.4f}  f1={m['f1']:.4f}  auc_roc={m['auc_roc']:.4f}")

    # Ensemble = moyenne simple des probabilités de TOUS les modèles fournis
    all_probs = np.stack([results[name]["probs"] for name, _ in specs], axis=0)
    ensemble_probs = all_probs.mean(axis=0)
    ensemble_labels = results[specs[0][0]]["labels"]  # identique pour tous, vérifié ci-dessus
    ensemble_metrics = compute_metrics(ensemble_labels, ensemble_probs)

    print(f"\n=== Ensemble ({' + '.join(n for n, _ in specs)}, moyenne des probabilités) ===")
    for k, v in ensemble_metrics.items():
        if k != "confusion_matrix":
            print(f"  {k}: {v:.4f}")
    print(f"  confusion_matrix: {ensemble_metrics['confusion_matrix']}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cm = np.array(ensemble_metrics["confusion_matrix"])
    ensemble_name = "ensemble_" + "_".join(n for n, _ in specs)
    plot_confusion_matrix(cm, f"Matrice de confusion - {ensemble_name}",
                           out_dir / f"confusion_matrix_{ensemble_name}.png")

    # Courbe ROC comparative : chaque modèle individuel + l'ensemble
    fig, ax = plt.subplots(figsize=(6, 6))
    for name, _ in specs:
        labels, probs = results[name]["labels"], results[name]["probs"]
        fpr, tpr, _ = roc_curve(labels, probs)
        ax.plot(fpr, tpr, label=f"{name} (AUC={auc(fpr, tpr):.3f})", alpha=0.7)
    fpr, tpr, _ = roc_curve(ensemble_labels, ensemble_probs)
    ax.plot(fpr, tpr, label=f"Ensemble (AUC={auc(fpr, tpr):.3f})", linewidth=2.5, color="black")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.3)
    ax.set_xlabel("Taux de faux positifs")
    ax.set_ylabel("Taux de vrais positifs")
    ax.set_title(f"Comparaison ROC — {len(specs)} modèles + ensemble")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / f"roc_comparison_{ensemble_name}.png", dpi=150)
    print(f"\nCourbe ROC sauvegardée dans {out_dir / f'roc_comparison_{ensemble_name}.png'}")

    print(f"\n=== Tableau récapitulatif ===")
    print(f"{'Modèle':<30}{'Accuracy':<12}{'Precision':<12}{'Recall':<12}{'F1':<12}{'AUC-ROC':<12}")
    for name, _ in specs:
        m = results[name]["metrics"]
        print(f"{name:<30}{m['accuracy']:<12.4f}{m['precision']:<12.4f}"
              f"{m['recall']:<12.4f}{m['f1']:<12.4f}{m['auc_roc']:<12.4f}")
    m = ensemble_metrics
    print(f"{'ENSEMBLE':<30}{m['accuracy']:<12.4f}{m['precision']:<12.4f}"
          f"{m['recall']:<12.4f}{m['f1']:<12.4f}{m['auc_roc']:<12.4f}")


if __name__ == "__main__":
    main()
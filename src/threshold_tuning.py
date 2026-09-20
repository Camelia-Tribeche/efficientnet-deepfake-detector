"""
threshold_tuning.py
---------------------
Répond à la recommandation 3 de l'encadrant : le seuil 0.5 n'est pas
forcément optimal. Ce script :
  1. Calcule les probabilités du modèle sur le VAL set (jamais le test).
  2. Teste une grille de seuils (0.10 à 0.90) et calcule accuracy,
     macro-F1, recall/precision Fake pour chacun, au niveau vidéo.
  3. Sélectionne le meilleur seuil selon le critère choisi (--criterion).
  4. Applique CE seuil, UNE SEULE FOIS, sur le TEST set, pour le résultat
     final à présenter -- jamais l'inverse (choisir le seuil sur le test
     serait un data leak méthodologique, souligné explicitement dans le
     retour de l'encadrant).

Usage :
    python threshold_tuning.py --data_frames_root ../data_frames \
        --checkpoint ../outputs/effnet_b0_final.pt \
        --criterion macro_f1
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (accuracy_score, auc, f1_score, precision_score,
                              recall_score, roc_curve)
from torch.utils.data import DataLoader

from dataset import DeepfakeFrameDataset
from evaluate import aggregate_by_video, get_frame_predictions, load_model


def metrics_at_threshold(labels, probs, threshold):
    preds = (probs >= threshold).astype(int)
    return {
        "threshold": threshold,
        "accuracy": accuracy_score(labels, preds),
        "balanced_accuracy": (
            recall_score(labels, preds, pos_label=0, zero_division=0)
            + recall_score(labels, preds, pos_label=1, zero_division=0)
        ) / 2,
        "macro_f1": f1_score(labels, preds, average="macro", zero_division=0),
        "recall_fake": recall_score(labels, preds, pos_label=1, zero_division=0),
        "precision_fake": precision_score(labels, preds, pos_label=1, zero_division=0),
        "recall_real": recall_score(labels, preds, pos_label=0, zero_division=0),
        "precision_real": precision_score(labels, preds, pos_label=0, zero_division=0),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_frames_root", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--criterion", type=str, default="macro_f1",
                         choices=["accuracy", "macro_f1", "recall_fake", "balanced_accuracy"],
                         help="Métrique à maximiser sur VAL pour choisir le seuil.")
    parser.add_argument("--min_precision_fake", type=float, default=0.0,
                         help="Si --criterion=recall_fake, ignore les seuils dont la "
                              "precision Fake descend sous ce plancher (évite de choisir "
                              "un seuil qui maximise le recall en sacrifiant toute precision).")
    parser.add_argument("--batch_size", type=int, default=32)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    model, ckpt = load_model(args.checkpoint, device)
    image_size = ckpt.get("image_size", 224)
    grayscale = ckpt.get("grayscale", False)
    name = ckpt["model_name"]

    # --- 1. Probabilités sur VAL ---
    val_set = DeepfakeFrameDataset(Path(args.data_frames_root) / "val",
                                    image_size=image_size, train=False, grayscale=grayscale)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, num_workers=2)
    val_frame_labels, val_frame_probs, val_video_ids = get_frame_predictions(model, val_loader, device)
    val_labels, val_probs, _ = aggregate_by_video(val_frame_labels, val_frame_probs, val_video_ids)

    # --- 2. Balayage de seuils sur VAL ---
    thresholds = np.arange(0.10, 0.91, 0.01)
    results = [metrics_at_threshold(val_labels, val_probs, t) for t in thresholds]

    print(f"\n=== Balayage de seuils sur VAL ({name}, {len(val_labels)} vidéos) ===")
    print(f"{'seuil':<8}{'accuracy':<10}{'bal_acc':<10}{'macro_f1':<10}"
          f"{'recall_F':<10}{'prec_F':<10}{'recall_R':<10}{'prec_R':<10}")
    for r in results:
        print(f"{r['threshold']:<8.2f}{r['accuracy']:<10.4f}{r['balanced_accuracy']:<10.4f}"
              f"{r['macro_f1']:<10.4f}{r['recall_fake']:<10.4f}{r['precision_fake']:<10.4f}"
              f"{r['recall_real']:<10.4f}{r['precision_real']:<10.4f}")

    # --- 3. Sélection du meilleur seuil ---
    if args.criterion == "recall_fake":
        candidates = [r for r in results if r["precision_fake"] >= args.min_precision_fake]
        if not candidates:
            print(f"[!] Aucun seuil ne respecte precision_fake >= {args.min_precision_fake}, "
                  f"utilisation de tous les seuils.")
            candidates = results
    else:
        candidates = results
    best = max(candidates, key=lambda r: r[args.criterion])
    print(f"\nMeilleur seuil selon '{args.criterion}' (sur VAL) : {best['threshold']:.2f}")
    print(f"  -> {args.criterion} = {best[args.criterion]:.4f} (contre 0.5000 -> "
          f"{args.criterion} = {metrics_at_threshold(val_labels, val_probs, 0.5)[args.criterion]:.4f})")

    # --- 4. Application UNE SEULE FOIS sur TEST, au seuil choisi ---
    test_set = DeepfakeFrameDataset(Path(args.data_frames_root) / "test",
                                     image_size=image_size, train=False, grayscale=grayscale)
    test_loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False, num_workers=2)
    test_frame_labels, test_frame_probs, test_video_ids = get_frame_predictions(model, test_loader, device)
    test_labels, test_probs, _ = aggregate_by_video(test_frame_labels, test_frame_probs, test_video_ids)

    m_default = metrics_at_threshold(test_labels, test_probs, 0.5)
    m_tuned = metrics_at_threshold(test_labels, test_probs, best["threshold"])

    fpr, tpr, _ = roc_curve(test_labels, test_probs)
    auc_roc = auc(fpr, tpr)

    print(f"\n=== Résultat final sur TEST ({len(test_labels)} vidéos), "
          f"seuil choisi sur VAL uniquement ===")
    print(f"AUC-ROC (indépendant du seuil) : {auc_roc:.4f}")
    tuned_label = f"Seuil {best['threshold']:.2f}"
    print(f"\n{'Métrique':<20}{'Seuil 0.5':<15}{tuned_label:<15}")
    for k in ["accuracy", "balanced_accuracy", "macro_f1", "recall_fake",
              "precision_fake", "recall_real", "precision_real"]:
        print(f"{k:<20}{m_default[k]:<15.4f}{m_tuned[k]:<15.4f}")


if __name__ == "__main__":
    main()
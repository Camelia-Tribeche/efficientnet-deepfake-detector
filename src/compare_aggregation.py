"""
compare_aggregation.py
------------------------
Répond à la recommandation 5 de l'encadrant : compare 4 méthodes
d'agrégation frame -> vidéo sur le VAL set (jamais le test), puis
applique la meilleure UNE SEULE FOIS sur le TEST -- même logique
méthodologique que threshold_tuning.py (choix sur val, résultat final
sur test, pas l'inverse).

Aucun ré-entraînement nécessaire : réutilise les probabilités frame-level
déjà produites par le modèle, seule l'étape d'agrégation change.

Usage :
    python compare_aggregation.py --data_frames_root ../data_frames \
        --checkpoint ../outputs/effnet_b0_final.pt --top_k 5
"""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset import DeepfakeFrameDataset
from evaluate import compute_metrics, get_frame_predictions, load_model


def aggregate_mean(per_video_probs):
    return {v: np.mean(p) for v, p in per_video_probs.items()}


def aggregate_median(per_video_probs):
    return {v: np.median(p) for v, p in per_video_probs.items()}


def aggregate_majority_vote(per_video_probs, threshold=0.5):
    # Vote majoritaire : chaque frame vote fake/real au seuil donné, la
    # vidéo suit la majorité. On renvoie la proportion de votes "fake"
    # comme "probabilité" (>0.5 <=> majorité fake), pour rester compatible
    # avec compute_metrics (qui prend un seuil).
    return {v: np.mean(np.array(p) >= threshold) for v, p in per_video_probs.items()}


def aggregate_top_k(per_video_probs, k=5):
    # Moyenne des k probabilités les PLUS ÉLEVÉES (les plus "suspectes") --
    # utile si les artefacts ne sont visibles que sur quelques frames.
    return {v: np.mean(sorted(p)[-min(k, len(p)):]) for v, p in per_video_probs.items()}


def get_per_video_probs(frame_labels, frame_probs, video_ids):
    per_video_probs = defaultdict(list)
    per_video_label = {}
    for label, prob, vid in zip(frame_labels, frame_probs, video_ids):
        per_video_probs[vid].append(prob)
        per_video_label[vid] = label
    return per_video_probs, per_video_label


def to_labels_probs(per_video_probs, per_video_label, agg_dict):
    vids_sorted = sorted(agg_dict.keys())
    labels = np.array([per_video_label[v] for v in vids_sorted])
    probs = np.array([agg_dict[v] for v in vids_sorted])
    return labels, probs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_frames_root", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--top_k", type=int, default=5)
    parser.add_argument("--criterion", type=str, default="macro_f1_proxy",
                         help="Critère de sélection sur VAL (utilise f1 comme proxy "
                              "de macro-F1, cohérent avec compute_metrics existant)")
    parser.add_argument("--batch_size", type=int, default=32)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    model, ckpt = load_model(args.checkpoint, device)
    image_size = ckpt.get("image_size", 224)
    grayscale = ckpt.get("grayscale", False)
    name = ckpt["model_name"]

    methods = {
        "mean": lambda pv: aggregate_mean(pv),
        "median": lambda pv: aggregate_median(pv),
        "majority_vote": lambda pv: aggregate_majority_vote(pv),
        f"top_{args.top_k}": lambda pv: aggregate_top_k(pv, k=args.top_k),
    }

    def evaluate_split(split):
        ds = DeepfakeFrameDataset(Path(args.data_frames_root) / split,
                                   image_size=image_size, train=False, grayscale=grayscale)
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=2)
        frame_labels, frame_probs, video_ids = get_frame_predictions(model, loader, device)
        per_video_probs, per_video_label = get_per_video_probs(frame_labels, frame_probs, video_ids)
        results = {}
        for m_name, fn in methods.items():
            agg = fn(per_video_probs)
            labels, probs = to_labels_probs(per_video_probs, per_video_label, agg)
            results[m_name] = compute_metrics(labels, probs)
        return results

    print(f"\n=== Comparaison des méthodes d'agrégation sur VAL ({name}) ===")
    val_results = evaluate_split("val")
    print(f"{'Méthode':<15}{'Accuracy':<12}{'Bal.Acc':<12}{'F1':<12}{'Recall':<12}{'Precision':<12}")
    for m_name, m in val_results.items():
        print(f"{m_name:<15}{m['accuracy']:<12.4f}{m['balanced_accuracy']:<12.4f}"
              f"{m['f1']:<12.4f}{m['recall']:<12.4f}{m['precision']:<12.4f}")

    best_method = max(val_results, key=lambda k: val_results[k]["f1"])
    print(f"\nMeilleure méthode sur VAL (selon F1) : {best_method}")

    print(f"\n=== Résultat sur TEST, méthode choisie sur VAL uniquement ===")
    test_results = evaluate_split("test")
    print(f"{'Méthode':<15}{'Accuracy':<12}{'Bal.Acc':<12}{'F1':<12}{'Recall':<12}{'Precision':<12}")
    for m_name, m in test_results.items():
        marker = "  <-- choisie sur VAL" if m_name == best_method else ""
        print(f"{m_name:<15}{m['accuracy']:<12.4f}{m['balanced_accuracy']:<12.4f}"
              f"{m['f1']:<12.4f}{m['recall']:<12.4f}{m['precision']:<12.4f}{marker}")


if __name__ == "__main__":
    main()
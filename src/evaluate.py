"""
evaluate.py (version vidéo)
-----------------------------
Évalue un modèle entraîné sur le test set : d'abord au niveau frame, puis
on agrège par vidéo (moyenne des probabilités = STEP 5 de l'article) pour
obtenir la métrique qui compte vraiment : la prédiction "cette vidéo
est-elle un deepfake ?".

Usage (un modèle) :
    python evaluate.py --data_frames_root ../data_frames \
        --checkpoint ../outputs/effnet_b0.pt

Usage (comparaison EfficientNet-B0 vs baseline ResNet18) :
    python evaluate.py --data_frames_root ../data_frames \
        --checkpoint ../outputs/effnet_b0.pt --checkpoint2 ../outputs/resnet18.pt
"""

import argparse
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from sklearn.metrics import (accuracy_score, auc, average_precision_score,
                              classification_report, confusion_matrix, f1_score,
                              precision_score, recall_score, roc_curve)
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import DeepfakeFrameDataset
from model import build_model


@torch.no_grad()
def get_frame_predictions(model, loader, device):
    model.eval()
    all_probs, all_labels, all_video_ids = [], [], []
    for x, y, video_ids in tqdm(loader, desc="Évaluation (frames)", leave=False):
        x = x.to(device)
        probs = torch.sigmoid(model(x)).cpu().numpy()
        all_probs.extend(probs.tolist())
        all_labels.extend(y.numpy().tolist())
        all_video_ids.extend(video_ids)
    return np.array(all_labels), np.array(all_probs), np.array(all_video_ids)


def aggregate_by_video(labels, probs, video_ids):
    """STEP 5 de l'article : moyenne des probabilités de toutes les frames
    d'une même vidéo -> une prédiction par vidéo."""
    per_video_probs = defaultdict(list)
    per_video_label = {}
    for label, prob, vid in zip(labels, probs, video_ids):
        per_video_probs[vid].append(prob)
        per_video_label[vid] = label  # constant pour une même vidéo

    video_ids_sorted = sorted(per_video_probs.keys())
    video_labels = np.array([per_video_label[v] for v in video_ids_sorted])
    video_probs = np.array([np.mean(per_video_probs[v]) for v in video_ids_sorted])
    return video_labels, video_probs, video_ids_sorted


def compute_metrics(labels, probs, threshold=0.5):
    preds = (probs > threshold).astype(int)
    fpr, tpr, _ = roc_curve(labels, probs)
    # Balanced accuracy et AUC-PR : demandés explicitement par l'encadrant,
    # utiles vu le déséquilibre 20/80 real/fake du test set -- une accuracy
    # brute peut être trompeuse dans ce contexte (un modèle qui prédit
    # toujours "fake" aurait déjà 80% d'accuracy).
    recall_real = recall_score(labels, preds, pos_label=0, zero_division=0)
    recall_fake = recall_score(labels, preds, pos_label=1, zero_division=0)
    return {
        "accuracy": accuracy_score(labels, preds),
        "balanced_accuracy": (recall_real + recall_fake) / 2,
        "precision": precision_score(labels, preds, zero_division=0),
        "recall": recall_score(labels, preds, zero_division=0),
        "f1": f1_score(labels, preds, zero_division=0),
        "auc_roc": auc(fpr, tpr),
        "auc_pr": average_precision_score(labels, probs),
        "confusion_matrix": confusion_matrix(labels, preds).tolist(),
    }


def plot_confusion_matrix(cm, title, out_path):
    fig, ax = plt.subplots(figsize=(4, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["real", "fake"], yticklabels=["real", "fake"], ax=ax)
    ax.set_xlabel("Prédit")
    ax.set_ylabel("Vrai")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def load_model(checkpoint_path, device):
    ckpt = torch.load(checkpoint_path, map_location=device)
    model = build_model(ckpt["model_name"], pretrained=False,
                         dropout=ckpt.get("dropout", 0.4))
    model.load_state_dict(ckpt["model_state"])
    model.to(device)
    return model, ckpt


def evaluate_checkpoint(checkpoint_path, data_frames_root, device, out_dir, batch_size=32):
    model, ckpt = load_model(checkpoint_path, device)
    image_size = ckpt.get("image_size", 224)
    grayscale = ckpt.get("grayscale", False)
    name = ckpt["model_name"]

    test_set = DeepfakeFrameDataset(Path(data_frames_root) / "test",
                                     image_size=image_size, train=False,
                                     grayscale=grayscale)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False,
                              num_workers=2)

    frame_labels, frame_probs, video_ids = get_frame_predictions(model, test_loader, device)
    frame_metrics = compute_metrics(frame_labels, frame_probs)

    video_labels, video_probs, _ = aggregate_by_video(frame_labels, frame_probs, video_ids)
    video_metrics = compute_metrics(video_labels, video_probs)

    print(f"\n=== {name} ({checkpoint_path}) ===")
    print(f"-- Frame-level (sur {len(frame_labels)} frames) --")
    for k, v in frame_metrics.items():
        if k != "confusion_matrix":
            print(f"  {k}: {v:.4f}")
    print(f"-- Video-level (sur {len(video_labels)} vidéos, agrégation par moyenne) --")
    for k, v in video_metrics.items():
        if k != "confusion_matrix":
            print(f"  {k}: {v:.4f}")
    print(f"  confusion_matrix (vidéo): {video_metrics['confusion_matrix']}")

    # Classification report standard sklearn (precision/recall/f1/support par
    # classe + moyennes macro/weighted) -- format directement demandé par
    # l'encadrant, en plus des métriques calculées à la main ci-dessus.
    video_preds = (video_probs > 0.5).astype(int)
    report_str = classification_report(video_labels, video_preds,
                                        target_names=["real", "fake"], digits=4)
    print(f"\n-- Classification report (vidéo) --\n{report_str}")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / f"classification_report_{name}.txt"
    with open(report_path, "w") as f:
        f.write(f"=== {name} ({checkpoint_path}) ===\n")
        f.write(f"Video-level classification report ({len(video_labels)} vidéos)\n\n")
        f.write(report_str)
        f.write(f"\nconfusion_matrix (vidéo, [[VN,FP],[FN,VP]]): {video_metrics['confusion_matrix']}\n")
    print(f"Classification report sauvegardé dans {report_path}")
    cm = np.array(video_metrics["confusion_matrix"])
    plot_confusion_matrix(cm, f"Matrice de confusion (vidéo) - {name}",
                           out_dir / f"confusion_matrix_{name}.png")

    return name, frame_metrics, video_metrics, video_labels, video_probs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_frames_root", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--checkpoint2", type=str, default=None,
                         help="Optionnel: 2e modèle pour comparaison (ex: baseline)")
    parser.add_argument("--out_dir", type=str, default="../outputs")
    parser.add_argument("--batch_size", type=int, default=32)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    results = [evaluate_checkpoint(args.checkpoint, args.data_frames_root, device,
                                    args.out_dir, args.batch_size)]
    if args.checkpoint2:
        results.append(evaluate_checkpoint(args.checkpoint2, args.data_frames_root, device,
                                            args.out_dir, args.batch_size))

    if len(results) == 2:
        (name1, _, vm1, vl1, vp1), (name2, _, vm2, vl2, vp2) = results

        # Ensembling : moyenne des probabilités des deux modèles au niveau
        # vidéo. Gratuit (aucun ré-entraînement, une seule passe d'inférence
        # déjà faite pour chaque modèle) -- répond à l'objectif CDC #7
        # (comparaison à un CNN classique) en allant un cran plus loin :
        # est-ce que combiner les deux fait mieux que chacun séparément ?
        # Suppose vl1 == vl2 (même test set, même ordre de vidéos) : vrai
        # ici car les deux modèles sont évalués sur le même dossier test/.
        ensemble_probs = (vp1 + vp2) / 2
        ensemble_metrics = compute_metrics(vl1, ensemble_probs)
        print(f"\n=== Ensemble ({name1} + {name2}, moyenne des probabilités) ===")
        print("-- Video-level --")
        for k, v in ensemble_metrics.items():
            if k != "confusion_matrix":
                print(f"  {k}: {v:.4f}")
        print(f"  confusion_matrix (vidéo): {ensemble_metrics['confusion_matrix']}")

        fig, ax = plt.subplots(figsize=(5, 5))
        for name, vl, vp in [(name1, vl1, vp1), (name2, vl2, vp2),
                              ("Ensemble", vl1, ensemble_probs)]:
            fpr, tpr, _ = roc_curve(vl, vp)
            ax.plot(fpr, tpr, label=f"{name} (AUC={auc(fpr, tpr):.3f})")
        ax.plot([0, 1], [0, 1], "k--", alpha=0.3)
        ax.set_xlabel("Taux de faux positifs")
        ax.set_ylabel("Taux de vrais positifs")
        ax.set_title("Comparaison ROC (niveau vidéo)")
        ax.legend()
        fig.tight_layout()
        out_path = Path(args.out_dir) / "roc_comparison.png"
        fig.savefig(out_path, dpi=150)
        print(f"\nCourbe ROC comparative sauvegardée dans {out_path}")

        print("\n=== Tableau récapitulatif (niveau vidéo) ===")
        print(f"{'Modèle':<20}{'Accuracy':<12}{'Precision':<12}{'Recall':<12}"
              f"{'F1':<12}{'AUC-ROC':<12}")
        for name, m in [(name1, vm1), (name2, vm2), ("Ensemble", ensemble_metrics)]:
            print(f"{name:<20}{m['accuracy']:<12.4f}{m['precision']:<12.4f}"
                  f"{m['recall']:<12.4f}{m['f1']:<12.4f}{m['auc_roc']:<12.4f}")


if __name__ == "__main__":
    main()
"""
cross_dataset_eval.py
-----------------------
Répond à la priorité 2 de l'encadrant : évaluation cross-dataset
(le modèle a été entraîné sur FaceForensics++, ici on teste sur un
dataset totalement différent, DFDC, jamais vu à l'entraînement).

Contrairement à un test isolé sur une seule vidéo, ce script évalue sur
TOUTES les images real/fake disponibles dans le dossier fourni et calcule
les mêmes métriques que sur le test FF++ (accuracy, balanced accuracy,
precision/recall/F1, AUC-ROC, AUC-PR, matrice de confusion) -- directement
comparables, pour objectiver la chute de performance en cross-dataset.

Attend un dossier organisé en <root>/real/*.png (ou .jpg) et
<root>/fake/*.png -- c'est déjà le format du dataset DFDC téléchargé
plus tôt (itamargr/dfdc-faces-of-the-train-sample).

Usage :
    python cross_dataset_eval.py --images_root /content/dfdc_sample/validation \
        --checkpoint ../outputs/effnet_b0_final.pt --n_per_class 200
"""
import argparse
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from dataset import build_transforms
from evaluate import compute_metrics, plot_confusion_matrix
from model import build_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--images_root", type=str, required=True,
                         help="Dossier avec real/ et fake/ (images déjà recadrées)")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--n_per_class", type=int, default=200,
                         help="Nombre d'images tirées par classe (real/fake). "
                              "None pour utiliser toutes les images disponibles.")
    parser.add_argument("--out_dir", type=str, default="../outputs")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = build_model(ckpt["model_name"], pretrained=False, dropout=ckpt.get("dropout", 0.4))
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()
    name = ckpt["model_name"]
    image_size = ckpt.get("image_size", 224)
    grayscale = ckpt.get("grayscale", False)
    transform = build_transforms(image_size, train=False, grayscale=grayscale)

    rng = random.Random(args.seed)
    root = Path(args.images_root)

    all_labels, all_probs = [], []
    for label_name, label in (("real", 0), ("fake", 1)):
        files = sorted((root / label_name).glob("*.png")) + sorted((root / label_name).glob("*.jpg"))
        if not files:
            raise FileNotFoundError(f"Aucune image trouvée dans {root / label_name}")
        if args.n_per_class is not None and len(files) > args.n_per_class:
            files = rng.sample(files, args.n_per_class)
        print(f"{label_name}: {len(files)} images évaluées")

        with torch.no_grad():
            for f in files:
                img = Image.open(f).convert("RGB")
                x = transform(img).unsqueeze(0).to(device)
                prob = torch.sigmoid(model(x)).item()
                all_labels.append(label)
                all_probs.append(prob)

    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)

    metrics = compute_metrics(all_labels, all_probs)

    print(f"\n=== Évaluation cross-dataset ({name}, entraîné sur FaceForensics++, "
          f"testé sur {root}) ===")
    print(f"Total images : {len(all_labels)}")
    for k, v in metrics.items():
        if k != "confusion_matrix":
            print(f"  {k}: {v:.4f}")
    print(f"  confusion_matrix: {metrics['confusion_matrix']}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cm = np.array(metrics["confusion_matrix"])
    plot_confusion_matrix(cm, f"Matrice de confusion (cross-dataset DFDC) - {name}",
                           out_dir / f"confusion_matrix_crossdataset_{name}.png")

    report_path = out_dir / f"cross_dataset_report_{name}.txt"
    with open(report_path, "w") as f:
        f.write(f"=== {name} ({args.checkpoint}) ===\n")
        f.write(f"Entraîné sur FaceForensics++, évalué en cross-dataset sur {root}\n")
        f.write(f"Total images : {len(all_labels)}\n\n")
        for k, v in metrics.items():
            if k != "confusion_matrix":
                f.write(f"{k}: {v:.4f}\n")
        f.write(f"confusion_matrix: {metrics['confusion_matrix']}\n")
    print(f"\nRapport sauvegardé dans {report_path}")


if __name__ == "__main__":
    main()
"""
train.py (version vidéo + K-fold + scheduler paramétrable)
--------------------------
Entraîne le classifieur frame par frame (STEP 3/4 de l'article) sur les
frames extraites par extract_frames.py. Fonctionne pour --model
efficientnet_b0 ou --model resnet18 (même script pour le modèle principal
et pour le baseline de comparaison).

NOUVEAUTÉS (retours encadrant) :
  - --kfold K : active la validation croisée au niveau vidéo (K >= 2).
    Combine train/+val/ (le test/ officiel reste intact et à part),
    redécoupe en K folds stratifiés (real/fake) au niveau vidéo, entraîne
    un modèle par fold, puis rapporte moyenne/écart-type du meilleur
    val_loss / val_acc sur les K folds. Résumé écrit dans
    <out>.cv_summary.json et un modèle par fold dans <out>_fold<i>.pt.
    Sans --kfold (ou --kfold 0/1), comportement inchangé : un seul
    entraînement sur train/ vs val/ (splits fixés par prepare_data.py).
  - --patience par défaut 20 (au lieu de 15) — peut aller jusqu'à 50.
  - --scheduler {plateau,cosine} : deux façons d'adapter le learning rate
    automatiquement pendant l'entraînement ("adaptatif" = pas besoin de
    fixer un LR constant à la main).

Usage (entraînement simple) :
    python train.py --data_frames_root ../data_frames --model efficientnet_b0 \
        --epochs 300 --patience 20 --lr 1e-4 --scheduler plateau \
        --out ../outputs/effnet_b0.pt

Usage (validation croisée à 5 folds) :
    python train.py --data_frames_root ../data_frames --model efficientnet_b0 \
        --kfold 5 --epochs 300 --patience 20 --out ../outputs/effnet_b0_cv.pt

Usage (comparaison RGB vs niveaux de gris, Q2 encadrant) :
    python train.py --data_frames_root ../data_frames --model efficientnet_b0 \
        --seed 42 --out ../outputs/effnet_b0_rgb.pt
    python train.py --data_frames_root ../data_frames --model efficientnet_b0 \
        --seed 42 --grayscale --out ../outputs/effnet_b0_gray.pt

Usage (comparaison de tailles d'image, Q1 encadrant — pas besoin de
relancer extract_frames.py tant que --image_size <= taille d'extraction) :
    python train.py --data_frames_root ../data_frames --image_size 128 \
        --out ../outputs/effnet_b0_128.pt
"""

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import get_split_datasets, get_kfold_video_splits, FrameListDataset, build_transforms
from model import build_model


def set_seed(seed: int):
    """Reproductibilité : mêmes résultats d'un run à l'autre pour un même
    seed (important pour comparer équitablement RGB vs grayscale, ou
    différentes valeurs de patience/weight_decay)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def run_epoch(model, loader, criterion, optimizer, device, train=True, grad_clip=1.0):
    model.train() if train else model.eval()
    total_loss, total_correct, total_n = 0.0, 0, 0

    torch.set_grad_enabled(train)
    for x, y, _video_id in tqdm(loader, leave=False):
        x, y = x.to(device), y.to(device)

        if train:
            optimizer.zero_grad()

        logits = model(x)
        loss = criterion(logits, y)

        if train:
            loss.backward()
            if grad_clip and grad_clip > 0:
                # Limite la norme du gradient : évite les mises à jour trop
                # brutales (loss qui explose) sur des batches "difficiles",
                # stabilise l'entraînement sans agir sur la capacité du
                # modèle (donc n'a pas d'effet anti-overfitting direct,
                # mais évite les échecs d'entraînement).
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

        preds = (torch.sigmoid(logits) > 0.5).float()
        total_correct += (preds == y).sum().item()
        total_loss += loss.item() * x.size(0)
        total_n += x.size(0)

    return total_loss / total_n, total_correct / total_n


def build_scheduler(name, optimizer, args):
    """
    Deux stratégies de learning rate adaptatif :
      - 'plateau' (défaut) : ReduceLROnPlateau, réduit le LR quand le
        val_loss stagne pendant --scheduler_patience epochs.
      - 'cosine' : CosineAnnealingLR, décroît le LR en douceur sur toute
        la durée --epochs, sans dépendre du val_loss.
    Le nom est retourné pour que la boucle d'entraînement sache comment
    appeler .step() (avec ou sans argument).
    """
    if name == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=args.scheduler_patience
        )
    elif name == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(args.epochs, 1)
        )
    else:
        raise ValueError(f"Scheduler inconnu: {name}")
    return scheduler


def train_one_fold(args, train_set, val_set, device, out_path, fold_tag=None, resume=None):
    """
    Boucle d'entraînement complète (early stopping inclus) pour UN split
    train/val donné. Utilisée telle quelle en mode simple (un seul appel)
    et en mode --kfold (un appel par fold, avec fold_tag='fold1', 'fold2'...).
    Retourne (best_val_loss, best_val_acc, history).
    """
    tag = f"[{fold_tag}] " if fold_tag else ""
    print(f"{tag}train={len(train_set)} frames  val={len(val_set)} frames")

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                               num_workers=args.num_workers, pin_memory=True)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False,
                             num_workers=args.num_workers, pin_memory=True)

    model = build_model(args.model, pretrained=True, dropout=args.dropout,
                         freeze_backbone=args.freeze_backbone).to(device)

    # Dataset déséquilibré (~3x plus de fake que de real) : on pondère la
    # classe positive (label=1=fake) pour éviter que le modèle ne prédise
    # "fake" par défaut. pos_weight = n_real / n_fake (compte sur le train
    # uniquement, jamais sur val/test pour ne pas biaiser l'évaluation).
    n_real = sum(1 for _, y, _ in train_set.samples if y == 0)
    n_fake = len(train_set) - n_real
    pos_weight = torch.tensor(n_real / max(n_fake, 1), device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    # AdamW (et non Adam) : le weight_decay y est un vrai découplage L2,
    # contrairement à Adam où il se mélange à l'estimation du moment (bug
    # connu, cf. papier "Decoupled Weight Decay Regularization").
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr, weight_decay=args.weight_decay,
    )
    scheduler = build_scheduler(args.scheduler, optimizer, args)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    start_epoch = 1
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val_loss = float("inf")
    best_val_acc = 0.0
    epochs_no_improve = 0

    last_path = out_path.with_name(out_path.stem + "_last.pt")
    if resume and Path(resume).exists():
        ckpt = torch.load(resume, map_location=device)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        if ckpt.get("scheduler_state") is not None:
            scheduler.load_state_dict(ckpt["scheduler_state"])
        start_epoch = ckpt["epoch"] + 1
        best_val_loss = ckpt["best_val_loss"]
        best_val_acc = ckpt.get("best_val_acc", 0.0)
        epochs_no_improve = ckpt["epochs_no_improve"]
        history = ckpt["history"]
        print(f"{tag}Reprise depuis l'epoch {start_epoch} (checkpoint: {resume})")

    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.time()
        train_loss, train_acc = run_epoch(model, train_loader, criterion,
                                           optimizer, device, train=True,
                                           grad_clip=args.grad_clip)
        val_loss, val_acc = run_epoch(model, val_loader, criterion,
                                       optimizer, device, train=False,
                                       grad_clip=args.grad_clip)

        if args.scheduler == "plateau":
            scheduler.step(val_loss)
        else:
            scheduler.step()

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        dt = time.time() - t0
        current_lr = optimizer.param_groups[0]["lr"]
        print(f"{tag}Epoch {epoch}/{args.epochs} ({dt:.0f}s) | "
              f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
              f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} | lr={current_lr:.2e}")

        torch.save({
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "epoch": epoch,
            "best_val_loss": best_val_loss,
            "best_val_acc": best_val_acc,
            "epochs_no_improve": epochs_no_improve,
            "history": history,
            "model_name": args.model,
            "image_size": args.image_size,
            "dropout": args.dropout,
            "grayscale": args.grayscale,
        }, last_path)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_val_acc = val_acc
            epochs_no_improve = 0
            torch.save({
                "model_state": model.state_dict(),
                "model_name": args.model,
                "image_size": args.image_size,
                "dropout": args.dropout,
                "grayscale": args.grayscale,
            }, out_path)
            print(f"{tag}  -> nouveau meilleur modèle sauvegardé dans {out_path}")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= args.patience:
                print(f"{tag}Early stopping (pas d'amélioration depuis "
                      f"{args.patience} epochs)")
                break

    history_path = out_path.with_suffix(".history.json")
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)
    print(f"{tag}Historique sauvegardé dans {history_path}")

    return best_val_loss, best_val_acc, history


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_frames_root", type=str, required=True,
                         help="Dossier contenant train/, val/, test/ "
                              "(sortie de extract_frames.py)")
    parser.add_argument("--model", type=str, default="efficientnet_b0",
                         choices=["efficientnet_b0", "resnet18"])
    parser.add_argument("--image_size", type=int, default=224,
                         help="Les frames sont déjà extraites en 224x224 (ou "
                              "autre) ; une valeur plus petite (160/128/64) "
                              "redimensionne à la volée, pas besoin de "
                              "relancer extract_frames.py (Q1 encadrant)")
    parser.add_argument("--epochs", type=int, default=300,
                         help="Plafond d'epochs. Avec l'early stopping actif, "
                              "l'entraînement s'arrête généralement bien avant : "
                              "mettre 300-500 ici est sans danger, ça ne veut pas "
                              "dire que 300-500 epochs seront réellement joués.")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4,
                         help="Learning rate initial (paramétrable). Voir "
                              "--scheduler pour l'adaptation automatique "
                              "pendant l'entraînement.")
    parser.add_argument("--scheduler", type=str, default="plateau",
                         choices=["plateau", "cosine"],
                         help="'plateau' réduit le LR quand le val_loss "
                              "stagne ; 'cosine' décroît le LR en douceur "
                              "sur toute la durée --epochs.")
    parser.add_argument("--weight_decay", type=float, default=1e-4,
                         help="Régularisation L2 (AdamW) contre l'overfitting")
    parser.add_argument("--dropout", type=float, default=0.5,
                         help="Probabilité de dropout dans la tête de classification")
    parser.add_argument("--grad_clip", type=float, default=1.0,
                         help="Norme max du gradient (0 pour désactiver)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--grayscale", action="store_true",
                         help="Force les images en niveaux de gris (3 canaux dupliqués) "
                              "au lieu de RGB, pour comparer les deux (Q2 encadrant)")
    parser.add_argument("--freeze_backbone", action="store_true")
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--out", type=str, default="../outputs/model.pt")
    parser.add_argument("--patience", type=int, default=20,
                         help="Early stopping: epochs sans amélioration du val_loss "
                              "avant arrêt. Peut monter jusqu'à 50 pour être plus "
                              "tolérant (--patience 50).")
    parser.add_argument("--scheduler_patience", type=int, default=5,
                         help="Epochs sans amélioration avant que le scheduler "
                              "'plateau' ne réduise le LR (doit rester < "
                              "--patience pour avoir une chance de réduire le "
                              "LR avant l'arrêt). Ignoré si --scheduler cosine.")
    parser.add_argument("--resume", type=str, default=None,
                         help="Chemin vers un checkpoint 'last' pour reprendre "
                              "l'entraînement (mode simple uniquement, pas "
                              "supporté avec --kfold)")
    parser.add_argument("--kfold", type=int, default=0,
                         help="Si >= 2 : active la validation croisée au niveau "
                              "vidéo sur K folds (combine train/+val/, test/ "
                              "reste intact). 0 ou 1 = comportement normal "
                              "(un seul split train/val fixé par "
                              "prepare_data.py).")
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}  |  seed={args.seed}  |  scheduler={args.scheduler}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if args.kfold and args.kfold >= 2:
        print(f"Validation croisée activée : {args.kfold} folds "
              f"(au niveau vidéo, test/ officiel non utilisé ici)")
        folds = get_kfold_video_splits(args.data_frames_root, k=args.kfold, seed=args.seed)

        train_tf = build_transforms(args.image_size, train=True, grayscale=args.grayscale)
        val_tf = build_transforms(args.image_size, train=False, grayscale=args.grayscale)

        fold_results = []
        for i, (train_samples, val_samples) in enumerate(folds, start=1):
            print(f"\n===== Fold {i}/{args.kfold} "
                  f"({len(train_samples)} frames train / {len(val_samples)} frames val) =====")
            train_set = FrameListDataset(train_samples, train_tf)
            val_set = FrameListDataset(val_samples, val_tf)
            fold_out = out_path.with_name(f"{out_path.stem}_fold{i}{out_path.suffix}")

            best_val_loss, best_val_acc, _history = train_one_fold(
                args, train_set, val_set, device, fold_out, fold_tag=f"fold{i}"
            )
            fold_results.append({
                "fold": i,
                "best_val_loss": best_val_loss,
                "best_val_acc": best_val_acc,
            })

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
        print("\n===== Résumé validation croisée =====")
        print(json.dumps(summary, indent=2))
        summary_path = out_path.with_suffix(".cv_summary.json")
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2)
        print(f"\nRésumé de validation croisée sauvegardé dans {summary_path}")

    else:
        train_set, val_set, _test_set = get_split_datasets(
            args.data_frames_root, image_size=args.image_size, grayscale=args.grayscale
        )
        train_one_fold(args, train_set, val_set, device, out_path, resume=args.resume)


if __name__ == "__main__":
    main()
"""
train.py (version vidéo)
--------------------------
Entraîne le classifieur frame par frame (STEP 3/4 de l'article) sur les
frames extraites par extract_frames.py. Fonctionne pour --model
efficientnet_b0 ou --model resnet18 (même script pour le modèle principal
et pour le baseline de comparaison).

Usage:
    python train.py --data_frames_root ../data_frames --model efficientnet_b0 \
        --epochs 15 --batch_size 32 --lr 1e-4 --out ../outputs/effnet_b0.pt
"""

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import get_split_datasets
from model import build_model


def run_epoch(model, loader, criterion, optimizer, device, train=True):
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
            optimizer.step()

        preds = (torch.sigmoid(logits) > 0.5).float()
        total_correct += (preds == y).sum().item()
        total_loss += loss.item() * x.size(0)
        total_n += x.size(0)

    return total_loss / total_n, total_correct / total_n


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_frames_root", type=str, required=True,
                         help="Dossier contenant train/, val/, test/ "
                              "(sortie de extract_frames.py)")
    parser.add_argument("--model", type=str, default="efficientnet_b0",
                         choices=["efficientnet_b0", "resnet18"])
    parser.add_argument("--image_size", type=int, default=224)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.4)
    parser.add_argument("--freeze_backbone", action="store_true")
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--out", type=str, default="../outputs/model.pt")
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--resume", type=str, default=None, help="Chemin vers un checkpoint 'last' pour reprendre l'entraînement")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    train_set, val_set, _test_set = get_split_datasets(
        args.data_frames_root, image_size=args.image_size
    )
    print(f"train={len(train_set)} frames  val={len(val_set)} frames")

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
    n_real = sum(1 for _, y, _ in train_set.samples if y == 0) if hasattr(train_set, "samples") else None
    if n_real is not None:
        n_fake = len(train_set) - n_real
        pos_weight = torch.tensor(n_real / max(n_fake, 1), device=device)
    else:
        pos_weight = None
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    start_epoch = 1
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val_loss = float("inf")
    epochs_no_improve = 0

    last_path = out_path.with_name(out_path.stem + "_last.pt")
    if args.resume and Path(args.resume).exists():
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        scheduler.load_state_dict(ckpt["scheduler_state"])
        start_epoch = ckpt["epoch"] + 1
        best_val_loss = ckpt["best_val_loss"]
        epochs_no_improve = ckpt["epochs_no_improve"]
        history = ckpt["history"]
        print(f"Reprise depuis l'epoch {start_epoch} (checkpoint: {args.resume})")

    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.time()
        train_loss, train_acc = run_epoch(model, train_loader, criterion,
                                           optimizer, device, train=True)
        val_loss, val_acc = run_epoch(model, val_loader, criterion,
                                       optimizer, device, train=False)
        scheduler.step(val_loss)

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        dt = time.time() - t0
        print(f"Epoch {epoch}/{args.epochs} ({dt:.0f}s) | "
              f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
              f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}")
        torch.save({
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "epoch": epoch,
            "best_val_loss": best_val_loss,
            "epochs_no_improve": epochs_no_improve,
            "history": history,
            "model_name": args.model,
            "image_size": args.image_size,
            "dropout": args.dropout,
        }, last_path)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            epochs_no_improve = 0
            torch.save({
                "model_state": model.state_dict(),
                "model_name": args.model,
                "image_size": args.image_size,
                "dropout": args.dropout,
            }, out_path)
            print(f"  -> nouveau meilleur modèle sauvegardé dans {out_path}")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= args.patience:
                print(f"Early stopping (pas d'amélioration depuis "
                      f"{args.patience} epochs)")
                break

    history_path = out_path.with_suffix(".history.json")
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)
    print(f"Historique sauvegardé dans {history_path}")


if __name__ == "__main__":
    main()
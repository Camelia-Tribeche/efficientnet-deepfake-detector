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
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import get_split_datasets, VideoAwareBatchSampler
from model import build_model


def set_seed(seed: int):
    """Reproductibilité : mêmes résultats d'un run à l'autre pour un même
    seed (important pour comparer équitablement RGB vs grayscale, ou
    différentes valeurs de patience/weight_decay)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def run_epoch(model, loader, criterion, optimizer, device, train=True, grad_clip=1.0,
              label_smoothing=0.0, scaler=None, amp=False):
    model.train() if train else model.eval()
    total_loss, total_correct, total_n = 0.0, 0, 0
    use_amp = amp and device.type == "cuda"

    torch.set_grad_enabled(train)
    for x, y, _video_id in tqdm(loader, leave=False):
        x, y = x.to(device), y.to(device)

        if train:
            optimizer.zero_grad()

        # Mixed precision : les calculs sous autocast() tournent en
        # float16 (2x plus vite, moitié moins de mémoire sur GPU) là où
        # c'est numériquement sûr (convolutions, matmuls) ; PyTorch garde
        # automatiquement certaines opérations sensibles (softmax, loss)
        # en float32. GradScaler compense la perte de précision du
        # gradient en float16 en le multipliant temporairement par un
        # facteur, pour éviter qu'il ne s'annule silencieusement
        # (underflow) avant d'être redivisé au moment de step().
        # Aucun effet sur le résultat final -- uniquement sur la vitesse
        # et l'empreinte mémoire, précieux vu le quota GPU limité.
        with torch.autocast(device_type="cuda", enabled=use_amp):
            logits = model(x)
            if train and label_smoothing > 0:
                y_smooth = y * (1 - label_smoothing) + 0.5 * label_smoothing
            else:
                y_smooth = y
            loss = criterion(logits, y_smooth)

        if train:
            if use_amp and scaler is not None:
                scaler.scale(loss).backward()
                if grad_clip and grad_clip > 0:
                    scaler.unscale_(optimizer)  # nécessaire avant de clipper en AMP
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                if grad_clip and grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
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
    parser.add_argument("--image_size", type=int, default=224,
                         help="Les frames sont déjà extraites en 224x224 ; "
                              "une valeur plus petite (160/128/64) redimensionne "
                              "à la volée, pas besoin de relancer extract_frames.py")
    parser.add_argument("--epochs", type=int, default=300,
                         help="Plafond d'epochs. Avec l'early stopping actif, "
                              "l'entraînement s'arrête généralement bien avant : "
                              "mettre 300-500 ici est sans danger, ça ne veut pas "
                              "dire que 300-500 epochs seront réellement joués.")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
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
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--amp", action="store_true",
                         help="Active la précision mixte (float16/float32) sur GPU : "
                              "~30-50%% d'entraînement plus rapide, même résultat final, "
                              "sans coût de qualité. Sans effet sur CPU.")
    parser.add_argument("--out", type=str, default="../outputs/model.pt")
    parser.add_argument("--patience", type=int, default=15,
                         help="Early stopping: epochs sans amélioration du val_loss "
                              "avant arrêt. 4 était trop bas (voir remarque encadrant #3).")
    parser.add_argument("--scheduler_patience", type=int, default=4,
                         help="Epochs sans amélioration avant que le scheduler ne "
                              "réduise le LR (doit rester < --patience pour avoir "
                              "une chance de réduire le LR avant l'arrêt).")
    parser.add_argument("--resume", type=str, default=None, help="Chemin vers un checkpoint 'last' pour reprendre l'entraînement")

    # --- Anti-overfitting (suite au diagnostic Run 1/3/4) ---
    parser.add_argument("--frames_per_video", type=int, default=None,
                         help="Sous-échantillonne N frames par vidéo, RE-tirées à chaque "
                              "epoch (train uniquement). Réduit la redondance frame->frame "
                              "d'une même vidéo qui permet au modèle de mémoriser la vidéo "
                              "plutôt que l'artefact de manipulation. None = toutes les frames.")
    parser.add_argument("--video_aware_batches", action="store_true",
                         help="Construit les batches en round-robin sur les vidéos pour "
                              "qu'un batch ne contienne (quasi) jamais deux frames de la "
                              "même vidéo.")
    parser.add_argument("--gradual_unfreeze", action="store_true",
                         help="Dégèle le backbone bloc par bloc au fil des epochs au lieu "
                              "de tout dégeler (overfitting rapide) ou tout geler "
                              "(sous-apprentissage, cf. Run 2) d'un coup.")
    parser.add_argument("--warmup_epochs", type=int, default=2,
                         help="Epochs où seule la tête de classification s'entraîne avant "
                              "de commencer à dégeler le backbone (si --gradual_unfreeze).")
    parser.add_argument("--unfreeze_every", type=int, default=3,
                         help="Dégèle un bloc backbone supplémentaire toutes les N epochs "
                              "après --warmup_epochs (si --gradual_unfreeze).")
    parser.add_argument("--backbone_lr_mult", type=float, default=0.1,
                         help="LR du backbone = lr * backbone_lr_mult (LR discriminatif : "
                              "la tête, jamais pré-entraînée, apprend plus vite que le "
                              "backbone ImageNet qu'on ne veut que légèrement ajuster).")
    parser.add_argument("--max_unfrozen_blocks", type=int, default=None,
                         help="Plafonne le dégel progressif à N blocs backbone maximum "
                              "(sur 9 pour EfficientNet-B0, 5 pour ResNet18). Sur le run "
                              "précédent, le meilleur val_loss correspondait à 4/9 blocs "
                              "dégelés ; au-delà, train_acc continue de monter (75%->84%) "
                              "sans que val_loss ne s'améliore -> capacité excédentaire. "
                              "None = pas de plafond (dégèle jusqu'à 9/9 ou 5/5).")
    parser.add_argument("--pos_weight_mode", type=str, default="standard",
                         choices=["standard", "inverse", "none"],
                         help="standard = n_real/n_fake (défaut, atténue le poids de "
                              "fake, classe majoritaire). inverse = n_fake/n_real "
                              "(suggestion de l'encadrant, à tester). none = pas de "
                              "pondération.")
    parser.add_argument("--jpeg_compression", action="store_true",
                         help="Active RandomJPEGCompression (vrai ré-encodage JPEG "
                              "qualité aléatoire 30-90) en plus des autres augmentations, "
                              "train uniquement -- recommandation 6 de l'encadrant.")
    parser.add_argument("--label_smoothing", type=float, default=0.0,
                         help="Adoucit les labels 0/1 en eps/2 .. 1-eps/2 avant la "
                              "BCEWithLogitsLoss. Empêche le modèle de devenir "
                              "sur-confiant sur des exemples d'entraînement mémorisables "
                              "(logits -> +-infini), ce qui limite la divergence du "
                              "val_loss même quand train_acc continue de monter. "
                              "0.0 = désactivé (comportement d'origine). Valeur typique : 0.05-0.1.")
    args = parser.parse_args()

    if args.freeze_backbone and args.gradual_unfreeze:
        raise ValueError("--freeze_backbone et --gradual_unfreeze sont incompatibles "
                          "(le premier gèle tout en permanence, le second gère le gel lui-même).")

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}  |  seed={args.seed}")

    scaler = torch.cuda.amp.GradScaler(enabled=(args.amp and device.type == "cuda"))
    if args.amp and device.type != "cuda":
        print("--amp demandé mais pas de GPU disponible : ignoré (sans effet sur CPU).")

    train_set, val_set, _test_set = get_split_datasets(
        args.data_frames_root, image_size=args.image_size, grayscale=args.grayscale,
        frames_per_video=args.frames_per_video, jpeg_compression=args.jpeg_compression,
    )
    n_videos_train = len(train_set.by_video)
    print(f"train={len(train_set)} frames ({n_videos_train} vidéos)  val={len(val_set)} frames"
          + (f"  [frames_per_video={args.frames_per_video}, resample() à chaque epoch]"
             if args.frames_per_video else ""))

    if args.video_aware_batches:
        train_sampler = VideoAwareBatchSampler(train_set, batch_size=args.batch_size,
                                                shuffle=True, seed=args.seed)
        train_loader = DataLoader(train_set, batch_sampler=train_sampler,
                                   num_workers=args.num_workers, pin_memory=True)
    else:
        train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                                   num_workers=args.num_workers, pin_memory=True)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False,
                             num_workers=args.num_workers, pin_memory=True)

    model = build_model(args.model, pretrained=True, dropout=args.dropout,
                         freeze_backbone=args.freeze_backbone).to(device)

    if args.gradual_unfreeze:
        # Démarre tête seule (0 bloc backbone dégelé) ; le planning
        # d'unfreeze est appliqué en tête de boucle d'epoch plus bas.
        model.freeze_all_backbone()
        n_blocks = model.num_backbone_blocks()
        print(f"Gradual unfreeze actif : {n_blocks} blocs backbone, "
              f"warmup={args.warmup_epochs} epochs, +1 bloc / {args.unfreeze_every} epochs")

    # Dataset déséquilibré (~3x plus de fake que de real) : on pondère la
    # classe positive (label=1=fake) pour éviter que le modèle ne prédise
    # "fake" par défaut. pos_weight = n_real / n_fake (compte sur le train
    # uniquement, jamais sur val/test pour ne pas biaiser l'évaluation).
    n_real = sum(1 for _, y, _ in train_set.samples if y == 0) if hasattr(train_set, "samples") else None
    if n_real is not None:
        n_fake = len(train_set) - n_real
        if args.pos_weight_mode == "standard":
            pos_weight = torch.tensor(n_real / max(n_fake, 1), device=device)
        elif args.pos_weight_mode == "inverse":
            # Testé sur suggestion de l'encadrant : pondère "fake" plus
            # fort au lieu de moins fort -- pousse le modèle à être plus
            # agressif à détecter les fake, potentiellement au prix de la
            # precision real. À comparer au "standard" sur les mêmes
            # métriques (balanced_accuracy notamment).
            pos_weight = torch.tensor(n_fake / max(n_real, 1), device=device)
        else:  # "none"
            pos_weight = None
        print(f"pos_weight_mode={args.pos_weight_mode} -> pos_weight="
              f"{pos_weight.item() if pos_weight is not None else None}")
    else:
        pos_weight = None
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    # AdamW (et non Adam) : le weight_decay y est un vrai découplage L2,
    # contrairement à Adam où il se mélange à l'estimation du moment (bug
    # connu, cf. papier "Decoupled Weight Decay Regularization"). C'était
    # annoncé dans le dernier commit mais jamais réellement appliqué.
    #
    # LR discriminatif : la tête est initialisée aléatoirement (doit
    # apprendre vite), le backbone est déjà pré-entraîné ImageNet (ne doit
    # être qu'ajusté finement, pas réappris -> LR plus faible). On passe
    # TOUS les paramètres à l'optimizer, même ceux actuellement gelés :
    # un paramètre avec requires_grad=False n'accumule jamais de .grad,
    # et AdamW/PyTorch ignore silencieusement les paramètres dont
    # .grad is None à chaque step(). Ça permet au dégel progressif de
    # simplement basculer requires_grad au fil des epochs SANS reconstruire
    # l'optimizer (donc sans perdre les moments Adam déjà accumulés).
    optimizer = torch.optim.AdamW(
        [
            {"params": model.head.parameters(), "lr": args.lr},
            {"params": model.backbone.parameters(), "lr": args.lr * args.backbone_lr_mult},
        ],
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=args.scheduler_patience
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

        # Nouveau tirage de frames par vidéo pour cette epoch (no-op si
        # --frames_per_video n'est pas utilisé).
        train_set.resample()

        if args.gradual_unfreeze:
            if epoch <= args.warmup_epochs:
                n_unfrozen = 0
            else:
                n_unfrozen = 1 + (epoch - args.warmup_epochs - 1) // args.unfreeze_every
            if args.max_unfrozen_blocks is not None:
                n_unfrozen = min(n_unfrozen, args.max_unfrozen_blocks)
            n_unfrozen = model.unfreeze_last_n_blocks(n_unfrozen)
            if epoch == 1 or (epoch > args.warmup_epochs and
                               (epoch - args.warmup_epochs - 1) % args.unfreeze_every == 0):
                print(f"  [gradual_unfreeze] epoch {epoch}: {n_unfrozen}/{model.num_backbone_blocks()} "
                      f"blocs backbone dégelés")

        train_loss, train_acc = run_epoch(model, train_loader, criterion,
                                           optimizer, device, train=True,
                                           grad_clip=args.grad_clip,
                                           label_smoothing=args.label_smoothing,
                                           scaler=scaler, amp=args.amp)
        val_loss, val_acc = run_epoch(model, val_loader, criterion,
                                       optimizer, device, train=False,
                                       grad_clip=args.grad_clip, amp=args.amp)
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
            "grayscale": args.grayscale,
            "freeze_backbone": args.freeze_backbone,
            "weight_decay": args.weight_decay,
            "lr": args.lr,
            "frames_per_video": args.frames_per_video,
            "video_aware_batches": args.video_aware_batches,
            "gradual_unfreeze": args.gradual_unfreeze,
            "backbone_lr_mult": args.backbone_lr_mult,
            "max_unfrozen_blocks": args.max_unfrozen_blocks,
            "label_smoothing": args.label_smoothing,
        }, last_path)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            epochs_no_improve = 0
            torch.save({
                "model_state": model.state_dict(),
                "model_name": args.model,
                "image_size": args.image_size,
                "dropout": args.dropout,
                "grayscale": args.grayscale,
                "freeze_backbone": args.freeze_backbone,
                "weight_decay": args.weight_decay,
                "lr": args.lr,
                "frames_per_video": args.frames_per_video,
                "video_aware_batches": args.video_aware_batches,
                "gradual_unfreeze": args.gradual_unfreeze,
                "backbone_lr_mult": args.backbone_lr_mult,
                "max_unfrozen_blocks": args.max_unfrozen_blocks,
                "label_smoothing": args.label_smoothing,
                "epoch": epoch,
                "val_loss": val_loss,
                "val_acc": val_acc,
                "train_loss": train_loss,
                "train_acc": train_acc,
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
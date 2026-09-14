"""
cross_validate.py
------------------
K-fold stratifié AU NIVEAU VIDÉO (jamais frame-level), pour répondre à la
demande de l'encadrant sans reproduire la fuite train/val du script de CV
précédent (dont les folds étaient visiblement construits frame par frame :
val_loss 0.02-0.09, train_acc/val_acc à 99% dès les premières epochs --
signature classique de mémorisation de vidéo, pas de généralisation).

Important : la cross-validation ne corrige PAS l'overfitting, elle mesure
la VARIANCE du score selon le découpage du dataset. On applique donc ici
exactement la même recette qui a donné le meilleur résultat en
entraînement simple (dégel progressif plafonné, LR discriminatif,
batching video-aware, label smoothing), et on regarde si le val_loss de
chaque fold est cohérent avec celui obtenu en entraînement simple
(~0.24) -- si les folds CV donnent des chiffres proches de 0.02-0.09
malgré ce garde-fou, ce serait le signe d'un autre problème de fuite,
pas d'une meilleure méthode.

Le dossier test/ n'est JAMAIS inclus dans la cross-validation : seuls
train/ et val/ sont regroupés puis re-découpés en K folds, pour garder
un jeu de test totalement intouché pour l'évaluation finale (evaluate.py).

Usage :
    python cross_validate.py --data_frames_root ../data_frames --model efficientnet_b0 \
        --k 5 --max_epochs_per_fold 60 --patience 10 \
        --video_aware_batches --gradual_unfreeze --warmup_epochs 2 --unfreeze_every 3 \
        --max_unfrozen_blocks 4 --backbone_lr_mult 0.1 --label_smoothing 0.05 \
        --lr 1e-4 --dropout 0.5 --weight_decay 1e-4 \
        --out_prefix ../outputs/cv_effnet
"""
import argparse
import copy
import json
import random
import statistics as st
from collections import defaultdict
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from dataset import VideoAwareBatchSampler, build_transforms
from evaluate import aggregate_by_video, compute_metrics, get_frame_predictions
from model import build_model
from redistribute_frames import parse_frame_filename
from train import run_epoch


class ListFrameDataset(Dataset):
    """Comme DeepfakeFrameDataset, mais construit depuis une liste de
    (path, label, video_id) déjà décidée en amont (un fold), plutôt que de
    scanner un dossier -- nécessaire ici car les folds sont recomposés à
    partir de train/ + val/ réunis."""

    def __init__(self, samples, transform):
        self.samples = samples  # [(path, label, video_id), ...]
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label, video_id = self.samples[idx]
        img = Image.open(path).convert("RGB")
        img = self.transform(img)
        return img, torch.tensor(label, dtype=torch.float32), video_id


def scan_pool(data_frames_root):
    """Scanne train/ et val/ (PAS test/) et groupe par (label, method, video_id)."""
    root = Path(data_frames_root)
    groups = defaultdict(list)  # (label, method, video_id) -> [(path, y), ...]
    for split in ("train", "val"):
        for label_name, y in (("real", 0), ("fake", 1)):
            folder = root / split / label_name
            if not folder.exists():
                continue
            for jpg in folder.glob("*.jpg"):
                method, video_id = parse_frame_filename(jpg, label=label_name)
                if method is None:
                    continue
                groups[(label_name, method, video_id)].append((jpg, y))
    return groups


def make_folds(groups, k, seed):
    """K-fold stratifié par (label, method), au niveau vidéo : chaque
    vidéo entière (donc toutes ses frames) est assignée à un seul fold."""
    by_lm = defaultdict(list)
    for key in groups:
        label, method, _video_id = key
        by_lm[(label, method)].append(key)

    rng = random.Random(seed)
    fold_of_key = {}
    for _lm, keys in by_lm.items():
        keys = sorted(keys)
        rng.shuffle(keys)
        for i, key in enumerate(keys):
            fold_of_key[key] = i % k
    return fold_of_key


def keys_to_samples(groups, keys):
    samples = []
    for key in keys:
        label, method, video_id = key
        y = 0 if label == "real" else 1
        uid = f"{method}__{video_id}"  # identifiant unique pour VideoAwareBatchSampler
        for (path, _y) in groups[key]:
            samples.append((path, y, uid))
    return samples


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_frames_root", required=True)
    parser.add_argument("--model", choices=["efficientnet_b0", "resnet18"], default="efficientnet_b0")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--image_size", type=int, default=224)
    parser.add_argument("--grayscale", action="store_true")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--max_epochs_per_fold", type=int, default=60,
                         help="Plafond d'epochs par fold. Contrairement au train.py "
                              "principal (jusqu'à 500), on reste raisonnable ici car "
                              "le coût total = k x ce nombre.")
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--scheduler_patience", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--backbone_lr_mult", type=float, default=0.1)
    parser.add_argument("--video_aware_batches", action="store_true")
    parser.add_argument("--gradual_unfreeze", action="store_true")
    parser.add_argument("--warmup_epochs", type=int, default=2)
    parser.add_argument("--unfreeze_every", type=int, default=3)
    parser.add_argument("--max_unfrozen_blocks", type=int, default=None)
    parser.add_argument("--label_smoothing", type=float, default=0.0)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out_prefix", required=True)
    parser.add_argument("--start_fold", type=int, default=0,
                         help="Fold à partir duquel reprendre (0-indexé). Utile après un "
                              "crash : les folds 0..start_fold-1 sont sautés (leurs "
                              ".history.json doivent déjà exister). Le tirage des folds "
                              "étant déterministe (même seed), reprendre à start_fold=N "
                              "donne exactement les mêmes folds que si tout avait tourné "
                              "d'un coup -- rien n'est recalculé différemment.")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}  |  seed={args.seed}  |  k={args.k}  |  model={args.model}")

    groups = scan_pool(args.data_frames_root)
    print(f"{len(groups)} vidéos dans le pool (train+val réunis, test exclu).")
    fold_of_key = make_folds(groups, args.k, args.seed)

    train_tf = build_transforms(args.image_size, train=True, grayscale=args.grayscale)
    eval_tf = build_transforms(args.image_size, train=False, grayscale=args.grayscale)

    fold_results = []
    if args.start_fold > 0:
        print(f"Reprise à partir du fold {args.start_fold + 1} : rechargement des "
              f"résultats déjà sauvegardés pour les folds 1..{args.start_fold}.")
        for f_idx in range(args.start_fold):
            result_path = Path(f"{args.out_prefix}_fold{f_idx + 1}.result.json")
            if not result_path.exists():
                raise FileNotFoundError(
                    f"--start_fold={args.start_fold} suppose que {result_path} existe "
                    f"(résultat sauvegardé du fold {f_idx + 1}), mais il est introuvable. "
                    f"Vérifiez --out_prefix, ou relancez sans --start_fold."
                )
            with open(result_path) as rf:
                fold_results.append(json.load(rf))
            print(f"  Fold {f_idx + 1} rechargé (val_loss={fold_results[-1]['best_val_loss']:.4f}).")

    for fold in range(args.start_fold, args.k):
        print(f"\n===== Fold {fold + 1}/{args.k} =====")
        val_keys = [k_ for k_, f in fold_of_key.items() if f == fold]
        train_keys = [k_ for k_, f in fold_of_key.items() if f != fold]

        train_samples = keys_to_samples(groups, train_keys)
        val_samples = keys_to_samples(groups, val_keys)
        print(f"train={len(train_samples)} frames ({len(train_keys)} vidéos)  "
              f"val={len(val_samples)} frames ({len(val_keys)} vidéos)")

        train_set = ListFrameDataset(train_samples, train_tf)
        val_set = ListFrameDataset(val_samples, eval_tf)

        if args.video_aware_batches:
            sampler = VideoAwareBatchSampler(train_set, batch_size=args.batch_size,
                                              shuffle=True, seed=args.seed)
            train_loader = DataLoader(train_set, batch_sampler=sampler,
                                       num_workers=args.num_workers, pin_memory=True)
        else:
            train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                                       num_workers=args.num_workers, pin_memory=True)
        val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False,
                                 num_workers=args.num_workers, pin_memory=True)

        model = build_model(args.model, pretrained=True, dropout=args.dropout,
                             freeze_backbone=False).to(device)
        if args.gradual_unfreeze:
            model.freeze_all_backbone()

        optimizer = torch.optim.AdamW(
            [
                {"params": model.head.parameters(), "lr": args.lr},
                {"params": model.backbone.parameters(), "lr": args.lr * args.backbone_lr_mult},
            ],
            weight_decay=args.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=args.scheduler_patience)
        criterion = torch.nn.BCEWithLogitsLoss()

        best_val_loss, best_val_acc, best_epoch = float("inf"), None, None
        best_state = None
        epochs_no_improve = 0
        history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

        for epoch in range(1, args.max_epochs_per_fold + 1):
            if args.gradual_unfreeze:
                if epoch <= args.warmup_epochs:
                    n_unfrozen = 0
                else:
                    n_unfrozen = 1 + (epoch - args.warmup_epochs - 1) // args.unfreeze_every
                if args.max_unfrozen_blocks is not None:
                    n_unfrozen = min(n_unfrozen, args.max_unfrozen_blocks)
                model.unfreeze_last_n_blocks(n_unfrozen)

            train_loss, train_acc = run_epoch(
                model, train_loader, criterion, optimizer, device, train=True,
                grad_clip=args.grad_clip, label_smoothing=args.label_smoothing)
            val_loss, val_acc = run_epoch(
                model, val_loader, criterion, optimizer, device, train=False,
                grad_clip=args.grad_clip)
            scheduler.step(val_loss)

            history["train_loss"].append(train_loss)
            history["train_acc"].append(train_acc)
            history["val_loss"].append(val_loss)
            history["val_acc"].append(val_acc)

            print(f"Fold {fold + 1} Epoch {epoch}/{args.max_epochs_per_fold} | "
                  f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
                  f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}")

            if val_loss < best_val_loss:
                best_val_loss, best_val_acc, best_epoch = val_loss, val_acc, epoch
                best_state = copy.deepcopy(model.state_dict())
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= args.patience:
                    print(f"Fold {fold + 1} : early stopping (pas d'amélioration "
                          f"depuis {args.patience} epochs)")
                    break

        history_path = f"{args.out_prefix}_fold{fold + 1}.history.json"
        with open(history_path, "w") as f:
            json.dump(history, f, indent=2)

        # Recharge le meilleur état de ce fold (pas le dernier -- celui qui
        # a donné le meilleur val_loss) pour calculer les métriques
        # complètes (precision/recall/F1/AUC), comme le fait evaluate.py
        # sur le test set. Sans ça, la CV ne rapportait que loss/accuracy,
        # insuffisant pour un rapport aussi détaillé que celui du run
        # d'entraînement simple.
        if best_state is not None:
            model.load_state_dict(best_state)
        frame_labels, frame_probs, video_ids = get_frame_predictions(model, val_loader, device)
        frame_metrics = compute_metrics(frame_labels, frame_probs)
        video_labels, video_probs, _ = aggregate_by_video(frame_labels, frame_probs, video_ids)
        video_metrics = compute_metrics(video_labels, video_probs)
        print(f"Fold {fold + 1} (best checkpoint, epoch {best_epoch}) -- métriques complètes "
              f"(video-level, {len(video_labels)} vidéos) :")
        for k, v in video_metrics.items():
            if k != "confusion_matrix":
                print(f"  {k}: {v:.4f}")
        print(f"  confusion_matrix: {video_metrics['confusion_matrix']}")

        fold_result = {
            "fold": fold + 1, "best_epoch": best_epoch,
            "best_val_loss": best_val_loss, "best_val_acc": best_val_acc,
            "n_train_videos": len(train_keys), "n_val_videos": len(val_keys),
            "video_accuracy": video_metrics["accuracy"],
            "video_precision": video_metrics["precision"],
            "video_recall": video_metrics["recall"],
            "video_f1": video_metrics["f1"],
            "video_auc_roc": video_metrics["auc_roc"],
            "video_confusion_matrix": video_metrics["confusion_matrix"],
            "frame_accuracy": frame_metrics["accuracy"],
            "frame_auc_roc": frame_metrics["auc_roc"],
        }
        fold_results.append(fold_result)
        # Sauvegarde immédiate (pas seulement à la toute fin) : si le
        # process crashe sur un fold suivant, ce résultat survit et peut
        # être rechargé via --start_fold plutôt que recalculé.
        result_path = f"{args.out_prefix}_fold{fold + 1}.result.json"
        with open(result_path, "w") as f:
            json.dump(fold_result, f, indent=2)
        print(f"Fold {fold + 1} terminé : meilleur val_loss={best_val_loss:.4f} "
              f"(epoch {best_epoch}), val_acc={best_val_acc:.4f}")

    losses = [r["best_val_loss"] for r in fold_results]
    accs = [r["best_val_acc"] for r in fold_results]
    v_accs = [r["video_accuracy"] for r in fold_results]
    v_precs = [r["video_precision"] for r in fold_results]
    v_recs = [r["video_recall"] for r in fold_results]
    v_f1s = [r["video_f1"] for r in fold_results]
    v_aucs = [r["video_auc_roc"] for r in fold_results]

    print("\n===== Résumé cross-validation =====")
    for r in fold_results:
        print(r)

    def mean_std(name, values):
        print(f"{name} : moyenne={st.mean(values):.4f}  écart-type={st.pstdev(values):.4f}")

    mean_std("val_loss           ", losses)
    mean_std("val_acc            ", accs)
    mean_std("video accuracy     ", v_accs)
    mean_std("video precision    ", v_precs)
    mean_std("video recall       ", v_recs)
    mean_std("video F1           ", v_f1s)
    mean_std("video AUC-ROC      ", v_aucs)

    summary_path = f"{args.out_prefix}_summary.json"
    with open(summary_path, "w") as f:
        json.dump({
            "folds": fold_results,
            "val_loss_mean": st.mean(losses), "val_loss_std": st.pstdev(losses),
            "val_acc_mean": st.mean(accs), "val_acc_std": st.pstdev(accs),
            "video_accuracy_mean": st.mean(v_accs), "video_accuracy_std": st.pstdev(v_accs),
            "video_precision_mean": st.mean(v_precs), "video_precision_std": st.pstdev(v_precs),
            "video_recall_mean": st.mean(v_recs), "video_recall_std": st.pstdev(v_recs),
            "video_f1_mean": st.mean(v_f1s), "video_f1_std": st.pstdev(v_f1s),
            "video_auc_roc_mean": st.mean(v_aucs), "video_auc_roc_std": st.pstdev(v_aucs),
        }, f, indent=2)
    print(f"Résumé sauvegardé dans {summary_path}")


if __name__ == "__main__":
    main()
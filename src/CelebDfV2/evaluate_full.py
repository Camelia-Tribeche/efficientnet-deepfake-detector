#!/usr/bin/env python3
"""
Full evaluation: threshold sweep on VAL -> apply chosen threshold to TEST.

Threshold selection matches threshold_tuning.py: same metrics per candidate
threshold, same --criterion choices, same --min_precision_fake floor, and
the same default 0.10-0.90 / step 0.01 grid.

Example (Kaggle):
    python evaluate_full.py \
        --checkpoint "/kaggle/input/.../efficientnetb0_final (3).pt" \
        --data-root  "/kaggle/input/.../data_frames_celebdf_clean" \
        --src-dir    /kaggle/working/efficientnet-deepfake-detector/src \
        --criterion macro_f1

Use a fixed threshold instead of sweeping:
    python evaluate_full.py ... --threshold 0.75
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader
from tqdm import tqdm


def parse_args():
    p = argparse.ArgumentParser(description="Threshold sweep on val + final eval on test.")
    p.add_argument("--checkpoint", required=True, help="Path to .pt checkpoint")
    p.add_argument("--data-root", required=True, help="Folder containing val/ and test/ frame dirs")
    p.add_argument("--src-dir", default="/kaggle/working/efficientnet-deepfake-detector/src",
                   help="Folder containing dataset.py and model.py")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--threshold", type=float, default=None,
                   help="Fixed threshold. If omitted, it is chosen by sweeping on val.")
    p.add_argument("--criterion", type=str, default="macro_f1",
                   choices=["accuracy", "macro_f1", "recall_fake", "balanced_accuracy"],
                   help="Metric to maximize on VAL when choosing the threshold "
                        "(ignored if --threshold is given).")
    p.add_argument("--min_precision_fake", type=float, default=0.0,
                   help="If --criterion=recall_fake, ignore thresholds whose fake "
                        "precision falls below this floor (avoids picking a threshold "
                        "that maximizes recall at the cost of all precision).")
    p.add_argument("--t-min", type=float, default=0.10)
    p.add_argument("--t-max", type=float, default=0.90)
    p.add_argument("--t-step", type=float, default=0.01)
    p.add_argument("--output-json", default=None, help="Optional path to save results as JSON")
    return p.parse_args()


def load_checkpoint_and_model(path, device):
    from model import build_model

    ckpt = torch.load(path, map_location=device, weights_only=False)
    val_loss, val_acc = ckpt.get("val_loss"), ckpt.get("val_acc")
    print(f"Loaded checkpoint: model={ckpt.get('model_name')}  epoch={ckpt.get('epoch')}  "
          f"val_loss={val_loss if val_loss is None else f'{val_loss:.4f}'}  "
          f"val_acc={val_acc if val_acc is None else f'{val_acc:.4f}'}")

    model = build_model(ckpt["model_name"], pretrained=False, dropout=ckpt.get("dropout", 0.5))
    model.load_state_dict(ckpt["model_state"])
    return ckpt, model.to(device).eval()


def run_inference(split_name, model, ckpt, args, device):
    """Returns video-level mean fake-probability, labels, and sorted video ids."""
    from dataset import DeepfakeFrameDataset

    ds = DeepfakeFrameDataset(
        str(Path(args.data_root) / split_name),
        image_size=ckpt.get("image_size", 224),
        train=False,
        grayscale=ckpt.get("grayscale", False),
    )
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=(device.type == "cuda"))
    n_videos = None
    for attr in ("by_video", "video_ids", "videos", "video_to_indices"):
        if hasattr(ds, attr):
            n_videos = len(getattr(ds, attr))
            break
    if n_videos is not None:
        print(f"{split_name}: {len(ds)} frames, {n_videos} videos")
    else:
        print(f"{split_name}: {len(ds)} frames")

    per_video_probs = defaultdict(list)
    video_true = {}
    with torch.no_grad():
        for x, y, vids in tqdm(loader, desc=f"Inference ({split_name})"):
            probs = torch.sigmoid(model(x.to(device))).view(-1).cpu().numpy()
            for prob, label, vid in zip(probs, y.numpy(), vids):
                per_video_probs[vid].append(float(prob))
                video_true[vid] = int(label)

    vids_sorted = sorted(per_video_probs)
    video_prob = np.array([np.mean(per_video_probs[v]) for v in vids_sorted])
    video_labels = np.array([video_true[v] for v in vids_sorted])
    return video_prob, video_labels, vids_sorted


def metrics_at_threshold(labels, probs, threshold):
    """Same metric set/definitions as threshold_tuning.py's metrics_at_threshold."""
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


def sweep_threshold(val_prob, val_labels, args):
    thresholds = np.arange(args.t_min, args.t_max + 1e-9, args.t_step)
    results = [metrics_at_threshold(val_labels, val_prob, float(t)) for t in thresholds]

    print("\n" + "=" * 70)
    print(f"THRESHOLD SWEEP ON VAL (video-level, {len(val_labels)} videos)")
    print("=" * 70)
    print(f"{'seuil':<8}{'accuracy':<10}{'bal_acc':<10}{'macro_f1':<10}"
          f"{'recall_F':<10}{'prec_F':<10}{'recall_R':<10}{'prec_R':<10}")
    for r in results:
        print(f"{r['threshold']:<8.2f}{r['accuracy']:<10.4f}{r['balanced_accuracy']:<10.4f}"
              f"{r['macro_f1']:<10.4f}{r['recall_fake']:<10.4f}{r['precision_fake']:<10.4f}"
              f"{r['recall_real']:<10.4f}{r['precision_real']:<10.4f}")

    if args.criterion == "recall_fake":
        candidates = [r for r in results if r["precision_fake"] >= args.min_precision_fake]
        if not candidates:
            print(f"[!] No threshold meets precision_fake >= {args.min_precision_fake}, "
                  f"falling back to all thresholds.")
            candidates = results
    else:
        candidates = results

    best = max(candidates, key=lambda r: r[args.criterion])
    default_val = metrics_at_threshold(val_labels, val_prob, 0.5)[args.criterion]
    print(f"\nBest threshold by '{args.criterion}' (on VAL): {best['threshold']:.2f}")
    print(f"  -> {args.criterion} = {best[args.criterion]:.4f} (vs 0.5000 -> "
          f"{args.criterion} = {default_val:.4f})")
    return best["threshold"]


def report(split, labels, prob, threshold):
    preds = (prob >= threshold).astype(int)
    cm = confusion_matrix(labels, preds, labels=[0, 1])
    n_real, n_fake = int((labels == 0).sum()), int((labels == 1).sum())
    tn, fp, fn, tp = (int(v) for v in cm.ravel())

    print("\n" + "=" * 70)
    print(f"FINAL {split.upper()} RESULTS (threshold={threshold:.2f})")
    print("=" * 70)
    res = {
        "threshold": threshold,
        "accuracy": accuracy_score(labels, preds),
        "macro_f1": f1_score(labels, preds, average="macro"),
        "auc_roc": roc_auc_score(labels, prob),
        "confusion_matrix": cm.tolist(),
        "false_negatives": fn, "n_fake": n_fake,
        "false_positives": fp, "n_real": n_real,
    }
    print(f"  accuracy  : {res['accuracy']:.4f}")
    print(f"  macro-F1  : {res['macro_f1']:.4f}")
    print(f"  auc_roc   : {res['auc_roc']:.4f}")
    print(f"  confusion_matrix [[TN, FP], [FN, TP]]: {cm.tolist()}")
    print(f"\n  False negatives (fake->real): {fn}/{n_fake} ({100 * fn / max(n_fake, 1):.2f}%)")
    print(f"  False positives (real->fake): {fp}/{n_real} ({100 * fp / max(n_real, 1):.2f}%)")
    print(f"\n--- Classification report ({split}, video-level) ---")
    print(classification_report(labels, preds, target_names=["real", "fake"], digits=4, zero_division=0))
    return res


def main():
    args = parse_args()
    sys.path.insert(0, args.src_dir)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    ckpt, model = load_checkpoint_and_model(args.checkpoint, device)

    results = {}

    # Step 1: pick the threshold on VAL (or use the fixed one)
    val_prob, val_labels, _ = run_inference("val", model, ckpt, args, device)
    if args.threshold is None:
        threshold = sweep_threshold(val_prob, val_labels, args)
    else:
        threshold = args.threshold
        print(f"\nUsing fixed threshold: {threshold:.2f} (sweep skipped)")
    results["val"] = report("val", val_labels, val_prob, threshold)

    # Step 2: apply once to TEST
    test_prob, test_labels, _ = run_inference("test", model, ckpt, args, device)
    results["test"] = report("test", test_labels, test_prob, threshold)

    if args.output_json:
        Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
        with open(args.output_json, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nSaved results to {args.output_json}")


if __name__ == "__main__":
    main()
#!/usr/bin/env python3
"""
Full evaluation: threshold sweep on VAL -> apply chosen threshold to TEST.

Example (Kaggle):
    python evaluate_full.py \
        --checkpoint "/kaggle/input/.../efficientnetb0_final (3).pt" \
        --data-root  "/kaggle/input/.../data_frames_celebdf_clean" \
        --src-dir    /kaggle/working/efficientnet-deepfake-detector/src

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
    p.add_argument("--t-min", type=float, default=0.10)
    p.add_argument("--t-max", type=float, default=0.95)
    p.add_argument("--t-step", type=float, default=0.05)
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


def sweep_threshold(val_prob, val_labels, args):
    print("\n" + "=" * 70)
    print("THRESHOLD SWEEP ON VAL (video-level)")
    print("=" * 70)
    print(f"{'thresh':>7} {'acc':>7} {'macroF1':>8} {'recall_fake':>12} {'prec_fake':>10} {'recall_real':>12}")

    best_t, best_f1 = 0.5, -1.0
    for t in np.arange(args.t_min, args.t_max + 1e-9, args.t_step):
        preds = (val_prob >= t).astype(int)
        acc = accuracy_score(val_labels, preds)
        f1m = f1_score(val_labels, preds, average="macro")
        rec_f = recall_score(val_labels, preds, pos_label=1, zero_division=0)
        prec_f = precision_score(val_labels, preds, pos_label=1, zero_division=0)
        rec_r = recall_score(val_labels, preds, pos_label=0, zero_division=0)
        marker = ""
        if f1m > best_f1:
            best_f1, best_t, marker = f1m, float(t), "  <-- best so far"
        print(f"{t:7.2f} {acc:7.4f} {f1m:8.4f} {rec_f:12.4f} {prec_f:10.4f} {rec_r:12.4f}{marker}")

    print(f"\nChosen threshold (max macro-F1 on val): {best_t:.2f}")
    return best_t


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
        with open(args.output_json, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nSaved results to {args.output_json}")


if __name__ == "__main__":
    main()
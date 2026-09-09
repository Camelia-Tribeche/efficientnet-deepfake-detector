"""
prepare_data.py (version vidéo)
--------------------------------
Scanne le dataset Kaggle "FaceForensics++ Dataset (C23)" (xdxd003/ff-c23)
déjà téléchargé et dézippé, sélectionne N vidéos par classe, et construit
un split TRAIN/VAL/TEST au niveau vidéo (pas frame) pour éviter toute
fuite de données entre splits.

Sortie : un fichier manifest.csv avec les colonnes
    video_path, label, method, split
label : 0 = real, 1 = fake
method: "youtube" (real) ou Deepfakes/Face2Face/FaceSwap/NeuralTextures/
        DeepFakeDetection (fake)

Structure attendue en entrée (dataset Kaggle dézippé), à adapter avec
--root si l'arborescence diffère légèrement :
    <root>/original_sequences/youtube/c23/videos/*.mp4          (real)
    <root>/manipulated_sequences/Deepfakes/c23/videos/*.mp4     (fake)
    <root>/manipulated_sequences/Face2Face/c23/videos/*.mp4     (fake)
    <root>/manipulated_sequences/FaceSwap/c23/videos/*.mp4      (fake)
    <root>/manipulated_sequences/NeuralTextures/c23/videos/*.mp4 (fake)

Usage:
    python prepare_data.py --root /content/ff_c23 \
        --n_real 200 --n_fake_per_method 50 --out ../manifest.csv
"""

import argparse
import csv
import random
from pathlib import Path

DEFAULT_FAKE_METHODS = ["Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"]


def find_videos(root: Path, patterns):
    found = []
    for pattern in patterns:
        found.extend(sorted(root.glob(pattern)))
    return found


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str, required=True,
                         help="Racine du dataset FF++ (C23) dézippé")
    parser.add_argument("--n_real", type=int, default=200,
                         help="Nombre de vidéos réelles à garder")
    parser.add_argument("--n_fake_per_method", type=int, default=50,
                         help="Nombre de vidéos fake à garder PAR méthode "
                              "(donc total fake ~= n_fake_per_method x nb_methodes)")
    parser.add_argument("--fake_methods", nargs="+", default=DEFAULT_FAKE_METHODS)
    parser.add_argument("--val_frac", type=float, default=0.10)
    parser.add_argument("--test_frac", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default="../manifest.csv")
    args = parser.parse_args()

    random.seed(args.seed)
    root = Path(args.root)

    # --- Vidéos réelles ---
    real_videos = find_videos(root, [
        "original/*.mp4",
        "original_sequences/youtube/c23/videos/*.mp4",
        "original_sequences/*/c23/videos/*.mp4",  # fallback si arborescence légèrement différente
    ])
    real_videos = sorted(set(real_videos))
    if len(real_videos) == 0:
        raise FileNotFoundError(
            f"Aucune vidéo réelle trouvée sous {root}. Vérifiez --root et "
            f"l'arborescence du dataset dézippé (ls -R pour inspecter)."
        )
    random.shuffle(real_videos)
    real_videos = real_videos[: args.n_real]

    # --- Vidéos fake, équilibrées par méthode ---
    fake_entries = []  # (path, method)
    for method in args.fake_methods:
        vids = find_videos(root, [
          f"{method}/*.mp4",
          f"manipulated_sequences/{method}/c23/videos/*.mp4"],)
        if len(vids) == 0:
            print(f"[!] Aucune vidéo trouvée pour la méthode {method}, ignorée.")
            continue
        random.shuffle(vids)
        chosen = vids[: args.n_fake_per_method]
        fake_entries.extend([(v, method) for v in chosen])
        print(f"[{method}] {len(vids)} dispo -> {len(chosen)} sélectionnées")

    if len(fake_entries) == 0:
        raise FileNotFoundError(f"Aucune vidéo fake trouvée sous {root}.")

    print(f"Réel: {len(real_videos)} vidéos | Fake: {len(fake_entries)} vidéos")

    def stratified_split(entries, val_frac, test_frac):
        """
        entries: liste de (path, label, method)
        Calcule le split INDÉPENDAMMENT pour chaque groupe (label, method),
        pour garantir que CHAQUE méthode (Deepfakes/Face2Face/FaceSwap/
        NeuralTextures/youtube) soit représentée dans train/val/test dans
        les bonnes proportions. Corrige un bug précédent où le split était
        calculé globalement puis réappliqué dans l'ordre original des
        entrées (non mélangé), ce qui faisait tomber des méthodes entières
        dans un seul split.
        """
        groups = {}
        for idx, (_path, label, method) in enumerate(entries):
            groups.setdefault((label, method), []).append(idx)

        splits = [None] * len(entries)
        for _key, idxs in groups.items():
            random.shuffle(idxs)
            n = len(idxs)
            n_test = int(n * test_frac)
            n_val = int(n * val_frac)
            n_train = n - n_val - n_test
            for i in idxs[:n_train]:
                splits[i] = "train"
            for i in idxs[n_train:n_train + n_val]:
                splits[i] = "val"
            for i in idxs[n_train + n_val:]:
                splits[i] = "test"
        return splits

    real_items = [(str(v), 0, "youtube") for v in real_videos]
    fake_items = [(str(v), 1, m) for v, m in fake_entries]
    all_items = real_items + fake_items

    all_splits = stratified_split(all_items, args.val_frac, args.test_frac)

    rows = [(path, label, method, split)
            for (path, label, method), split in zip(all_items, all_splits)]

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["video_path", "label", "method", "split"])
        writer.writerows(rows)

    print(f"\nManifest écrit dans {out_path} ({len(rows)} vidéos)")
    for split in ("train", "val", "test"):
        n_r = sum(1 for r in rows if r[3] == split and r[1] == 0)
        n_f = sum(1 for r in rows if r[3] == split and r[1] == 1)
        print(f"  {split}: {n_r} real, {n_f} fake")


if __name__ == "__main__":
    main()
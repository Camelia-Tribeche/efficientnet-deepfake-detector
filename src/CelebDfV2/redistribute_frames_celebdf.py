"""
redistribute_frames_celebdf.py
--------------------------------
Re-répartit les frames DÉJÀ EXTRAITES de Celeb-DF (par extract_frames.py)
entre train/val/test au niveau IDENTITÉ, sans refaire la détection de
visages -- rapide, comme redistribute_frames.py pour FF++.

Convention de nommage Celeb-DF (confirmée sur ce projet) :
    Fake  (Celeb-synthesis) : idX_idY_####      -> identités {idX, idY}
    Real  (Celeb-real)      : idX_####          -> identité {idX}
    Real  (YouTube-real)    : ####  (pas de idX) -> identité = nom du
                               fichier lui-même (jamais réutilisée
                               ailleurs, donc jamais à risque de fuite --
                               traitée comme une identité "singleton").

Différence avec redistribute_frames.py (FF++) : ce script COPIE les
fichiers depuis --src (dossier en lecture seule, ex: un dataset Kaggle
input) vers --dst (nouveau dossier en écriture, ex: /kaggle/working),
au lieu de déplacer les fichiers en place. Cela permet de partir d'un
dataset Kaggle "input" en lecture seule et de produire un nouveau
dataset propre dans /kaggle/working, sans toucher à l'original.

Méthode : union-find des identités partagées entre real et fake (comme
pour FF++), puis assignation de CHAQUE COMPOSANTE ENTIÈRE à un seul
split, avec stratification gloutonne au niveau composante pour viser
les proportions cibles par (label, method).

Usage:
    python redistribute_frames_celebdf.py \
        --src /kaggle/input/your-dataset/data_frames_celebdf \
        --dst /kaggle/working/data_frames_celebdf_clean \
        --manifest_in /kaggle/input/your-dataset/manifest_celebdf.csv \
        --manifest_out /kaggle/working/manifest_celebdf_clean.csv \
        --val_frac 0.10 --test_frac 0.10 --seed 42

    # Dry-run (rien n'est copié, juste un aperçu) :
    python redistribute_frames_celebdf.py --src ... --dst ... \
        --manifest_in ... --manifest_out ... --dry_run

    # Mesurer la fuite actuelle sans rien modifier :
    python redistribute_frames_celebdf.py --src ... --dst ... \
        --manifest_in ... --manifest_out ... --measure_leak_only
"""
import argparse
import csv
import random
import re
import shutil
from collections import defaultdict
from pathlib import Path

FAKE_PATTERN = re.compile(r"^id(\d+)_id(\d+)_\d+$")
REAL_CELEB_PATTERN = re.compile(r"^id(\d+)_\d+$")


def parse_frame_filename(jpg_path):
    """Retourne video_id depuis '<video_id>__f<idx>.jpg', ou None si le
    nom ne suit pas ce format."""
    parts = jpg_path.stem.split("__f")
    if len(parts) != 2:
        return None
    return parts[0]


def infer_method(label, video_id):

    if label == "fake":
        return "celeb-synthesis"
    if REAL_CELEB_PATTERN.match(video_id):
        return "celeb-real"
    return "youtube-real"


def extract_identities(label, video_id):
    
    if label == "fake":
        m = FAKE_PATTERN.match(video_id)
        if m:
            return {f"id{m.group(1)}", f"id{m.group(2)}"}
        return {video_id}
    m = REAL_CELEB_PATTERN.match(video_id)
    if m:
        return {f"id{m.group(1)}"}
    return {video_id}


class UnionFind:
    def __init__(self):
        self.parent = {}

    def find(self, x):
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[ra] = rb


def measure_leak(groups):
    
    real_split_by_identity = defaultdict(set)
    for (label, video_id), files in groups.items():
        if label == "real":
            for ident in extract_identities(label, video_id):
                real_split_by_identity[ident].add(files[0][0])

    leaks, total_fake = 0, 0
    for (label, video_id), files in groups.items():
        if label == "fake":
            total_fake += 1
            fake_split = files[0][0]
            for ident in extract_identities(label, video_id):
                other_splits = real_split_by_identity.get(ident, set()) - {fake_split}
                if other_splits:
                    leaks += 1
                    break
    return leaks, total_fake


def compute_identity_aware_splits(groups, val_frac, test_frac, seed):
    uf = UnionFind()
    for (label, video_id) in groups:
        idents = list(extract_identities(label, video_id))
        for a, b in zip(idents, idents[1:]):
            uf.union(a, b)
        if len(idents) == 1:
            uf.find(idents[0])

    component_of_key = {}
    component_members = defaultdict(list)
    for key in groups:
        label, video_id = key
        root = uf.find(next(iter(extract_identities(label, video_id))))
        component_of_key[key] = root
        component_members[root].append(key)

    by_lm_count = defaultdict(int)
    for (label, video_id) in groups:
        method = infer_method(label, video_id)
        by_lm_count[(label, method)] += 1

    targets = {}
    for (label, method), n in by_lm_count.items():
        n_test = int(n * test_frac)
        n_val = int(n * val_frac)
        n_train = n - n_val - n_test
        targets[(label, method)] = {"train": n_train, "val": n_val, "test": n_test}

    current = {lm: {"train": 0, "val": 0, "test": 0} for lm in targets}

    roots = list(component_members.keys())
    rng = random.Random(seed)
    rng.shuffle(roots)

    split_of_root = {}
    for root in roots:
        members = component_members[root]
        scores = {"train": 0, "val": 0, "test": 0}
        for (label, video_id) in members:
            method = infer_method(label, video_id)
            t = targets[(label, method)]
            c = current[(label, method)]
            for split in ("train", "val", "test"):
                scores[split] += t[split] - c[split]
        best_split = max(scores, key=scores.get)
        split_of_root[root] = best_split
        for (label, video_id) in members:
            method = infer_method(label, video_id)
            current[(label, method)][best_split] += 1

    new_split_of = {}
    for key in groups:
        new_split_of[key] = split_of_root[component_of_key[key]]
    return new_split_of, len(roots)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", required=True,
                         help="Dossier data_frames_celebdf EXISTANT (lecture seule, "
                              "ex: /kaggle/input/.../data_frames_celebdf)")
    parser.add_argument("--dst", required=True,
                         help="NOUVEAU dossier de sortie (écriture, ex: "
                              "/kaggle/working/data_frames_celebdf_clean)")
    parser.add_argument("--manifest_in", required=True,
                         help="manifest.csv existant (lecture seule)")
    parser.add_argument("--manifest_out", required=True,
                         help="Nouveau manifest.csv à écrire (avec les splits corrigés)")
    parser.add_argument("--val_frac", type=float, default=0.10)
    parser.add_argument("--test_frac", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry_run", action="store_true",
                         help="Affiche ce qui serait fait sans rien copier")
    parser.add_argument("--measure_leak_only", action="store_true",
                         help="Mesure la fuite actuelle et quitte, sans rien modifier")
    args = parser.parse_args()

    random.seed(args.seed)
    src = Path(args.src)
    dst = Path(args.dst)

    # 1. Scanner tous les .jpg existants dans SRC et grouper par (label, video_id)
    groups = defaultdict(list)  # (label, video_id) -> [(current_split, jpg_path), ...]
    n_ignored = 0
    for split in ("train", "val", "test"):
        for label in ("real", "fake"):
            folder = src / split / label
            if not folder.exists():
                continue
            for jpg in folder.glob("*.jpg"):
                video_id = parse_frame_filename(jpg)
                if video_id is None:
                    n_ignored += 1
                    continue
                groups[(label, video_id)].append((split, jpg))

    if n_ignored:
        print(f"[!] {n_ignored} fichiers dans un format inattendu ignorés.")
    print(f"{len(groups)} vidéos distinctes trouvées sur disque (source: {src}).")

    leaks, total_fake = measure_leak(groups)
    print(f"Fuite d'identité AVANT correctif : {leaks}/{total_fake} vidéos fake "
          f"({100*leaks/total_fake:.2f}%) ont une identité (source ou cible) dont "
          f"la vraie vidéo est dans un autre split.")
    if args.measure_leak_only:
        return

    # 2. Calcul du nouveau split
    new_split_of, n_components = compute_identity_aware_splits(
        groups, args.val_frac, args.test_frac, args.seed)
    print(f"Split identity-aware : {n_components} composantes d'identité.")

    # 3. COPIER (pas déplacer) les fichiers vers dst, selon le NOUVEAU split
    n_copied, n_total = 0, 0
    for (label, video_id), files in groups.items():
        new_split = new_split_of[(label, video_id)]
        dest_dir = dst / new_split / label
        if not args.dry_run:
            dest_dir.mkdir(parents=True, exist_ok=True)
        for old_split, jpg in files:
            dest_path = dest_dir / jpg.name
            n_total += 1
            if args.dry_run:
                if old_split != new_split:
                    print(f"[dry-run] {jpg} -> {dest_path}  (was {old_split})")
            else:
                shutil.copy2(str(jpg), str(dest_path))
                n_copied += 1

    print(f"\n{n_copied}/{n_total} fichiers copiés vers {dst}.")

    if args.dry_run:
        print("Dry-run : rien n'a été copié (manifest non écrit).")
        return

    # 4. Écrire le NOUVEAU manifest (lecture depuis manifest_in, écriture vers manifest_out)
    manifest_in_path = Path(args.manifest_in)
    with open(manifest_in_path, newline="") as f:
        rows = list(csv.DictReader(f))

    n_updated = 0
    for row in rows:
        video_id = Path(row["video_path"]).stem
        label = "fake" if int(row["label"]) == 1 else "real"
        key = (label, video_id)
        if key in new_split_of and row["split"] != new_split_of[key]:
            row["split"] = new_split_of[key]
            n_updated += 1

    manifest_out_path = Path(args.manifest_out)
    manifest_out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["video_path", "label", "method", "split"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Nouveau manifest écrit dans {manifest_out_path} ({n_updated} lignes changées vs original).")

    # 5. Vérification finale : la fuite doit être à 0
    groups_after = defaultdict(list)
    for (label, video_id), files in groups.items():
        new_split = new_split_of[(label, video_id)]
        groups_after[(label, video_id)] = [(new_split, f[1]) for f in files]
    leaks_after, total_fake_after = measure_leak(groups_after)
    print(f"Fuite d'identité APRÈS correctif : {leaks_after}/{total_fake_after} "
          f"({100*leaks_after/total_fake_after:.2f}%)")

    # 6. Stats finales
    print("\n--- Répartition finale (vidéos) ---")
    counts = defaultdict(int)
    for (label, video_id), split in new_split_of.items():
        method = infer_method(label, video_id)
        counts[(split, method)] += 1
    for k in sorted(counts):
        print(k, counts[k])


if __name__ == "__main__":
    main()
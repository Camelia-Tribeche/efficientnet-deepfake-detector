"""
redistribute_frames.py
-----------------------
Re-répartit les frames DÉJÀ EXTRAITES (par extract_frames.py) entre
train/val/test au niveau VIDÉO, SANS refaire la détection de visages
(MTCNN) -- donc rapide (secondes), contrairement à une ré-extraction
complète.

Deux modes de split :

1. --identity_aware (RECOMMANDÉ, par défaut) : corrige une fuite de
   données découverte sur ce projet -- une vidéo fake FaceForensics++
   est nommée <source>_<cible>.mp4 (visage de <source> incrusté sur la
   vidéo de <cible>). Un split naïf par (label, method) peut donc placer
   la vraie vidéo de <source> en train et une vidéo fake réutilisant ce
   même visage en validation : le modèle a alors déjà vu ce visage avant
   de juger sa version truquée -- fuite d'identité entre real et fake.
   Mesuré sur ce projet : 2566/4000 (64.15%) des vidéos fake concernées.
   Le correctif regroupe (union-find) toutes les vidéos (real + fake)
   partageant au moins une identité (source ou cible) en composantes, et
   assigne CHAQUE COMPOSANTE ENTIÈRE à un seul split. Une stratification
   gloutonne au niveau composante vise à respecter les proportions
   80/10/10 par (label, method) malgré le regroupement.

2. --no_identity_aware (ancien comportement) : split stratifié par
   (label, method) au niveau vidéo, sans notion d'identité. Conservé
   pour comparaison / reproductibilité des runs précédents.

Met aussi à jour manifest.csv (colonne split) et régénère
.progress.csv pour rester cohérent avec la nouvelle répartition.

Usage:
    python redistribute_frames.py --dst ../data_frames --manifest ../manifest.csv \
        --val_frac 0.10 --test_frac 0.10 --seed 42

    # Pour voir ce qui serait fait sans rien déplacer :
    python redistribute_frames.py --dst ../data_frames --manifest ../manifest.csv \
        --dry_run

    # Mesurer uniquement la fuite actuelle, sans rien modifier :
    python redistribute_frames.py --dst ../data_frames --manifest ../manifest.csv \
        --measure_leak_only
"""
import argparse
import csv
import random
import shutil
from collections import defaultdict
from pathlib import Path


def parse_frame_filename(jpg_path, label=None):
    """Retourne (method, video_id) depuis 'method__video_id__f<idx>.jpg'.
    Gère aussi l'ancien format 'video_id__f<idx>.jpg' pour label == 'real'
    (sans ambiguïté possible car une seule méthode source: youtube).
    Renvoie (None, None) si le nom ne suit aucun de ces formats."""
    parts = jpg_path.stem.split("__")
    if len(parts) >= 3 and parts[-1].startswith("f"):
        method = parts[0]
        video_id = "__".join(parts[1:-1])
        return method, video_id
    if len(parts) == 2 and parts[-1].startswith("f") and label == "real":
        video_id = parts[0]
        return "youtube", video_id
    return None, None


def extract_identities(label, video_id):
    """Renvoie l'ensemble des identités (personnes) impliquées dans une
    vidéo. Real : une seule identité (son propre id). Fake : deux
    identités (source_id, cible_id) d'après la convention de nommage
    FaceForensics++ '<source>_<cible>'. Si le nom ne suit pas ce format
    (cas inattendu), l'identité de repli est l'id de vidéo entier --
    la vidéo formera alors sa propre composante isolée plutôt que de
    planter."""
    if label == "real":
        return {video_id}
    parts = video_id.split("_")
    if len(parts) == 2:
        return {parts[0], parts[1]}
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
    """Reproduit la mesure de fuite du rapport : parmi les vidéos fake,
    combien ont une identité (source ou cible) dont la vraie vidéo se
    trouve dans un split DIFFÉRENT du split actuel de cette vidéo fake."""
    real_split_by_identity = {}
    for (label, method, video_id), files in groups.items():
        if label == "real":
            # toutes les frames d'une vidéo sont censées être dans le
            # même split ; on prend celui de la première rencontrée
            real_split_by_identity[video_id] = files[0][0]

    leaks, total_fake = 0, 0
    for (label, method, video_id), files in groups.items():
        if label != "real":
            total_fake += 1
            fake_split = files[0][0]
            for ident in extract_identities(label, video_id):
                if ident in real_split_by_identity and real_split_by_identity[ident] != fake_split:
                    leaks += 1
                    break
    return leaks, total_fake


def compute_identity_aware_splits(groups, val_frac, test_frac, seed):
    """Union-find des identités partagées entre real/fake, puis
    stratification gloutonne au niveau composante pour viser les
    proportions cibles par (label, method)."""
    uf = UnionFind()
    for (label, method, video_id) in groups:
        idents = list(extract_identities(label, video_id))
        for a, b in zip(idents, idents[1:]):
            uf.union(a, b)
        if len(idents) == 1:
            uf.find(idents[0])  # s'assure que l'identité existe dans l'UF

    # Regroupe les clés (label, method, video_id) par composante (racine
    # d'une de leurs identités -- toutes les identités d'une même vidéo
    # partagent la même racine après les union() ci-dessus).
    component_of_key = {}
    component_members = defaultdict(list)
    for key in groups:
        label, method, video_id = key
        root = uf.find(next(iter(extract_identities(label, video_id))))
        component_of_key[key] = root
        component_members[root].append(key)

    # Cibles par (label, method), calculées sur le nombre de VIDÉOS
    # (pas de frames) comme dans l'ancien split.
    by_lm_count = defaultdict(int)
    for (label, method, _vid) in groups:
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
        for (label, method, _vid) in members:
            t = targets[(label, method)]
            c = current[(label, method)]
            for split in ("train", "val", "test"):
                scores[split] += t[split] - c[split]
        best_split = max(scores, key=scores.get)
        split_of_root[root] = best_split
        for (label, method, _vid) in members:
            current[(label, method)][best_split] += 1

    new_split_of = {}
    for key in groups:
        new_split_of[key] = split_of_root[component_of_key[key]]
    return new_split_of, len(roots)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dst", required=True, help="Dossier data_frames existant")
    parser.add_argument("--manifest", required=True, help="manifest.csv à mettre à jour")
    parser.add_argument("--val_frac", type=float, default=0.10)
    parser.add_argument("--test_frac", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry_run", action="store_true",
                         help="Affiche ce qui serait fait sans déplacer les fichiers")
    parser.add_argument("--identity_aware", dest="identity_aware", action="store_true", default=True,
                         help="Split par composante d'identité (real+fake liés) -- RÉACTIVÉ par défaut : "
                              "corrige la fuite mesurée (64.15%% des vidéos fake) sans coûter de données "
                              "(80/10/10 exact préservé).")
    parser.add_argument("--no_identity_aware", dest="identity_aware", action="store_false",
                         help="Ancien comportement : split stratifié par (label, method) sans notion d'identité.")
    parser.add_argument("--measure_leak_only", action="store_true",
                         help="Mesure la fuite actuelle (avant tout correctif) et quitte, sans rien modifier.")
    args = parser.parse_args()

    random.seed(args.seed)
    dst = Path(args.dst)

    # 1. Scanner tous les .jpg existants et grouper par (label, method, video_id)
    groups = defaultdict(list)  # (label, method, video_id) -> [(current_split, jpg_path), ...]
    n_ignored = 0
    for split in ("train", "val", "test"):
        for label in ("real", "fake"):
            folder = dst / split / label
            if not folder.exists():
                continue
            for jpg in folder.glob("*.jpg"):
                method, video_id = parse_frame_filename(jpg, label=label)
                if method is None:
                    n_ignored += 1
                    continue
                groups[(label, method, video_id)].append((split, jpg))

    if n_ignored:
        print(f"[!] {n_ignored} fichiers dans un ancien format ignorés (non déplacés).")
    print(f"{len(groups)} vidéos distinctes trouvées sur disque.")

    leaks, total_fake = measure_leak(groups)
    print(f"Fuite d'identité AVANT correctif : {leaks}/{total_fake} vidéos fake "
          f"({100*leaks/total_fake:.2f}%) ont une identité (source ou cible) dont "
          f"la vraie vidéo est dans un autre split.")
    if args.measure_leak_only:
        return

    # 2. Calcul du nouveau split
    if args.identity_aware:
        new_split_of, n_components = compute_identity_aware_splits(
            groups, args.val_frac, args.test_frac, args.seed)
        print(f"Split identity-aware : {n_components} composantes d'identité.")
    else:
        by_lm = defaultdict(list)
        for (label, method, video_id) in groups:
            by_lm[(label, method)].append(video_id)
        new_split_of = {}
        for (label, method), vids in by_lm.items():
            vids = sorted(vids)
            random.shuffle(vids)
            n = len(vids)
            n_test = int(n * args.test_frac)
            n_val = int(n * args.val_frac)
            n_train = n - n_val - n_test
            for v in vids[:n_train]:
                new_split_of[(label, method, v)] = "train"
            for v in vids[n_train:n_train + n_val]:
                new_split_of[(label, method, v)] = "val"
            for v in vids[n_train + n_val:]:
                new_split_of[(label, method, v)] = "test"

    # 3. Déplacer les fichiers dont le split change
    n_moved, n_unchanged = 0, 0
    for (label, method, video_id), files in groups.items():
        new_split = new_split_of[(label, method, video_id)]
        for old_split, jpg in files:
            if old_split == new_split:
                n_unchanged += 1
                continue
            dest_dir = dst / new_split / label
            dest_dir.mkdir(parents=True, exist_ok=True)
            dest_path = dest_dir / jpg.name
            n_moved += 1
            if args.dry_run:
                print(f"[dry-run] {jpg} -> {dest_path}")
            else:
                shutil.move(str(jpg), str(dest_path))

    print(f"\n{n_moved} fichiers déplacés, {n_unchanged} déjà au bon endroit.")

    if args.dry_run:
        print("Dry-run : rien n'a été modifié (manifest/progress non touchés).")
        return

    # 4. Mettre à jour manifest.csv (colonne split) pour rester cohérent
    manifest_path = Path(args.manifest)
    with open(manifest_path, newline="") as f:
        rows = list(csv.DictReader(f))

    n_updated = 0
    for row in rows:
        video_id = Path(row["video_path"]).stem
        label = "fake" if int(row["label"]) == 1 else "real"
        method = row["method"]
        key = (label, method, video_id)
        if key in new_split_of and row["split"] != new_split_of[key]:
            row["split"] = new_split_of[key]
            n_updated += 1

    with open(manifest_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["video_path", "label", "method", "split"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"manifest.csv mis à jour ({n_updated} lignes de split changées).")

    # 5. Régénérer .progress.csv pour qu'il reflète la nouvelle répartition
    progress_path = dst / ".progress.csv"
    with open(progress_path, "w", newline="") as f:
        writer = csv.writer(f)
        for (label, method, video_id), new_split in new_split_of.items():
            writer.writerow([new_split, label, method, video_id])
    print(f".progress.csv régénéré ({len(new_split_of)} vidéos).")

    # 6. Vérification finale : la fuite doit être à 0
    groups_after = defaultdict(list)
    for (label, method, video_id), files in groups.items():
        new_split = new_split_of[(label, method, video_id)]
        groups_after[(label, method, video_id)] = [(new_split, f[1]) for f in files]
    leaks_after, total_fake_after = measure_leak(groups_after)
    print(f"Fuite d'identité APRÈS correctif : {leaks_after}/{total_fake_after} "
          f"({100*leaks_after/total_fake_after:.2f}%)")

    # 7. Stats finales (vidéos par split x méthode)
    print("\n--- Répartition finale (vidéos) ---")
    counts = defaultdict(int)
    for (label, method, video_id), split in new_split_of.items():
        counts[(split, method)] += 1
    for k in sorted(counts):
        print(k, counts[k])


if __name__ == "__main__":
    main()
"""
prepare_data.py (version Celeb-DF v2 — split global 80/10/10)
--------------------------------------
Scanne le dataset Kaggle "Celeb-DF (v2)" déjà téléchargé et dézippé,
sélectionne N vidéos réelles / fake, et construit un split
TRAIN/VAL/TEST au niveau vidéo (pas frame) — même logique que pour FF++,
pour éviter toute fuite de données entre splits.

Différences avec la version FF++ :
  - Pas de sous-dossiers "méthode" pour les fakes : une seule source
    (Celeb-synthesis).
  - Deux dossiers de vidéos réelles : Celeb-real + YouTube-real.
  - Fort déséquilibre de classes dans le dataset brut (~890 réelles vs
    ~5639 fake) -> on sous-échantillonne les fake au lieu d'en manquer.
  - Le dataset officiel fournit un split de test benchmark
    (List_of_testing_videos.txt). Par défaut on le respecte (permet de
    comparer ses résultats à la littérature) ; train/val sont ensuite
    tirés du reste. Utilisez --no_official_test_split pour repasser à un
    split aléatoire pur comme pour FF++.

--val_frac / --test_frac (NOUVEAU) : représentent maintenant des
    fractions GLOBALES du dataset sélectionné (par défaut 0.10 chacune,
    soit un split ~80/10/10, pour maximiser les données de train comme
    demandé par l'encadrant). Quand le split de test officiel est utilisé,
    sa taille est fixée par le fichier List_of_testing_videos.txt (donc
    pas forcément exactement 10%) : le script calcule alors automatiquement
    la fraction locale de --val_frac à appliquer sur le reste
    (train+val) pour que le val final représente quand même ~10% du total
    sélectionné. Les pourcentages réellement obtenus sont affichés à la
    fin pour vérification. Si vous voulez un contrôle strict et exact du
    80/10/10, utilisez --no_official_test_split.

Sortie : un fichier manifest.csv avec les colonnes
    video_path, label, method, split
label : 0 = real, 1 = fake
method: "celeb-real" / "youtube-real" (real) ou "celeb-synthesis" (fake)

Structure attendue en entrée (dataset Kaggle dézippé), à adapter avec
--root si l'arborescence diffère légèrement :
    <root>/Celeb-real/*.mp4
    <root>/YouTube-real/*.mp4
    <root>/Celeb-synthesis/*.mp4
    <root>/List_of_testing_videos.txt   (optionnel mais recommandé)

Usage:
    python prepare_data.py --root /content/celeb_df_v2 \
        --n_real 300 --n_fake 300 --val_frac 0.10 --test_frac 0.10 \
        --out ../manifest.csv
"""

import argparse
import csv
import random
from pathlib import Path

REAL_DIRS = ["Celeb-real", "YouTube-real"]
FAKE_DIR = "Celeb-synthesis"


def find_videos(root: Path, subdir: str):
    d = root / subdir
    if not d.exists():
        return []
    return sorted(d.glob("*.mp4"))


def load_official_test_set(root: Path):
    """Parse List_of_testing_videos.txt. Le format officiel est
    '<label> <chemin_relatif>' par ligne (ex: '1 Celeb-real/id0_0000.mp4'),
    mais on ne se fie PAS au chiffre de label (les conventions varient
    selon les copies/mirroirs) : on déduit le label du nom de dossier
    dans le chemin lui-même, ce qui est robuste.
    """
    list_path = root / "List_of_testing_videos.txt"
    if not list_path.exists():
        return None
    test_names = set()
    with open(list_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            rel_path = parts[-1]  # dernier champ = chemin relatif
            # On ne garde que le nom de fichier vidéo pour matcher, peu
            # importe le style exact du chemin dans le fichier officiel.
            test_names.add(Path(rel_path).name)
    return test_names


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str, required=True,
                         help="Racine du dataset Celeb-DF v2 dézippé")
    parser.add_argument("--n_real", type=int, default=300,
                         help="Nombre de vidéos réelles à garder au total "
                              "(réparties entre Celeb-real et YouTube-real "
                              "proportionnellement à ce qui est dispo)")
    parser.add_argument("--n_fake", type=int, default=300,
                         help="Nombre de vidéos fake à garder (sous-échantillonné "
                              "depuis Celeb-synthesis, qui en contient ~5639)")
    parser.add_argument("--val_frac", type=float, default=0.10,
                         help="Fraction GLOBALE (du dataset sélectionné) à mettre "
                              "en validation. Défaut 0.10 -> split ~80/10/10.")
    parser.add_argument("--test_frac", type=float, default=0.10,
                         help="Fraction GLOBALE à mettre en test. Utilisé "
                              "seulement si --no_official_test_split (sinon "
                              "la taille du test est fixée par "
                              "List_of_testing_videos.txt).")
    parser.add_argument("--no_official_test_split", action="store_true",
                         help="Ignore List_of_testing_videos.txt et fait un "
                              "split aléatoire pur train/val/test comme pour FF++ "
                              "(seul moyen d'avoir un 80/10/10 exact)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default="../manifest.csv")
    args = parser.parse_args()

    random.seed(args.seed)
    root = Path(args.root)

    # --- Collecte des vidéos réelles (2 sources) ---
    real_items = []  # (path, method)
    for sub in REAL_DIRS:
        vids = find_videos(root, sub)
        print(f"[{sub}] {len(vids)} vidéos trouvées")
        real_items.extend([(str(v), sub.lower()) for v in vids])
    if len(real_items) == 0:
        raise FileNotFoundError(
            f"Aucune vidéo réelle trouvée sous {root} (Celeb-real / "
            f"YouTube-real). Vérifiez --root avec `find {root} -maxdepth 2 -type d`."
        )
    random.shuffle(real_items)
    real_items = real_items[: args.n_real]

    # --- Collecte des vidéos fake (1 seule source, sous-échantillonnée) ---
    fake_vids = find_videos(root, FAKE_DIR)
    print(f"[{FAKE_DIR}] {len(fake_vids)} vidéos trouvées")
    if len(fake_vids) == 0:
        raise FileNotFoundError(f"Aucune vidéo fake trouvée sous {root}/{FAKE_DIR}.")
    random.shuffle(fake_vids)
    fake_items = [(str(v), "celeb-synthesis") for v in fake_vids[: args.n_fake]]

    print(f"Réel: {len(real_items)} vidéos sélectionnées | "
          f"Fake: {len(fake_items)} vidéos sélectionnées")

    all_items = [(p, 0, m) for p, m in real_items] + [(p, 1, m) for p, m in fake_items]
    total_n = len(all_items)

    # --- Split ---
    official_test_names = None if args.no_official_test_split else load_official_test_set(root)

    if official_test_names is not None:
        print(f"Split de test officiel trouvé "
              f"({len(official_test_names)} vidéos listées) — utilisé pour le test.")
        test_items = [it for it in all_items if Path(it[0]).name in official_test_names]
        rest_items = [it for it in all_items if Path(it[0]).name not in official_test_names]

        if len(test_items) == 0:
            print("[!] Aucune vidéo sélectionnée ne correspond au split officiel "
                  "(échantillon trop petit ?). Bascule sur un split aléatoire.")
            official_test_names = None
        else:
            # La taille du test est fixée par le fichier officiel (pas
            # forcément 10% exact). Pour quand même viser un val global de
            # --val_frac (défaut 0.10) et donc un train proche de 80%, on
            # convertit la fraction GLOBALE voulue en fraction LOCALE
            # (relative à rest_items = train+val), en la bornant à [0, 1].
            target_val_global = args.val_frac * total_n
            val_frac_local = 0.0
            if len(rest_items) > 0:
                val_frac_local = min(1.0, max(0.0, target_val_global / len(rest_items)))

            # Split train/val SÉPARÉMENT par classe (real / fake), puis on
            # combine -> garantit que le ratio real:fake voulu est respecté
            # dans train ET dans val, pas seulement en moyenne globale.
            rest_real = [it for it in rest_items if it[1] == 0]
            rest_fake = [it for it in rest_items if it[1] == 1]

            def split_train_val(items, frac_local):
                random.shuffle(items)
                n_val = int(round(len(items) * frac_local))
                return items[n_val:], items[:n_val]  # train, val

            train_real, val_real = split_train_val(rest_real, val_frac_local)
            train_fake, val_fake = split_train_val(rest_fake, val_frac_local)
            train_items = train_real + train_fake
            val_items = val_real + val_fake

            rows = ([(p, l, m, "train") for p, l, m in train_items]
                    + [(p, l, m, "val") for p, l, m in val_items]
                    + [(p, l, m, "test") for p, l, m in test_items])

    if official_test_names is None:
        # Idem : split train/val/test SÉPARÉMENT par classe, puis on combine.
        # Ici --val_frac / --test_frac sont directement des fractions
        # globales exactes -> 80/10/10 exact avec les défauts.
        real_only = [it for it in all_items if it[1] == 0]
        fake_only = [it for it in all_items if it[1] == 1]

        def split_train_val_test(items):
            random.shuffle(items)
            n = len(items)
            n_test = int(round(n * args.test_frac))
            n_val = int(round(n * args.val_frac))
            n_train = n - n_val - n_test
            return (items[:n_train], items[n_train:n_train + n_val],
                    items[n_train + n_val:])

        train_real, val_real, test_real = split_train_val_test(real_only)
        train_fake, val_fake, test_fake = split_train_val_test(fake_only)

        rows = ([(p, l, m, "train") for p, l, m in train_real + train_fake]
                + [(p, l, m, "val") for p, l, m in val_real + val_fake]
                + [(p, l, m, "test") for p, l, m in test_real + test_fake])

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
        n_split = n_r + n_f
        pct = 100.0 * n_split / total_n if total_n else 0.0
        print(f"  {split}: {n_r} real, {n_f} fake  ({n_split} vidéos, {pct:.1f}% du total)")


if __name__ == "__main__":
    main()
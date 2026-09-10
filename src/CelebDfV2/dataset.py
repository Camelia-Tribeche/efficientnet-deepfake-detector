"""
dataset.py (version vidéo + K-fold)
---------------------------
Charge les frames/visages déjà extraits par extract_frames.py, organisés en
    data_frames/<split>/<real|fake>/<video_id>__f<frame_idx>.jpg
Le split (train/val/test) a été décidé au niveau vidéo par prepare_data.py,
donc ici on se contente de lire le bon dossier — aucun risque de fuite
(deux frames de la même vidéo ne peuvent pas être dans deux splits).

Augmentations (STEP 2 de l'article) : rotation, flips, blackout partiel,
bruit gaussien, flou léger, passage en niveaux de gris — appliquées
uniquement sur le train.

NOUVEAU : validation croisée (K-fold) au niveau vidéo.
    get_kfold_video_splits() regroupe train/ + val/ (le test officiel
    n'est JAMAIS touché) et redécoupe en k folds stratifiés par label,
    en respectant le regroupement par vidéo (toutes les frames d'une
    même vidéo restent toujours ensemble, jamais à cheval entre le
    train et le val d'un même fold). Nécessite scikit-learn
    (pip install scikit-learn).
"""

import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFilter
from torch.utils.data import Dataset
from torchvision import transforms


class RandomBlackout:
    def __init__(self, p=0.3, max_frac=0.25):
        self.p = p
        self.max_frac = max_frac

    def __call__(self, img):
        if random.random() > self.p:
            return img
        w, h = img.size
        bw = int(w * random.uniform(0.05, self.max_frac))
        bh = int(h * random.uniform(0.05, self.max_frac))
        x0 = random.randint(0, max(1, w - bw))
        y0 = random.randint(0, max(1, h - bh))
        img = img.copy()
        img.paste(Image.new("RGB", (bw, bh), (0, 0, 0)), (x0, y0))
        return img


class RandomGaussianNoise:
    def __init__(self, p=0.3, std=10):
        self.p = p
        self.std = std

    def __call__(self, img):
        if random.random() > self.p:
            return img
        arr = np.array(img).astype(np.float32)
        noise = np.random.normal(0, self.std, arr.shape)
        arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
        return Image.fromarray(arr)


def build_transforms(image_size=224, train=True, grayscale=False):
    """
    grayscale=True force TOUTES les images (train/val/test) en niveaux de
    gris (répliqués sur 3 canaux pour rester compatible avec les backbones
    pré-entraînés ImageNet). Sert à comparer RGB vs Grayscale (Q2 de
    l'encadrant) à égalité de reste du pipeline.
    Quand grayscale=True, l'augmentation aléatoire "10% grayscale" du train
    est désactivée (elle n'aurait plus de sens : tout est déjà en gris).

    image_size : peut être 224, 160, 128, 64... (Q1 de l'encadrant). Les
    frames sont sauvegardées par extract_frames.py à une taille fixe
    (souvent 224) mais ce paramètre redimensionne à la volée ici, donc on
    peut comparer plusieurs tailles SANS relancer l'extraction, tant que
    la taille demandée est <= taille d'extraction.
    """
    # On garde la normalisation ImageNet même en niveaux de gris, car
    # l'image reste encodée sur 3 canaux (Grayscale num_output_channels=3)
    # pour rester compatible avec les backbones pré-entraînés.
    norm = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])
    if train:
        aug = [
            transforms.Resize((image_size, image_size)),
            transforms.RandomRotation(15),
            transforms.RandomHorizontalFlip(p=0.5),
            RandomBlackout(p=0.3),
            RandomGaussianNoise(p=0.3),
        ]
        if grayscale:
            aug.append(transforms.Grayscale(num_output_channels=3))
        else:
            aug.append(transforms.RandomApply(
                [transforms.Grayscale(num_output_channels=3)], p=0.1))
        aug.append(transforms.RandomApply(
            [transforms.Lambda(lambda im: im.filter(ImageFilter.GaussianBlur(1.5)))],
            p=0.2,
        ))
        aug += [transforms.ToTensor(), norm]
        return transforms.Compose(aug)

    eval_tf = [transforms.Resize((image_size, image_size))]
    if grayscale:
        eval_tf.append(transforms.Grayscale(num_output_channels=3))
    eval_tf += [transforms.ToTensor(), norm]
    return transforms.Compose(eval_tf)


class DeepfakeFrameDataset(Dataset):
    """
    root/<real|fake>/<video_id>__f<frame_idx>.jpg
    label 0 = real, 1 = fake.
    Expose aussi video_id par item (utile pour l'agrégation vidéo à l'éval).
    """

    def __init__(self, root, image_size=224, train=True, transform=None, grayscale=False):
        self.root = Path(root)
        self.samples = []  # (path, label, video_id)

        for label, cls in enumerate(("real", "fake")):
            cls_dir = self.root / cls
            if not cls_dir.exists():
                continue
            for p in sorted(cls_dir.glob("*.jpg")):
                video_id = p.stem.split("__f")[0]
                self.samples.append((p, label, video_id))

        if len(self.samples) == 0:
            raise FileNotFoundError(
                f"Aucune image trouvée dans {self.root}/real ou {self.root}/fake. "
                f"Avez-vous lancé extract_frames.py ?"
            )

        self.transform = transform or build_transforms(image_size, train=train, grayscale=grayscale)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label, video_id = self.samples[idx]
        img = Image.open(path).convert("RGB")
        img = self.transform(img)
        return img, torch.tensor(label, dtype=torch.float32), video_id


def get_split_datasets(data_frames_root, image_size=224, grayscale=False):
    """data_frames_root doit contenir train/, val/, test/ (chacun avec real/ fake/)."""
    root = Path(data_frames_root)
    train_set = DeepfakeFrameDataset(root / "train", image_size=image_size, train=True, grayscale=grayscale)
    val_set = DeepfakeFrameDataset(root / "val", image_size=image_size, train=False, grayscale=grayscale)
    test_set = DeepfakeFrameDataset(root / "test", image_size=image_size, train=False, grayscale=grayscale)
    return train_set, val_set, test_set


# ---------------------------------------------------------------------------
# Validation croisée (K-fold) au niveau vidéo
# ---------------------------------------------------------------------------

class FrameListDataset(Dataset):
    """
    Dataset construit à partir d'une liste (path, label, video_id) déjà
    filtrée en amont — utilisé pour construire les folds de la validation
    croisée sans dupliquer la logique de scan de dossier.
    """

    def __init__(self, samples, transform):
        if len(samples) == 0:
            raise ValueError("FrameListDataset a reçu une liste vide de samples.")
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label, video_id = self.samples[idx]
        img = Image.open(path).convert("RGB")
        img = self.transform(img)
        return img, torch.tensor(label, dtype=torch.float32), video_id


def load_all_samples(data_frames_root, splits=("train", "val")):
    """Scanne les dossiers indiqués (par défaut train/ + val/, JAMAIS test/)
    et retourne la liste combinée (path, label, video_id)."""
    root = Path(data_frames_root)
    samples = []
    for split in splits:
        split_dir = root / split
        if not split_dir.exists():
            continue
        for label, cls in enumerate(("real", "fake")):
            cls_dir = split_dir / cls
            if not cls_dir.exists():
                continue
            for p in sorted(cls_dir.glob("*.jpg")):
                video_id = p.stem.split("__f")[0]
                samples.append((p, label, video_id))
    if len(samples) == 0:
        raise FileNotFoundError(
            f"Aucune image trouvée sous {root} dans {splits}. "
            f"Avez-vous lancé extract_frames.py ?"
        )
    return samples


def get_kfold_video_splits(data_frames_root, k=5, seed=42):
    """
    Combine train/ + val/ (le test/ officiel n'est jamais touché : on ne
    fait de la validation croisée que sur les données destinées à
    l'entraînement/validation) puis redécoupe en k folds stratifiés par
    label, au niveau VIDÉO (jamais au niveau frame) pour garantir qu'aucune
    vidéo n'ait ses frames à cheval entre le train et le val d'un même
    fold — condition indispensable pour éviter la fuite de données.

    Retourne une liste de k tuples (train_samples, val_samples), chacun
    étant une liste (path, label, video_id) directement utilisable par
    FrameListDataset.
    """
    try:
        from sklearn.model_selection import StratifiedKFold
    except ImportError as e:
        raise ImportError(
            "La validation croisée (--kfold) nécessite scikit-learn : "
            "pip install scikit-learn"
        ) from e

    all_samples = load_all_samples(data_frames_root, splits=("train", "val"))

    # Un seul label par vidéo (toutes ses frames partagent le même label) :
    # on construit la correspondance video_id -> label pour stratifier au
    # niveau vidéo, pas au niveau frame (sinon des vidéos avec beaucoup de
    # frames pèseraient artificiellement plus lourd dans la stratification).
    video_label = {}
    for _path, label, vid in all_samples:
        video_label[vid] = label

    video_ids = np.array(sorted(video_label.keys()))
    labels = np.array([video_label[v] for v in video_ids])

    if k < 2:
        raise ValueError("--kfold doit être >= 2")
    min_class_count = min((labels == 0).sum(), (labels == 1).sum())
    if k > min_class_count:
        raise ValueError(
            f"--kfold={k} est trop grand pour le nombre de vidéos disponibles "
            f"(classe minoritaire = {min_class_count} vidéos). Réduisez k."
        )

    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)

    # Index rapide video_id -> liste de samples, pour ne pas reparcourir
    # toute la liste de samples à chaque fold.
    samples_by_video = {}
    for s in all_samples:
        samples_by_video.setdefault(s[2], []).append(s)

    folds = []
    for train_idx, val_idx in skf.split(video_ids, labels):
        train_vids = video_ids[train_idx]
        val_vids = video_ids[val_idx]
        train_samples = [s for vid in train_vids for s in samples_by_video[vid]]
        val_samples = [s for vid in val_vids for s in samples_by_video[vid]]
        folds.append((train_samples, val_samples))

    return folds
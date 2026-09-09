"""
dataset.py (version vidéo)
---------------------------
Charge les frames/visages déjà extraits par extract_frames.py, organisés en
    data_frames/<split>/<real|fake>/<video_id>__f<frame_idx>.jpg
Le split (train/val/test) a été décidé au niveau vidéo par prepare_data.py,
donc ici on se contente de lire le bon dossier — aucun risque de fuite
(deux frames de la même vidéo ne peuvent pas être dans deux splits).

Augmentations (STEP 2 de l'article) : rotation, flips, blackout partiel,
bruit gaussien, flou léger, passage en niveaux de gris — appliquées
uniquement sur le train.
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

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


def build_transforms(image_size=224, train=True):
    if train:
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.RandomRotation(15),
            transforms.RandomHorizontalFlip(p=0.5),
            RandomBlackout(p=0.3),
            RandomGaussianNoise(p=0.3),
            transforms.RandomApply([transforms.Grayscale(num_output_channels=3)], p=0.1),
            transforms.RandomApply(
                [transforms.Lambda(lambda im: im.filter(ImageFilter.GaussianBlur(1.5)))],
                p=0.2,
            ),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                  std=[0.229, 0.224, 0.225]),
        ])
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                              std=[0.229, 0.224, 0.225]),
    ])


class DeepfakeFrameDataset(Dataset):
    """
    root/<real|fake>/<video_id>__f<frame_idx>.jpg
    label 0 = real, 1 = fake.
    Expose aussi video_id par item (utile pour l'agrégation vidéo à l'éval).
    """

    def __init__(self, root, image_size=224, train=True, transform=None):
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

        self.transform = transform or build_transforms(image_size, train=train)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label, video_id = self.samples[idx]
        img = Image.open(path).convert("RGB")
        img = self.transform(img)
        return img, torch.tensor(label, dtype=torch.float32), video_id


def get_split_datasets(data_frames_root, image_size=224):
    """data_frames_root doit contenir train/, val/, test/ (chacun avec real/ fake/)."""
    root = Path(data_frames_root)
    train_set = DeepfakeFrameDataset(root / "train", image_size=image_size, train=True)
    val_set = DeepfakeFrameDataset(root / "val", image_size=image_size, train=False)
    test_set = DeepfakeFrameDataset(root / "test", image_size=image_size, train=False)
    return train_set, val_set, test_set

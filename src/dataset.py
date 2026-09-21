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

import io
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFilter
from torch.utils.data import Dataset, Sampler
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


class RandomJPEGCompression:
    """Réponse à la recommandation 6 de l'encadrant : contrairement à
    GaussianBlur/GaussianNoise (des approximations), ceci ré-encode
    VRAIMENT l'image en JPEG à une qualité aléatoire, puis la recharge --
    ça reproduit les vrais artefacts en blocs DCT de la compression
    (contrairement au flou/bruit gaussien, qui ne les imite qu'en surface).
    Utile pour un modèle qui devra un jour traiter des vidéos venues
    d'autres sources, avec des niveaux de compression différents de c23."""

    def __init__(self, p=0.3, quality_range=(30, 90)):
        self.p = p
        self.quality_range = quality_range

    def __call__(self, img):
        if random.random() > self.p:
            return img
        quality = random.randint(*self.quality_range)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=quality)
        buf.seek(0)
        return Image.open(buf).convert("RGB")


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


def build_transforms(image_size=224, train=True, grayscale=False, jpeg_compression=False):
    """
    grayscale=True force TOUTES les images (train/val/test) en niveaux de
    gris (répliqués sur 3 canaux pour rester compatible avec les backbones
    pré-entraînés ImageNet). Sert à comparer RGB vs Grayscale (Q2 de
    l'encadrant) à égalité de reste du pipeline.
    Quand grayscale=True, l'augmentation aléatoire "10% grayscale" du train
    est désactivée (elle n'aurait plus de sens : tout est déjà en gris).

    jpeg_compression=True active RandomJPEGCompression sur le train
    (recommandation 6 de l'encadrant) -- désactivé par défaut pour
    pouvoir comparer avec/sans, comme demandé explicitement dans son
    retour ("il faut comparer avec et sans chaque groupe d'augmentations").
    """
    # On garde la normalisation ImageNet même en niveaux de gris, car
    # l'image reste encodée sur 3 canaux (Grayscale num_output_channels=3)
    # pour rester compatible avec les backbones pré-entraînés.
    norm = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])
    if train:
        aug = [
            # RandomResizedCrop(scale=0.85-1.0) plutôt qu'un simple Resize :
            # MTCNN recadre chaque visage avec une marge fixe (20%), donc le
            # visage occupe toujours à peu près la même position/échelle
            # dans l'image -- une source de redondance supplémentaire entre
            # frames d'une même vidéo. Une légère variation aléatoire
            # d'échelle/position (jamais plus de 15% de recadrage, pour ne
            # pas risquer de couper des zones du visage utiles à la
            # détection d'artefacts) casse cette redondance à coût de
            # calcul quasi nul.
            transforms.RandomResizedCrop(image_size, scale=(0.85, 1.0), ratio=(0.95, 1.05)),
            transforms.RandomRotation(15),
            transforms.RandomHorizontalFlip(p=0.5),
            RandomBlackout(p=0.3),
            RandomGaussianNoise(p=0.3),
        ]
        if jpeg_compression:
            aug.append(RandomJPEGCompression(p=0.3))
        if grayscale:
            aug.append(transforms.Grayscale(num_output_channels=3))
        else:
            aug.append(transforms.RandomApply(
                [transforms.Grayscale(num_output_channels=3)], p=0.1))
        aug.append(transforms.RandomApply(
            [transforms.Lambda(lambda im: im.filter(ImageFilter.GaussianBlur(1.5)))],
            p=0.2,
        ))
        if not grayscale:
            # ColorJitter : simule les variations de balance des blancs /
            # exposition / contraste entre sources vidéo. Aide le modèle à
            # ne pas s'appuyer sur des indices de couleur propres à une
            # sous-population de vidéos (ex: toutes les "real" filmées
            # avec le même éclairage) plutôt que sur l'artefact réel.
            aug.append(transforms.RandomApply(
                [transforms.ColorJitter(brightness=0.2, contrast=0.2,
                                         saturation=0.2, hue=0.05)], p=0.3))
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

    def __init__(self, root, image_size=224, train=True, transform=None, grayscale=False,
                 frames_per_video=None, seed=42, jpeg_compression=False):
        """
        frames_per_video : si fourni, à chaque appel de resample() on ne
            garde que `frames_per_video` frames tirées au hasard par vidéo
            (au lieu des ~15-20 frames dispo). But : avec 69k+ frames pour
            quelques centaines/milliers de vidéos, le modèle voit beaucoup
            de quasi-doublons (même identité/éclairage/arrière-plan) et
            peut mémoriser la vidéo plutôt que l'artefact de manipulation.
            Sous-échantillonner + retirer un tirage différent à chaque
            epoch (au lieu de figer les mêmes frames) réduit cette
            redondance sans réduire le nombre réel de vidéos vues.
            None (défaut) = comportement d'origine, aucune limite.
        """
        self.root = Path(root)
        self.frames_per_video = frames_per_video
        self._rng = random.Random(seed)

        self.by_video = defaultdict(list)  # video_id -> [(path, label), ...]
        for label, cls in enumerate(("real", "fake")):
            cls_dir = self.root / cls
            if not cls_dir.exists():
                continue
            # .jpg (frames FaceForensics++ natives) + .png (images fusionnées
            # depuis un dataset externe via merge_external_dataset.py, ex:
            # DFDC, qui distribue ses images pré-recadrées en .png) -- sans
            # les deux extensions, les fichiers externes étaient chargés sur
            # disque par le merge mais silencieusement ignorés ici, aucune
            # erreur ne le signalait.
            files = sorted(list(cls_dir.glob("*.jpg")) + list(cls_dir.glob("*.png")))
            for p in files:
                video_id = p.stem.split("__f")[0]
                self.by_video[video_id].append((p, label))

        if len(self.by_video) == 0:
            raise FileNotFoundError(
                f"Aucune image trouvée dans {self.root}/real ou {self.root}/fake. "
                f"Avez-vous lancé extract_frames.py ?"
            )

        self.full_samples = [(p, label, vid) for vid, items in self.by_video.items()
                              for (p, label) in items]
        self.samples = self.full_samples  # sera écrasé par resample() si activé
        self.resample()

        self.transform = transform or build_transforms(image_size, train=train, grayscale=grayscale,
                                                         jpeg_compression=jpeg_compression)

    def resample(self):
        """À appeler au début de chaque epoch (train uniquement) quand
        frames_per_video est activé : retire un nouveau sous-échantillon
        aléatoire de frames par vidéo. No-op si frames_per_video est None."""
        if self.frames_per_video is None:
            self.samples = self.full_samples
            return
        samples = []
        for video_id, items in self.by_video.items():
            k = min(self.frames_per_video, len(items))
            chosen = self._rng.sample(items, k)
            samples.extend((p, label, video_id) for p, label in chosen)
        self._rng.shuffle(samples)
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label, video_id = self.samples[idx]
        img = Image.open(path).convert("RGB")
        img = self.transform(img)
        return img, torch.tensor(label, dtype=torch.float32), video_id


class VideoAwareBatchSampler(Sampler):
    """
    Construit les batches en tournant round-robin sur les vidéos plutôt
    qu'en tirant les indices au hasard sur toute la liste. Résultat : tant
    que batch_size < nombre de vidéos distinctes, un batch ne contient
    jamais deux frames de la même vidéo -> chaque batch force le modèle à
    comparer des vidéos différentes plutôt que de pouvoir "reconnaître"
    une vidéo déjà vue dans le même batch.
    Relit dataset.samples à CHAQUE epoch (via __iter__), donc reste
    cohérent avec resample() si frames_per_video est actif.
    """

    def __init__(self, dataset, batch_size, shuffle=True, seed=42, drop_last=False):
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.seed = seed
        self._epoch = 0

    def __iter__(self):
        rng = random.Random(self.seed + self._epoch)
        self._epoch += 1

        by_video = defaultdict(list)
        for idx, (_p, _y, vid) in enumerate(self.dataset.samples):
            by_video[vid].append(idx)

        video_ids = list(by_video.keys())
        if self.shuffle:
            rng.shuffle(video_ids)
            for v in video_ids:
                rng.shuffle(by_video[v])

        queues = [by_video[v] for v in video_ids]
        order = []
        while any(queues):
            for q in queues:
                if q:
                    order.append(q.pop())

        batches = [order[i:i + self.batch_size] for i in range(0, len(order), self.batch_size)]
        if self.drop_last and batches and len(batches[-1]) < self.batch_size:
            batches = batches[:-1]
        if self.shuffle:
            rng.shuffle(batches)
        for b in batches:
            yield b

    def __len__(self):
        n = len(self.dataset)
        return n // self.batch_size if self.drop_last else -(-n // self.batch_size)


def get_split_datasets(data_frames_root, image_size=224, grayscale=False, frames_per_video=None,
                        jpeg_compression=False):
    """data_frames_root doit contenir train/, val/, test/ (chacun avec real/ fake/).
    frames_per_video ne s'applique qu'au train set (val/test gardent toutes
    leurs frames pour une évaluation stable et comparable d'un epoch à l'autre).
    jpeg_compression aussi train-only (val/test doivent rester "propres" pour
    une évaluation stable, cf. le grayscale/frames_per_video déjà en place)."""
    root = Path(data_frames_root)
    train_set = DeepfakeFrameDataset(root / "train", image_size=image_size, train=True,
                                      grayscale=grayscale, frames_per_video=frames_per_video,
                                      jpeg_compression=jpeg_compression)
    val_set = DeepfakeFrameDataset(root / "val", image_size=image_size, train=False, grayscale=grayscale)
    test_set = DeepfakeFrameDataset(root / "test", image_size=image_size, train=False, grayscale=grayscale)
    return train_set, val_set, test_set
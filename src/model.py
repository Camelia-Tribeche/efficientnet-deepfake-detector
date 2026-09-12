"""
model.py
--------
Deux architectures :
  - EfficientNet-B0 pré-entraîné (ImageNet) + tête de classification binaire
    -> modèle principal du CDC, inspiré de la Fig. 3 de l'article
       (EfficientNet encoder -> AvgPool+Dropout -> FullyConnected+Sigmoid).
  - ResNet18 pré-entraîné, même tête -> baseline de comparaison (Objectif
    spécifique n°7 du CDC).

Les deux exposent la même interface : forward(x) -> logit unique par image
(on applique le sigmoid dans la loss via BCEWithLogitsLoss, pas dans le
modèle, pour plus de stabilité numérique).
"""

import torch
import torch.nn as nn
from torchvision import models


class ClassificationHead(nn.Module):
    """AvgPool (déjà fait par le backbone) -> Dropout -> Linear -> logit."""

    def __init__(self, in_features, dropout=0.4):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(in_features, 1)

    def forward(self, x):
        x = self.dropout(x)
        return self.fc(x).squeeze(1)


class ProgressiveBackboneMixin:
    """
    Ajoute la notion de "blocs" au backbone pour permettre un dégel
    progressif (gradual unfreezing) : on gèle tout au départ (comme
    --freeze_backbone), puis on dégèle les blocs un par un en partant de
    la fin (les couches les plus profondes/spécifiques) vers le début
    (les couches les plus génériques ImageNet), au fil des epochs.

    Rationale (cf. diagnostic overfitting) : un fine-tuning complet
    immédiat mémorise les vidéos d'entraînement en 2-3 epochs (trop de
    capacité libérée d'un coup). Un backbone entièrement gelé sous-apprend
    (Run 2). Le dégel progressif est le compromis entre les deux.
    """

    def get_backbone_blocks(self):
        raise NotImplementedError

    def freeze_all_backbone(self):
        for p in self.backbone.parameters():
            p.requires_grad = False

    def unfreeze_all_backbone(self):
        for p in self.backbone.parameters():
            p.requires_grad = True

    def unfreeze_last_n_blocks(self, n: int):
        """n=0 -> tête seule (équivalent freeze_backbone=True).
        n=len(blocks) -> backbone entièrement dégelé (comportement d'origine)."""
        blocks = self.get_backbone_blocks()
        n = max(0, min(n, len(blocks)))
        self.freeze_all_backbone()
        for block in blocks[len(blocks) - n:]:
            for p in block.parameters():
                p.requires_grad = True
        return n

    def num_backbone_blocks(self):
        return len(self.get_backbone_blocks())


class EfficientNetB0Classifier(nn.Module, ProgressiveBackboneMixin):
    def __init__(self, pretrained=True, dropout=0.4, freeze_backbone=False):
        super().__init__()
        weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = models.efficientnet_b0(weights=weights)

        in_features = backbone.classifier[1].in_features  # 1280
        backbone.classifier = nn.Identity()  # on retire la tête ImageNet

        self.backbone = backbone
        self.head = ClassificationHead(in_features, dropout=dropout)

        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False

    def get_backbone_blocks(self):
        # backbone.features est un Sequential de 9 stages MBConv (du plus
        # générique au plus spécifique) ; c'est notre granularité de dégel.
        return list(self.backbone.features.children())

    def forward(self, x):
        feats = self.backbone(x)  # (B, 1280) après le pooling interne
        return self.head(feats)


class ResNet18Classifier(nn.Module, ProgressiveBackboneMixin):
    """Baseline CNN classique demandé par le CDC (Objectif spécifique n°7)."""

    def __init__(self, pretrained=True, dropout=0.4, freeze_backbone=False):
        super().__init__()
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = models.resnet18(weights=weights)

        in_features = backbone.fc.in_features  # 512
        backbone.fc = nn.Identity()

        self.backbone = backbone
        self.head = ClassificationHead(in_features, dropout=dropout)

        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False

    def get_backbone_blocks(self):
        # Stem (conv1+bn1) puis les 4 stages résiduels -> 5 blocs de dégel.
        stem = nn.ModuleList([self.backbone.conv1, self.backbone.bn1])
        return [stem, self.backbone.layer1, self.backbone.layer2,
                self.backbone.layer3, self.backbone.layer4]

    def forward(self, x):
        feats = self.backbone(x)
        return self.head(feats)


def build_model(name: str, pretrained=True, dropout=0.4, freeze_backbone=False):
    name = name.lower()
    if name in ("efficientnet_b0", "efficientnet-b0", "b0"):
        return EfficientNetB0Classifier(pretrained, dropout, freeze_backbone)
    elif name in ("resnet18", "resnet-18"):
        return ResNet18Classifier(pretrained, dropout, freeze_backbone)
    else:
        raise ValueError(f"Modèle inconnu: {name}. Choix: efficientnet_b0, resnet18")


if __name__ == "__main__":
    # petit test de forme
    for name in ("efficientnet_b0", "resnet18"):
        m = build_model(name, pretrained=False)
        x = torch.randn(2, 3, 224, 224)
        out = m(x)
        n_params = sum(p.numel() for p in m.parameters())
        print(f"{name}: output shape={out.shape}, params={n_params:,}")
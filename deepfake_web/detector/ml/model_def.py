"""
model_def.py
-------------
Copie fonctionnelle (inference uniquement, pas d'entraînement) des
architectures utilisées côté entraînement (model.py du projet
efficientnet-deepfake-detector). Les noms d'attributs (self.backbone,
self.head) sont volontairement identiques, pour que load_state_dict()
fonctionne directement sur les checkpoints produits par train.py, sans
aucune conversion.
"""
import torch.nn as nn
from torchvision import models


class ClassificationHead(nn.Module):
    def __init__(self, in_features, dropout=0.4):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(in_features, 1)

    def forward(self, x):
        x = self.dropout(x)
        return self.fc(x).squeeze(1)


class EfficientNetB0Classifier(nn.Module):
    def __init__(self, pretrained=False, dropout=0.4):
        super().__init__()
        weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = models.efficientnet_b0(weights=weights)
        in_features = backbone.classifier[1].in_features
        backbone.classifier = nn.Identity()
        self.backbone = backbone
        self.head = ClassificationHead(in_features, dropout=dropout)

    def forward(self, x):
        feats = self.backbone(x)
        return self.head(feats)


class ResNet18Classifier(nn.Module):
    def __init__(self, pretrained=False, dropout=0.4):
        super().__init__()
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = models.resnet18(weights=weights)
        in_features = backbone.fc.in_features
        backbone.fc = nn.Identity()
        self.backbone = backbone
        self.head = ClassificationHead(in_features, dropout=dropout)

    def forward(self, x):
        feats = self.backbone(x)
        return self.head(feats)


def build_model(name: str, pretrained=False, dropout=0.4):
    name = name.lower()
    if name in ("efficientnet_b0", "efficientnet-b0", "b0"):
        return EfficientNetB0Classifier(pretrained, dropout)
    elif name in ("resnet18", "resnet-18"):
        return ResNet18Classifier(pretrained, dropout)
    else:
        raise ValueError(f"Modèle inconnu: {name}. Choix: efficientnet_b0, resnet18")

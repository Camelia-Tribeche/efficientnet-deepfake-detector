# 🔍 Détection de Deepfakes — Transfer Learning avec EfficientNet-B0 et ResNet18

Système complet de détection de vidéos deepfake, du pipeline d'entraînement jusqu'à une interface web fonctionnelle en production locale. Le projet combine deux datasets de référence (FaceForensics++ et Celeb-DF v2), deux architectures (EfficientNet-B0, ResNet18), et une méthodologie rigoureuse de diagnostic et de correction de l'overfitting.

---

## 📋 Table des matières

- [Aperçu du projet](#-aperçu-du-projet)
- [Résultats clés](#-résultats-clés)
- [Architecture du dépôt](#-architecture-du-dépôt)
- [Datasets utilisés](#-datasets-utilisés)
- [Méthodologie](#-méthodologie)
- [Interface web](#-interface-web)
- [Installation et utilisation](#-installation-et-utilisation)
- [Résultats détaillés](#-résultats-détaillés)
- [Limites connues](#-limites-connues)
- [Stack technique](#-stack-technique)
- [Références](#-références)
- [Licence](#-licence)

---

## 🎯 Aperçu du projet

Ce projet répond à un problème simple à énoncer mais difficile à résoudre proprement : **étant donné une vidéo contenant un visage, a-t-elle été manipulée par une technique de deepfake ?**

L'approche retenue est le **transfer learning** : partir de réseaux de neurones convolutifs pré-entraînés sur ImageNet (EfficientNet-B0, ResNet18), puis les affiner spécifiquement sur la détection de deepfakes via un **dégel progressif du backbone**, après avoir diagnostiqué et corrigé plusieurs sources d'overfitting rencontrées au fil du projet.

Le projet ne s'arrête pas à l'entraînement : il inclut aussi une **interface web complète** (Django + HTML/CSS/JS) permettant d'uploader une vidéo et d'obtenir un verdict en français, anglais ou arabe, avec les modèles réellement entraînés intégrés.

---

## 🏆 Résultats clés

| Configuration | Dataset d'entraînement | AUC-ROC (intra-dataset) | AUC-ROC (cross-dataset) |
|---|---|---|---|
| EfficientNet-B0 (v4) | FaceForensics++ seul | 0.960 | 0.699 |
| ResNet18 (v4) | FaceForensics++ seul | 0.959 | — |
| EfficientNet-B0 (multi-dataset) | FaceForensics++ + DFDC | 0.960 | **0.855** |
| ResNet18 (multi-dataset) | FaceForensics++ + DFDC | 0.947 | — |
| **Ensemble à 2 modèles (v4)** | FaceForensics++ seul | **0.967** | non testé |
| **Ensemble à 3 modèles** | FaceForensics++ + DFDC | 0.9667 | non re-testé (composants validés séparément) |
| EfficientNet-B0 (Celeb-DF) | Celeb-DF v2 | 0.99+ (5-fold CV) | — |
| ResNet18 (Celeb-DF) | Celeb-DF v2 | 0.99+ (5-fold CV) | — |

**Deux résultats à retenir en particulier :**
- L'**enrichissement multi-dataset** (ajout de 4 000 images DFDC à l'entraînement, sur ~100 000 frames) améliore la généralisation cross-dataset de **+15,6 points d'AUC-ROC**, sans coût sur la performance intra-dataset.
- La correction de la **fuite d'identité** dans le split FaceForensics++ (une même personne apparaissant en real et en fake dans des splits différents) a fait passer le taux de fuite de **49,98 % à 0 %**.

---

## 🗂 Architecture du dépôt

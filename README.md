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
| EfficientNet-B0 (Celeb-DF, split corrigé, seuil optimisé) | Celeb-DF v2 | 0.9931 | — |
| ResNet18 (Celeb-DF, split corrigé, seuil optimisé) | Celeb-DF v2 | 0.9968 | — |

**Deux résultats à retenir en particulier :**
- L'**enrichissement multi-dataset** (ajout de 4 000 images DFDC à l'entraînement, sur ~100 000 frames) améliore la généralisation cross-dataset de **+15,6 points d'AUC-ROC**, sans coût sur la performance intra-dataset.
- La correction de la **fuite d'identité** dans le split FaceForensics++ (une même personne apparaissant en real et en fake dans des splits différents) a fait passer le taux de fuite de **49,98 % à 0 %**.

---

## 🗂 Architecture du dépôt
├── notebooks/                    # Notebooks d'exécution des pipelines
│   ├── faceforeinsics++_pipeline.ipynb  # Pipeline complet FaceForensics++ (Kaggle)
│   └── celebdf_pipeline.ipynb           # Pipeline complet Celeb-DF v2 (Kaggle)
|
├── src/
│   ├── FaceForensics++/           # Pipeline d'entraînement (FaceForensics++)
│   │   ├── extract_frames.py           # Extraction de visages (MTCNN) depuis les vidéos brutes
│   │   ├── prepare_data.py             # Construction du manifest et split train/val/test (niveau vidéo)
│   │   ├── redistribute_frames.py      # Split identity-aware (union-find, corrige la fuite d'identité)
│   │   ├── backfill_progress.py        # Reconstruction du fichier de reprise d'extraction
│   │   ├── dataset.py                  # Chargement des données + augmentation (rotation, bruit, JPEG...)
│   │   ├── model.py                    # Architectures EfficientNet-B0 / ResNet18 + dégel progressif
│   │   ├── train.py                    # Boucle d'entraînement complète
│   │   ├── evaluate.py                 # Évaluation sur test set (métriques, matrice de confusion, ROC)
│   │   ├── cross_validate.py           # Validation croisée au niveau vidéo (k-fold)
│   │   ├── threshold_tuning.py         # Optimisation du seuil de décision (mesuré sur val, appliqué sur test)
│   │   ├── compare_aggregation.py      # Comparaison moyenne/médiane/vote/top-K pour l'agrégation vidéo
│   │   ├── cross_dataset_eval.py       # Évaluation de généralisation sur un dataset externe
│   │   ├── merge_external_dataset.py   # Enrichissement multi-dataset (fusion FF++ + DFDC)
│   │   ├── ensemble_evaluate.py        # Ensembling générique à N modèles
│   │   └── predict_video.py            # Inférence sur une vidéo réelle hors dataset
│   │
│   └── CelebDfV2/                 # Pipeline d'entraînement (Celeb-DF v2)
│       ├── extract_frames_celebdfv2.py    # Extraction de visages (MTCNN) depuis les vidéos brutes
│       ├── prepare_data_celebdfv2.py      # Construction du manifest
│       ├── redistribute_frames_celebdf.py # Re-répartition identity-aware train/val/test
│       ├── backfill_progress_celebdfv2.py # Reconstruction du fichier de reprise d'extraction
│       ├── dataset.py                     # Chargement des données + augmentation
│       ├── model.py                       # Architectures EfficientNet-B0 / ResNet18 + dégel progressif
│       ├── train.py                       # Boucle d'entraînement (split simple train/val/test)
│       ├── train_cv.py                    # Validation croisée au niveau vidéo (k-fold)
│       ├── train_single_fold.py           # Entraînement d'un seul fold, en isolation
│       ├── merge_cv_summary.py            # Fusion des résultats de folds entraînés séparément
│       ├── reconstruct_fold_results.py    # Reconstruction des résultats d'un fold 
│       ├── evaluate.py                    # Évaluation sur test set (métriques, matrice de confusion, ROC)
│       ├── evaluate_full.py               # Sweep de seuil sur val + évaluation finale sur test, en un run
│       └── threshold_tuning.py            # Optimisation du seuil de décision (mesuré sur val, appliqué sur test)
│
├── deepfake_web/                 # Interface web de démonstration
│   ├── config/                     # Configuration Django (settings, urls, .env)
│   ├── detector/
│   │   ├── ml/
│   │   │   ├── model_def.py          # Architectures (inférence seule)
│   │   │   └── inference.py          # Chargement des modèles + extraction/prédiction/agrégation
│   │   ├── models.py                # Historique des analyses (base de données)
│   │   ├── views.py                 # Points d'entrée HTTP (analyse, historique, statut)
│   │   ├── templates/detector/       # Page HTML unique
│   │   └── static/detector/          # CSS, JavaScript (i18n FR/EN/AR, logique interactive)
│   ├── models/                     # Checkpoints entraînés (.pt)
│   ├── requirements.txt
│   ├── .env.example
│   └── README.md                   # Instructions détaillées de l'interface web
│
├── requirements.txt               # Dépendances du pipeline d'entraînement
└── README.md                      # Ce fichier


---

## 📊 Datasets utilisés

| Dataset | Rôle | Volume utilisé |
|---|---|---|
| **FaceForensics++ (C23)** | Dataset principal | 5 000 vidéos (1 000 réelles, 4 000 fake — Deepfakes, Face2Face, FaceSwap, NeuralTextures), ~120 000 frames extraites |
| **DFDC** (Deepfake Detection Challenge) | Enrichissement multi-dataset | 4 000 images ajoutées au train/val (2 000 real + 2 000 fake) |
| **Celeb-DF v2** | Dataset secondaire indépendant | 890 vidéos réelles + 5 639 vidéos fake, ~82 600 frames extraites |

Tous les visages sont détectés et recadrés avec **MTCNN** (marge de 20 % autour du visage détecté), redimensionnés en 224×224.
| **FaceForensics++ (C23)** | Lien du dataset apres extraction des visages: https://www.kaggle.com/datasets/tribechecamelia/data-frames-ff-c23-identity-aware
| **Celeb-DF v2** |Lien du dataset apres extraction des visages: https://www.kaggle.com/datasets/aichiafaf/celebdf-frames-clean-split
---


## 🔬 Méthodologie

### 1. Diagnostic de l'overfitting

Le premier obstacle du projet a été un **overfitting sévère et rapide** : dès les premiers runs, le val_loss atteignait son minimum en 1 à 3 epochs avant de diverger fortement (jusqu'à ×2,9 le meilleur point). Plusieurs pistes classiques (dropout élevé, weight decay renforcé, learning rate réduit) n'ont eu qu'un effet limité.

### 2. Dégel progressif du backbone

La correction déterminante a été de **geler le backbone en début d'entraînement** (seule la tête de classification apprend), puis de **dégeler un bloc supplémentaire toutes les quelques epochs**, jusqu'à un plafond (4 blocs sur 9 pour EfficientNet-B0). Combiné à un **learning rate discriminatif** (backbone à ×0,1 du LR de la tête) et à un **batching video-aware** (deux frames de la même vidéo ne se retrouvent jamais dans le même batch), le ratio val_loss (à l'arrêt / au meilleur point) est passé de ×2,9 à **×1,013**.

### 3. Split identity-aware

Une fuite d'identité a été identifiée et corrigée **sur les deux datasets**, avec des causes et des corrections différentes :

- **FaceForensics++** nomme ses vidéos fake `<source>_<cible>.mp4`. Un split naïf peut placer la vraie vidéo d'une personne dans un split différent de la fake qui réutilise son visage — une fuite mesurée à **49,98 %** des vidéos fake. Un algorithme **union-find** regroupe toutes les vidéos liées à une même identité dans un seul split, ramenant la fuite à **0 %** tout en conservant les proportions 80/10/10 exactes par méthode.

- **Celeb-DF v2** : la cause était différente — l'abandon du split officiel du dataset (`--no_official_test_split`, utilisé initialement pour obtenir un 80/10/10 exact) au profit d'un split aléatoire au niveau vidéo, sans regroupement par célébrité. Une même personne pouvait donc apparaître à la fois en train (réel ou fake) et en test. La correction consiste à reconstruire un split respectant le regroupement par identité de célébrité, analogue dans son principe au correctif appliqué sur FF++ mais adapté à la structure du dataset (pas de convention source/cible, une seule méthode de génération).

**Conséquence méthodologique importante** : les runs Celeb-DF entraînés et évalués *avant* cette correction (y compris ceux utilisant une validation croisée à 5 folds) ne sont plus considérés comme valides et ne sont pas retenus dans les résultats finaux. Les résultats Celeb-DF rapportés dans ce README sont exclusivement ceux obtenus **après** correction du split.

### 4. Enrichissement multi-dataset

Ajout de 4 000 images DFDC (dataset indépendant) au train/val — jamais au test, qui reste 100 % FaceForensics++ pour rester comparable à tous les runs précédents. Résultat : **+15,6 points d'AUC-ROC en généralisation cross-dataset**, sans perte sur la tâche d'origine.

### 5. Optimisation du seuil de décision

Le seuil par défaut (0,5) n'est pas nécessairement optimal. Un balayage de 81 seuils sur le jeu de validation (jamais sur le test, pour éviter toute fuite méthodologique) a identifié un seuil de **0,37** comme optimal pour le modèle multi-dataset, améliorant l'accuracy finale de 86,2 % à 88,4 %.

### 6. Ensembling

La moyenne des probabilités de plusieurs modèles (EfficientNet-B0 + ResNet18, puis +EfficientNet-B0 en niveaux de gris) devance systématiquement chaque modèle pris individuellement — meilleur résultat du projet à 0,967 d'AUC-ROC.

### 7. Pistes testées et rejetées (documentées pour transparence)

- **Pondération inversée de la loss (pos_weight)** : dégrade le recall sur la classe minoritaire (real) de 91 % à 50 % — rejeté.
- **Compression JPEG en augmentation, combinée à ce qui précède** : n'a pas amélioré le résultat combiné — le mode standard reste préférable.

---

## 🌐 Interface web

Une application Django complète (`deepfake_web/`) permet de tester les modèles entraînés :

- **Upload glisser-déposer** d'une vidéo, avec aperçu et gestion des formats non lisibles par le navigateur
- **Deux profils de détection sélectionnables** : FaceForensics++ (ensemble à 3 modèles) et Celeb-DF v2 (ensemble à 2 modèles)
- **Verdict avec niveau de confiance**, jauge visuelle, et graphique de probabilité par image analysée
- **Seuil de décision réglable en direct**, sans relancer l'analyse
- **Multilingue** : français, anglais, arabe (avec support RTL complet)
- **Historique des analyses** persistant en base de données
- **Export du rapport** au format JSON

Voir [`deepfake_web/README.md`](deepfake_web/README.md) pour les instructions d'installation complètes (y compris la configuration MySQL optionnelle).

---

## ⚙️ Installation et utilisation

### Prérequis

```bash
git clone <url-du-depot>
cd <nom-du-depot>
pip install -r requirements.txt
pip install facenet-pytorch==2.5.3   # version épinglée, requise
```

### Pipeline FaceForensics++ (notebook)

Le pipeline FaceForensics++ est exécuté via le notebook [`notebooks/faceforeinsics++_pipeline.ipynb`](notebooks/faceforeinsics++_pipeline.ipynb), conçu pour tourner sur Kaggle (GPU). Il regroupe dans un seul notebook les étapes équivalentes aux scripts CLI de `src/FaceForensics++/` : préparation du manifest, extraction des visages (MTCNN), correction du split identity-aware, entraînement (EfficientNet-B0 / ResNet18), enrichissement multi-dataset (DFDC), optimisation du seuil de décision, ensembling et évaluation finale sur test.

Ouvrir le notebook sur Kaggle, attacher les datasets d'entrée nécessaires, et exécuter les cellules dans l'ordre.

Les scripts individuels restent disponibles dans `src/FaceForensics++/` et peuvent aussi être exécutés en ligne de commande, par exemple :

```bash
python src/FaceForensics++/prepare_data.py --raw_data_dir /chemin/vers/FaceForensics++ --out manifest.csv
python src/FaceForensics++/extract_frames.py --manifest manifest.csv --dst data_frames --frame_stride 15 --max_frames_per_video 25
python src/FaceForensics++/redistribute_frames.py --data_frames_root data_frames --identity_aware

python src/FaceForensics++/train.py \
    --data_frames_root data_frames --model efficientnet_b0 \
    --video_aware_batches --gradual_unfreeze \
    --warmup_epochs 2 --unfreeze_every 3 --max_unfrozen_blocks 4 --backbone_lr_mult 0.1 \
    --label_smoothing 0.05 --lr 1e-4 --dropout 0.5 --weight_decay 1e-4 \
    --patience 20 --epochs 500 \
    --out outputs/effnet_b0.pt

python src/FaceForensics++/evaluate.py --data_frames_root data_frames --checkpoint outputs/effnet_b0.pt
python src/FaceForensics++/threshold_tuning.py --data_frames_root data_frames --checkpoint outputs/effnet_b0.pt
python src/FaceForensics++/predict_video.py --checkpoint outputs/effnet_b0.pt --video ma_video.mp4
```

### Pipeline Celeb-DF (notebook)

Le pipeline Celeb-DF est exécuté via le notebook [`notebooks/celebdf_pipeline.ipynb`](notebooks/celebdf_pipeline.ipynb), conçu pour tourner sur Kaggle (GPU). Il regroupe dans un seul notebook les étapes équivalentes aux scripts CLI de `src/CelebDfV2/` : préparation du manifest, extraction des visages (MTCNN), audit et correction de la fuite d'identité (split identity-aware), entraînement (EfficientNet-B0 / ResNet18), réglage du seuil de décision sur validation, puis évaluation finale sur test.

Les jeux de frames déjà extraits (post-correction du split) sont disponibles directement sur Kaggle pour éviter de refaire l'extraction :
👉 https://www.kaggle.com/datasets/aichiafaf/celebdf-frames-clean-split

Ouvrir le notebook sur Kaggle, attacher ce dataset en entrée, et exécuter les cellules dans l'ordre.

Les scripts individuels restent disponibles dans `src/CelebDfV2/` et peuvent aussi être exécutés en ligne de commande, par exemple :

```bash
# 1. Construire le manifest depuis Celeb-DF v2 brut (split naïf, corrigé à l'étape 3)
python src/CelebDfV2/prepare_data_celebdfv2.py \
    --root /chemin/vers/celeb-df-v2 \
    --n_real 10000 --n_fake 10000 \
    --val_frac 0.10 --test_frac 0.10 \
    --no_official_test_split \
    --seed 42 \
    --out manifest_celebdf_raw.csv

# 2. Extraire les visages (MTCNN)
python src/CelebDfV2/extract_frames_celebdfv2.py \
    --manifest manifest_celebdf_raw.csv \
    --dst data_frames_celebdf_raw \
    --frame_stride 30 --max_frames_per_video 15 --image_size 224 \
    --device auto

# 3. Corriger la fuite d'identité (union-find, split identity-aware)
python src/CelebDfV2/redistribute_frames_celebdf.py \
    --src data_frames_celebdf_raw --dst data_frames_celebdf_clean \
    --manifest_in manifest_celebdf_raw.csv --manifest_out manifest_celebdf_clean.csv \
    --val_frac 0.10 --test_frac 0.10 --seed 42

# 4. Entraîner un modèle
python src/CelebDfV2/train.py \
    --data_frames_root data_frames_celebdf_clean --model efficientnet_b0 \
    --video_aware_batches --gradual_unfreeze \
    --warmup_epochs 2 --unfreeze_every 3 --max_unfrozen_blocks 4 --backbone_lr_mult 0.1 \
    --label_smoothing 0.05 --lr 1e-4 --dropout 0.5 --weight_decay 1e-4 --batch_size 32 --seed 42 \
    --pos_weight_mode standard \
    --patience 20 --scheduler_patience 4 --epochs 500 \
    --out outputs/effnet_b0_celebdf.pt

# 5. Évaluer : balayage de seuil sur val (macro-F1), application unique sur test
python src/CelebDfV2/evaluate_full.py \
    --checkpoint outputs/effnet_b0_celebdf.pt \
    --data-root data_frames_celebdf_clean \
    --src-dir src/CelebDfV2 \
    --batch-size 32 \
    --criterion macro_f1 --min_precision_fake 0.0 \
    --t-min 0.10 --t-max 0.90 --t-step 0.01 \
    --output-json outputs/effnet_b0_celebdf_eval.json
```

### Interface web

```bash
cd deepfake_web
python -m venv venv && source venv/bin/activate    # Windows : venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env      # puis éditer .env (clé secrète Django)
python manage.py migrate
python manage.py runserver
```

Ouvrir **http://127.0.0.1:8000/** — les checkpoints déjà présents dans `deepfake_web/models/` sont détectés automatiquement.

## 📈 Résultats détaillés

### FaceForensics++ — comparaison des configurations (v4, test 500 vidéos)

| Modèle | Accuracy | Precision | Recall | F1 | AUC-ROC |
|---|---|---|---|---|---|
| EfficientNet-B0 (RGB) | 86.8% | 96.9% | 86.3% | 91.3% | 0.960 |
| ResNet18 (RGB) | 88.6% | 97.5% | 88.0% | 92.5% | 0.959 |
| EfficientNet-B0 (gris) | 89.8% | 98.1% | 89.0% | 93.3% | 0.958 |
| **Ensemble (EfficientNet + ResNet)** | **90.0%** | **98.6%** | 88.75% | **93.4%** | **0.967** |

### Généralisation cross-dataset (test sur DFDC, 400 images externes)

| Modèle | Accuracy | AUC-ROC | Precision | Recall |
|---|---|---|---|---|
| EfficientNet-B0 (FF++ seul) | 64.0% | 0.699 | 63.7% | 65.0% |
| **EfficientNet-B0 (multi-dataset)** | **78.5%** | **0.855** | **93.2%** | 61.5% |

### Celeb-DF v2 (split identity-aware, sans validation croisée)

**Note :** les runs finaux sur Celeb-DF n'utilisent pas de validation croisée, par manque de temps de calcul disponible à ce stade du projet (cf. Limites connues). Chaque résultat provient d'un split simple train/val/test (858 vidéos de validation, 844 vidéos de test), avec `pos_weight_mode=standard` et un seuil de décision balayé puis optimisé sur validation uniquement (maximisation du macro-F1), appliqué une seule fois sur test.

| Configuration | Accuracy (test) | Balanced accuracy | Macro F1 (test) | Recall Fake | Recall Real | AUC-ROC (test) | Seuil retenu |
|---|---|---|---|---|---|---|---|
| EfficientNet-B0 (RGB) | 96.92% | 90.29% | 0.9326 | 99.59% | 80.99% | 0.9931 | 0.12 |
| **ResNet18 (RGB)** | **97.99%** | **97.10%** | **0.9600** | 98.34% | **95.87%** | **0.9968** | 0.13 |
| EfficientNet-B0 (niveaux de gris) | 94.67% | 84.16% | 0.8791 | 98.89% | 69.42% | 0.9730 | 0.16 |
| ResNet18 (niveaux de gris) | 95.14% | 94.41% | 0.9088 | 95.44% | 93.39% | 0.9868 | 0.15 |

ResNet18 en RGB obtient le meilleur résultat toutes métriques confondues, avec l'équilibre le plus favorable entre faux négatifs (12/723 vidéos fake, 1,66 %) et faux positifs (5/121 vidéos réelles, 4,13 %). Le passage en niveaux de gris dégrade les deux architectures, mais nettement plus fortement EfficientNet-B0 (recall real : 80,99 % → 69,42 %) que ResNet18 (95,87 % → 93,39 %).

---

## ⚠️ Limites connues

- La sélection du nombre de frames par vidéo (16/32/48) n'a pas été explorée par manque de temps de calcul disponible.
- La généralisation cross-dataset de l'ensemble à 3 modèles (base multi-dataset) n'a pas été re-testée spécifiquement — seuls ses composants individuels l'ont été.
- Le test de généralisation cross-dataset partage un léger recouvrement méthodologique avec les données d'enrichissement (biais discuté et quantifié dans le rapport complet du projet).
- Les résultats finaux sur Celeb-DF (post-correction du split) reposent sur un **split unique, sans validation croisée**, contrairement aux comparaisons RGB/niveaux de gris menées plus tôt sur le même dataset avant la découverte de la fuite — une réplication multi-seed ou en k-fold reste à faire pour confirmer la robustesse statistique de ces chiffres.
- L'interface web est configurée pour un usage local/démonstration (`DEBUG=True`, protection CSRF désactivée sur l'endpoint d'analyse) — à durcir avant toute mise en production publique.

---

## 🛠 Stack technique

**Entraînement** : Python, PyTorch, torchvision, facenet-pytorch (MTCNN), OpenCV, scikit-learn, NumPy, Matplotlib

**Interface web** : Django, HTML5, CSS3, JavaScript (vanilla, sans framework), SQLite/MySQL

---

## 📚 Références

- Rössler, A. et al. (2019). *FaceForensics++: Learning to Detect Manipulated Facial Images*. ICCV 2019.
- Dolhansky, B. et al. (2020). *The DeepFake Detection Challenge (DFDC) Dataset*.
- Li, Y. et al. (2020). *Celeb-DF: A Large-scale Challenging Dataset for DeepFake Forensics*. CVPR 2020.
- Tan, M. & Le, Q. (2019). *EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks*. ICML 2019.
- He, K. et al. (2016). *Deep Residual Learning for Image Recognition* (ResNet). CVPR 2016.

---

## 📄 Licence

Projet académique — usage éducatif et de recherche. Les datasets FaceForensics++, DFDC et Celeb-DF v2 sont soumis à leurs propres conditions d'utilisation respectives et nécessitent une autorisation d'accès auprès de leurs auteurs.
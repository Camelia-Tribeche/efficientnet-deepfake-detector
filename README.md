# Détection des Deepfakes VIDÉO par EfficientNet-B0

Pipeline calqué sur l'article *"EfficientNets for DeepFake Detection:
Comparison of Pretrained Models"* (Pokroy & Egorov, IEEE ElConRus 2021) :
extraction de frames → détection/crop de visage → classification frame par
frame avec EfficientNet-B0 → moyenne des probabilités = prédiction vidéo.
Comparé à un baseline ResNet18 (Objectif spécifique n°7 du CDC).

Dataset : **FaceForensics++ (C23)** sur Kaggle
(https://www.kaggle.com/datasets/xdxd003/ff-c23) — vidéos réelles (YouTube)
+ vidéos manipulées (Deepfakes, Face2Face, FaceSwap, NeuralTextures).

## Structure

```
deepfake_project/
├── manifest.csv           # liste des vidéos sélectionnées + split train/val/test (généré)
├── data_frames/            # frames/visages extraits, organisés train/val/test/real|fake (généré)
├── src/
│   ├── prepare_data.py     # scanne FF++, choisit N vidéos/méthode, split PAR VIDÉO
│   ├── extract_frames.py   # extrait les frames + crop visage (MTCNN)
│   ├── dataset.py          # Dataset PyTorch + augmentations
│   ├── model.py             # EfficientNet-B0 et ResNet18 (transfer learning)
│   ├── train.py             # entraînement (même script pour les 2 modèles)
│   └── evaluate.py          # métriques frame-level ET video-level + comparaison
├── outputs/                  # modèles .pt, courbes, matrices de confusion
└── requirements.txt
```

## Pourquoi le split se fait par vidéo et pas par frame

Deux frames de la même vidéo se ressemblent énormément. Si on les répartit
au hasard entre train et test, le modèle "triche" (il a presque vu la vidéo
de test pendant l'entraînement) et l'accuracy est artificiellement gonflée.
`prepare_data.py` décide donc du split **avant** l'extraction, vidéo par
vidéo — toutes les frames d'une vidéo donnée vont dans le même split.

## Étapes, dans l'ordre

### 0. Installer les dépendances (Colab, GPU activé : Runtime > Change runtime type > GPU)

```bash
pip install -r requirements.txt
```

### 1. Télécharger FaceForensics++ (C23) depuis Kaggle

```bash
pip install kaggle -q
# uploader kaggle.json (Kaggle > Account > Create New API Token)
mkdir -p ~/.kaggle && cp kaggle.json ~/.kaggle/ && chmod 600 ~/.kaggle/kaggle.json
kaggle datasets download -d xdxd003/ff-c23 -p /content/ff_c23 --unzip
```

> Après le unzip, faites `!find /content/ff_c23 -maxdepth 4 -type d` pour
> vérifier l'arborescence exacte (elle peut légèrement varier selon la
> version du mirroir Kaggle) et ajuster `--root` en conséquence dans l'étape 2.

### 2. Choisir les vidéos et créer le split train/val/test

```bash
cd src
python prepare_data.py --root /content/ff_c23 \
    --n_real 200 --n_fake_per_method 50 \
    --out ../manifest.csv
```

Avec ces valeurs : 200 vidéos réelles + 200 vidéos fake (50 x 4 méthodes)
= 400 vidéos. Montez `--n_real` / `--n_fake_per_method` une fois que le
pipeline tourne pour de vrai.

### 3. Extraire les frames + recadrer les visages

```bash
python extract_frames.py --manifest ../manifest.csv --dst ../data_frames \
    --frame_stride 30 --max_frames_per_video 15 --image_size 224
```

`--frame_stride 30` = 1 frame gardée toutes les 30 (comme dans l'article).
`--max_frames_per_video 15` limite le volume (400 vidéos x 15 frames =
6000 images max, gérable sur Colab).

### 4. Entraîner EfficientNet-B0

```bash
python train.py --data_frames_root ../data_frames --model efficientnet_b0 \
    --epochs 15 --batch_size 32 --lr 1e-4 --out ../outputs/effnet_b0.pt
```

### 5. Entraîner le baseline ResNet18

```bash
python train.py --data_frames_root ../data_frames --model resnet18 \
    --epochs 15 --batch_size 32 --lr 1e-4 --out ../outputs/resnet18.pt
```

### 6. Évaluer et comparer (frame-level ET video-level)

```bash
python evaluate.py --data_frames_root ../data_frames \
    --checkpoint ../outputs/effnet_b0.pt \
    --checkpoint2 ../outputs/resnet18.pt \
    --out_dir ../outputs
```

Génère `confusion_matrix_efficientnet_b0.png`, `confusion_matrix_resnet18.png`
(au niveau vidéo, la métrique qui compte), `roc_comparison.png`, et un
tableau récapitulatif Accuracy/Precision/Recall/F1/AUC-ROC.

## Notes pratiques

- Commencez petit pour valider que tout tourne : `--n_real 20
  --n_fake_per_method 5`, `--max_frames_per_video 5`, `--epochs 3`. Une fois
  que ça passe sans erreur, remontez les volumes.
- Les vidéos FF++ sont assez lourdes (plusieurs Go pour le dataset complet) ;
  téléchargez sur l'espace disque Colab (`/content`), pas sur Drive, pour
  la vitesse.
- `train.py` fait de l'early stopping sur `val_loss` et ne garde que le
  meilleur modèle — pas besoin de surveiller manuellement.

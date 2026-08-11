# EfficientNet-B0 Deepfake Image Detector

A deep learning system for detecting manipulated (deepfake) facial images using **EfficientNet-B0** and **Transfer Learning**.

## 📌 Overview

The rapid development of artificial intelligence has made it possible to generate highly realistic manipulated facial images. Such images can potentially be used for misinformation, identity impersonation, fraud, and other malicious purposes.

This project aims to develop an automated system capable of distinguishing between **authentic** and **manipulated** facial images.

The main detection model is based on **EfficientNet-B0**, using a pretrained model and transfer learning.

## 🎯 Objectives

The project focuses on:

* Studying image deepfake generation techniques.
* Understanding the EfficientNet-B0 architecture.
* Preparing and preprocessing deepfake datasets.
* Implementing an EfficientNet-B0-based classifier.
* Applying transfer learning and fine-tuning.
* Evaluating the model's performance.
* Comparing EfficientNet-B0 with a classical CNN baseline.

## 🧠 Model

The main model used in this project is:

**EfficientNet-B0 + Transfer Learning**

A pretrained EfficientNet-B0 model is adapted for binary classification:

```text
Input Image
     ↓
Preprocessing
     ↓
EfficientNet-B0
     ↓
Classification Layer
     ↓
Authentic / Deepfake
```

The final classification layer will be adapted to perform binary classification.

## 📂 Datasets

The project will use:

* **FaceForensics++**
* **Celeb-DF-v2**

The datasets are not included in this repository.

Expected dataset organization:

```text
data/
├── raw/
│   ├── faceforensics/
│   └── celebdf/
│
└── processed/
```

## 🛠️ Technologies

* Python
* PyTorch
* torchvision
* OpenCV
* Scikit-learn
* Google Colab / NVIDIA GPU

## 📁 Project Structure

```text
efficientnet-deepfake-detector/
│
├── data/
├── notebooks/
├── src/
│   ├── data/
│   ├── models/
│   ├── training/
│   └── evaluation/
│
├── models/
├── results/
├── docs/
│
├── README.md
├── requirements.txt
└── .gitignore
```

## 🔬 Preprocessing

The image preprocessing pipeline will include:

* Image resizing
* Normalization
* Data augmentation

These steps will be applied before training the model.

## 🚀 Training

The training pipeline will consist of:

1. Loading the pretrained EfficientNet-B0 model.
2. Adapting the final classification layer.
3. Training the model on the prepared dataset.
4. Fine-tuning selected layers.
5. Evaluating the final model on the test set.

## 📊 Evaluation

The model will be evaluated using:

* Accuracy
* Precision
* Recall
* F1-score
* Confusion Matrix

## 🔎 Baseline Comparison

To evaluate the effectiveness of EfficientNet-B0, its performance will be compared with a classical CNN model.

Possible baseline models include:

* ResNet18
* MobileNetV2

The comparison will focus on the same evaluation metrics and test conditions.

## 📈 Results

Results will be added as the project progresses.

Planned outputs include:

* Training/validation curves
* Confusion matrix
* Classification metrics
* Model comparison
* Sample predictions

## 📚 Reference

The main reference paper for this project is:

**Pokroy, A. & Egorov, A. — "EfficientNets for DeepFake Detection: Comparison of Pretrained Models", IEEE ElConRus, 2021.**

## 👩‍💻 Authors

**Camelia Tribeche**
**Affaf Aichi**

## 📄 Project Context

This project is developed as part of an internship/stage focused on:

**"Détection des Deepfakes d'Images par EfficientNet-B0"**

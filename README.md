# WHO Handwashing Stage Classifier

A deep learning pipeline that classifies the **8 WHO-defined handwashing stages** from images using Convolutional Neural Networks (CNNs) and Transfer Learning with **MobileNetV2**.

---

## 📋 Project Overview

Proper hand hygiene is one of the most effective ways to prevent infection. The World Health Organization (WHO) defines a **standardised 8-stage handwashing technique**. This project builds an automated image classifier capable of identifying which stage a person is performing, which can be used in healthcare training, compliance monitoring, and infection control systems.

The pipeline covers the full machine learning workflow:
1. Dataset loading and verification
2. Label error detection and cleaning (using **Cleanlab**)
3. Image preprocessing and normalisation
4. Stratified train / validation / test splitting
5. Baseline CNN training (from scratch)
6. Improved model via **Transfer Learning** (MobileNetV2 pretrained on ImageNet)
7. Two-phase training: frozen backbone → selective fine-tuning
8. Model evaluation with classification report, confusion matrix, and learning curves
9. Inference on unseen test images

---

## 🗂️ Repository Structure

```
who-handwashing-stage-classifier/
│
├── who_handwashing_stage_classifier.ipynb   # Main notebook (full pipeline)
└── README.md                                # Project documentation
```

---

## 🧪 Dataset

The dataset was **collaboratively collected by students in the module**. Each student submitted their own images performing each of the 8 WHO handwashing stages, resulting in a diverse, real-world dataset with variation in lighting, hand size, skin tone, camera angle, and background.

The dataset is organised into **8 class folders**, one per WHO handwashing stage:

| Stage | Description |
|-------|-------------|
| Stage 1 | Palm to palm |
| Stage 2 | Right hand over left dorsum / vice versa |
| Stage 3 | Palm to palm with fingers interlaced |
| Stage 4 | Backs of fingers to opposing palms |
| Stage 5 | Rotational rubbing of thumb in palm |
| Stage 6 | Rotational rubbing of fingernails in palm |
| Stage 7 | Wrist rotation |
| Stage 8 | Drying with towel |

> **Note:** Images in unsupported formats (HEIC/HEIF) were automatically excluded during loading. Only JPG, JPEG, and PNG files were used.

> ⚠️ **The dataset is not included in this repository.** It is a private class dataset and cannot be redistributed. Update `DATASET_PATH` in the notebook (Section 2) to point to your local copy before running.

---

## 🧹 Label Error Handling

Label errors were detected and cleaned using a three-step approach:

1. **Manual visual inspection** — a stratified subset of suspicious samples was manually reviewed.
2. **Screening classifier** — a lightweight CNN was trained to produce out-of-sample predicted class probabilities.
3. **Cleanlab** — samples were ranked by self-confidence score; the **top 200 most suspicious samples** were removed.

Most flagged errors arose from visual ambiguity between adjacent stages, particularly **Stage 8** (towel drying), which was confused with earlier stages.

---

## ⚙️ Preprocessing

- All images resized to **150 × 150 × 3** pixels
- Pixel values normalised to **[0, 1]** (divided by 255)
- Class labels encoded as integers for compatibility with `sparse_categorical_crossentropy`

---

## 📊 Train / Validation / Test Split

| Split | Ratio |
|-------|-------|
| Training | 70% |
| Validation | 15% |
| Test | 15% |

**Stratified sampling** was used throughout to preserve class balance across all splits.

---

## 🏗️ Model Architecture

### Baseline CNN (from scratch)
A simple sequential CNN used as a performance reference:
- 3 × Conv2D layers (16 → 32 → 64 filters, ReLU)
- MaxPooling after each conv block
- GlobalAveragePooling2D
- Dense(64, ReLU) + Dropout(0.3)
- Dense(8, Softmax) output

**Baseline test accuracy: ~16%** — demonstrating clear underfitting.

---

### Improved Model — MobileNetV2 Transfer Learning

#### Architecture
- **Data augmentation layer**: random horizontal flip, rotation (±8°), zoom (±10%)
- **Preprocessing**: pixel rescaling to [0, 255] → MobileNetV2 `preprocess_input`
- **MobileNetV2 backbone** pretrained on ImageNet (`include_top=False`)
- GlobalAveragePooling2D → Dropout(0.4) → Dense(256, ReLU) → Dropout(0.3) → Dense(8, Softmax)

#### Two-Phase Training Strategy
| Phase | Description | Learning Rate |
|-------|-------------|---------------|
| Phase A | Frozen backbone, train classification head only | 3e-4 |
| Phase B | Selectively unfreeze last 40 backbone layers + fine-tune | 1e-5 |

#### Training Stabilisation
- `EarlyStopping` (patience=6, monitors `val_accuracy`)
- `ReduceLROnPlateau` (factor=0.3, patience=2, monitors `val_loss`)
- `ModelCheckpoint` — saves best model as `best_mnv2_150.keras`
- **Class weights** computed to handle minor class imbalance

---

## 📈 Results

| Model | Test Accuracy | Macro F1 |
|-------|--------------|----------|
| Baseline CNN | ~15.99% | ~0.07 |
| MobileNetV2 (Transfer Learning) | **~62.27%** | **~0.62** |

Key findings:
- The baseline CNN exhibited severe underfitting; predictions were biased toward a small subset of stages.
- MobileNetV2 achieved non-zero precision and recall across **all 8 stages**.
- Remaining misclassifications occurred primarily between **adjacent stages**, reflecting genuine visual similarity rather than model failure.
- Inference on 6 unseen test images yielded **6/6 correct predictions**, with most at high confidence (>0.9).

---

## 🚀 Getting Started

### Prerequisites
- Python **3.10**
- Conda (recommended) or a virtual environment

### Installation

```bash
conda create -n ddcv310 python=3.10
conda activate ddcv310

pip install tensorflow==2.13 \
            scikit-learn \
            pandas \
            matplotlib \
            pillow \
            cleanlab \
            numpy
```

### Running the Notebook

```bash
jupyter notebook who_handwashing_stage_classifier.ipynb
```

Update the `DATASET_PATH` variable in **Section 2** to point to your local dataset directory before running.

---

## 🛠️ Key Libraries

| Library | Purpose |
|---------|---------|
| `TensorFlow / Keras` | Model building, training, and inference |
| `MobileNetV2` (Keras Applications) | Pretrained backbone for transfer learning |
| `scikit-learn` | Train/val/test splitting, metrics, class weight computation |
| `Cleanlab` | Automated label error detection and ranking |
| `Pillow` | Image loading and resizing |
| `NumPy / Pandas` | Data manipulation |
| `Matplotlib` | Visualisation of samples, learning curves, and confusion matrices |

---

## 📌 Notes

- The notebook was developed in a **Conda environment (`ddcv310`)** running Python 3.10.
- Training was originally run on a GPU (NVIDIA T4 via Google Colab) for efficiency.
- The best model checkpoint (`best_mnv2_150.keras`) is saved locally during training and reloaded for evaluation and inference.

---

## 👤 Author

**Omar Eissa**  
Data-Driven AI Coursework — Assignment 2

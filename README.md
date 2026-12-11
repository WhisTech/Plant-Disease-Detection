# Plant Disease Detection

A deep learning plant leaf disease classification project built with PyTorch and `timm` using **EfficientNetV2-S** (`tf_efficientnetv2_s.in21k_ft_in1k`). The model classifies leaf images into **38 plant-and-disease classes** from the PlantVillage taxonomy and was iteratively fine-tuned on real-world field datasets (**PlantDoc** and **PlantWild**) to improve generalization beyond controlled laboratory backgrounds.

This repository organizes the original Google Colab experimental record ([notebooks/SMLD project (1).ipynb](notebooks/SMLD%20project%20(1).ipynb)) and final checkpoint ([models/plant_disease_efficientnetv2s_FINAL_realworld.pth](models/plant_disease_efficientnetv2s_FINAL_realworld.pth)) into a modular Python inference package and a Streamlit web application.

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Key Features](#key-features)
3. [How the System Works](#how-the-system-works)
4. [Model Architecture](#model-architecture)
5. [Transfer Learning and Fine-Tuning Methodology](#transfer-learning-and-fine-tuning-methodology)
6. [Dataset Information](#dataset-information)
7. [Data Preprocessing](#data-preprocessing)
8. [Training Configuration](#training-configuration)
9. [Evaluation Methodology and Actual Results](#evaluation-methodology-and-actual-results)
10. [Confusion Matrix and Visualizations](#confusion-matrix-and-visualizations)
11. [Repository Structure](#repository-structure)
12. [Installation Instructions](#installation-instructions)
13. [How to Run the Prediction Application](#how-to-run-the-prediction-application)
14. [How to Use the Trained Model](#how-to-use-the-trained-model)
15. [Model Checkpoint Information](#model-checkpoint-information)
16. [Limitations and Future Improvements](#limitations-and-future-improvements)
17. [Acknowledgements and References](#acknowledgements-and-references)

---

## Project Overview

Plant disease models trained solely on clean, single-leaf laboratory datasets such as PlantVillage often struggle when tested on natural field photographs containing complex backgrounds, varied lighting, and multiple leaves. In this project:

1. An **EfficientNetV2-S** backbone pretrained on ImageNet-21k / ImageNet-1k was trained on **PlantVillage** (54,304 images across 38 classes), achieving **99.52%** validation accuracy.
2. Zero-shot evaluation on **PlantDoc** (877 real-world images across compatible classes) revealed a severe domain gap (**15.17%** accuracy).
3. Multi-stage fine-tuning on real-world datasets (**PlantDoc** and **PlantWild**) improved real-world performance while preserving PlantVillage recognition capability.
4. Horizontal-flip **Test-Time Augmentation (TTA)** and confidence-tier thresholds were added for safer real-world inference.

---

## Key Features

- **38-Class Leaf Classification** covering 14 crop species and 26 disease conditions plus healthy leaves.
- **Real-World Domain Adaptation** fine-tuned on PlantDoc and PlantWild after initial PlantVillage training.
- **Horizontal-Flip Test-Time Augmentation (TTA)** averaging softmax probabilities of the original and horizontally flipped image.
- **Confidence Tiering** (`CONFIDENT`, `LIKELY - VERIFY`, `UNSURE - RETAKE IMAGE`) with top-3 predictions.
- **Modular Inference Codebase** (`src/`) separated from the preserved experimental Colab notebook (`notebooks/`).
- **Streamlit Prediction App** (`app/app.py`) supporting CPU and CUDA inference with graceful error handling.

---

## How the System Works

```text
User Leaf Image (JPG / PNG / WEBP)
        │
        ▼
RGB Conversion & Resize (384 × 384)
        │
        ▼
ImageNet Normalization (mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        │
        ├──► Forward Pass (Original Image) ──► Softmax ──┐
        │                                                ├──► Average Probabilities
        └──► Forward Pass (Horizontal Flip) ─► Softmax ──┘
                                                         │
                                                         ▼
                       Top-3 Predicted Classes + Confidence Score + Confidence Tier
```

---

## Model Architecture

- **Backbone:** `tf_efficientnetv2_s.in21k_ft_in1k` via `timm`
- **Pretraining Origin:** Pretrained on ImageNet-21k and fine-tuned on ImageNet-1k (`timm` pretrained weights during training; `pretrained=False` when loading local checkpoint weights for inference)
- **Classifier Head:** Linear layer mapping 1,280 features to **38 output logits** (`classifier.weight` shape `(38, 1280)`, `classifier.bias` shape `(38,)`)
- **Checkpoint State Dictionary:** 782 keys, 20,380,148 total tensor elements (`float32` weights/biases/running stats and `int64` batch tracking counters)
- **Inference Input Resolution:** `3 × 384 × 384` RGB tensor

---

## Transfer Learning and Fine-Tuning Methodology

The notebook documents four progressive training and adaptation stages:

1. **Stage 1 — PlantVillage Baseline Training (Notebook Cells 2–17):**
   - Loaded `tf_efficientnetv2_s.in21k_ft_in1k` with `pretrained=True` and `num_classes=38`.
   - Trained all layers for 3 epochs at `300 × 300` resolution with `AdamW` (`lr=1e-4`), `CosineAnnealingLR`, and FP16 mixed precision (`GradScaler` + `autocast`).
2. **Stage 2 — Zero-Shot Real-World Benchmark (Notebook Cells 18–26):**
   - Evaluated the PlantVillage-trained model directly on 877 compatible PlantDoc images to measure domain shift.
3. **Stage 3 — PlantDoc Fine-Tuning Iterations (Notebook Cells 27–31):**
   - Adapted the model on 639 PlantDoc training images (160 validation images) at `384 × 384` resolution:
     - First pass: 2 epochs with `lr=1e-5` and color/flip/rotation augmentations.
     - Second pass: up to 8 epochs with `lr=3e-6`, stronger augmentations (`RandomResizedCrop(384)`, `RandomVerticalFlip`, `ColorJitter`), and inverse-frequency class weights in `CrossEntropyLoss`.
4. **Stage 4 — Controlled PlantWild + PlantDoc Fine-Tuning (Notebook Cell 35):**
   - Combined **PlantWild** (2,534 train / 448 val) and **PlantDoc** (1,873 train / 469 val) into 4,407 real-world training images.
   - Froze early stem and blocks (`conv_stem`, `bn1`, `blocks.0`, `blocks.1`, `blocks.2`) to retain low-level visual representations.
   - Applied differential learning rates (`5e-6` for unfrozen backbone layers, `2e-5` for the classifier head), gradient clipping (`max_norm=1.0`), `CosineAnnealingLR(T_max=10)`, and early stopping (`patience=3`).

> **Note on Notebook Completeness:** Between Stage 3 (Cell 31) and Stage 4 (Cell 33–37), several Colab setup variables (such as downloading PlantWild, constructing `plantdoc_samples`, `CLASS_NAMES`, `SEED`, `DEVICE`, `test_f`, `keep`, `nm`, and `NEW`) were executed in earlier Colab cells not persisted in the exported `.ipynb`. The final model weights (`plant_disease_efficientnetv2s_FINAL_realworld.pth`) and its exact inference configuration (Cells 1, 38, and 39) are fully preserved.

---

## Dataset Information

| Dataset | Purpose in Project | Size / Split Observed in Notebook | Notes |
| --- | --- | --- | --- |
| **PlantVillage** (`geraldmc/plantvillage-full`, `v0.1.0`) | Base 38-class supervised training & validation | 54,304 total (43,443 train / 10,861 val with 80/20 split, `seed=42`) | Controlled lab backgrounds; Cell 40 evaluates 10,860 val images |
| **PlantDoc** (`pratikkayal/PlantDoc-Dataset`) | Real-world zero-shot evaluation & fine-tuning | 2,579 total images across 29 folders; 877 compatible images in Cell 23 zero-shot test; 799 train-folder compatible images in Cell 27; 1,873 train / 469 val in Cell 35 | Real-world field/web images with cluttered backgrounds |
| **PlantWild** (local `/content/PlantWild_compatible`) | Real-world multi-class fine-tuning | 2,982 images across 18 compatible disease classes (2,534 train / 448 val, 85/15 split) | Combined with PlantDoc in Cell 35 |

<details>
<summary>View all 38 supported PlantVillage classes (Notebook Cell 38)</summary>

1. `Apple___Apple_scab`
2. `Apple___Black_rot`
3. `Apple___Cedar_apple_rust`
4. `Apple___healthy`
5. `Blueberry___healthy`
6. `Cherry_(including_sour)___Powdery_mildew`
7. `Cherry_(including_sour)___healthy`
8. `Corn_(maize)___Cercospora_leaf_spot_Gray_leaf_spot`
9. `Corn_(maize)___Common_rust_`
10. `Corn_(maize)___Northern_Leaf_Blight`
11. `Corn_(maize)___healthy`
12. `Grape___Black_rot`
13. `Grape___Esca_(Black_Measles)`
14. `Grape___Leaf_blight_(Isariopsis_Leaf_Spot)`
15. `Grape___healthy`
16. `Orange___Haunglongbing_(Citrus_greening)`
17. `Peach___Bacterial_spot`
18. `Peach___healthy`
19. `Pepper,_bell___Bacterial_spot`
20. `Pepper,_bell___healthy`
21. `Potato___Early_blight`
22. `Potato___Late_blight`
23. `Potato___healthy`
24. `Raspberry___healthy`
25. `Soybean___healthy`
26. `Squash___Powdery_mildew`
27. `Strawberry___Leaf_scorch`
28. `Strawberry___healthy`
29. `Tomato___Bacterial_spot`
30. `Tomato___Early_blight`
31. `Tomato___Late_blight`
32. `Tomato___Leaf_Mold`
33. `Tomato___Septoria_leaf_spot`
34. `Tomato___Spider_mites_Two-spotted_spider_mite`
35. `Tomato___Target_Spot`
36. `Tomato___Tomato_Yellow_Leaf_Curl_Virus`
37. `Tomato___Tomato_mosaic_virus`
38. `Tomato___healthy`

</details>

---

## Data Preprocessing

### Final Real-World Inference Transform (Notebook Cells 35 & 39)

All inference in `src/preprocessing.py` matches the final real-world pipeline:

1. Convert image to **RGB** (`Image.convert("RGB")`).
2. Resize to **`384 × 384`** (`transforms.Resize((384, 384))`).
3. Convert to tensor scaled to `[0.0, 1.0]` (`transforms.ToTensor()`).
4. Normalize with ImageNet statistics:
   - `mean = [0.485, 0.456, 0.406]`
   - `std = [0.229, 0.224, 0.225]`

*(Note: During initial Stage 1 PlantVillage training in Cell 4, `timm.data.resolve_model_data_config` used `300 × 300` bicubic resize with `mean=(0.5, 0.5, 0.5)` and `std=(0.5, 0.5, 0.5)`. Stage 3, Stage 4, and the final real-world inference cell use `384 × 384` with standard ImageNet normalization.)*

---

## Training Configuration

| Parameter | Stage 1 (PlantVillage, Cell 7 & 12) | Stage 4 (PlantWild + PlantDoc, Cell 35) |
| --- | --- | --- |
| Input Size | `300 × 300` | `384 × 384` |
| Batch Size | `32` | `16` (train), `32` (val) |
| Epochs | `3` | `10` (`patience=3`) |
| Optimizer | `AdamW` (`lr=1e-4`, `weight_decay=1e-4`) | `AdamW` (backbone `lr=5e-6`, head `lr=2e-5`, `weight_decay=1e-4`) |
| Scheduler | `CosineAnnealingLR(T_max=3)` | `CosineAnnealingLR(T_max=10)` |
| Loss Function | `CrossEntropyLoss` | `CrossEntropyLoss` |
| Frozen Layers | None | `conv_stem`, `bn1`, `blocks.0`, `blocks.1`, `blocks.2` |
| Extra Regularization | FP16 mixed precision | Augmentations + gradient clipping (`max_norm=1.0`) |

---

## Evaluation Methodology and Actual Results

It is important to distinguish **controlled laboratory validation (PlantVillage)** from **real-world field evaluation (PlantDoc / PlantWild)**.

### 1. PlantVillage Validation Performance (Controlled Lab Dataset)

| Evaluation Run | Validation Samples | Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 |
| --- | --- | --- | --- | --- | --- | --- |
| Stage 1 Baseline (Cell 15) | 10,861 | **99.52%** | 99.37% | 99.20% | 99.26% | 99.52% |
| Final Notebook Evaluation (Cells 40–41) | 10,860 | **99.81%** | 99.78% | 99.66% | 99.72% | 99.81% |

### 2. Real-World Dataset Performance (PlantDoc & PlantWild)

| Stage / Evaluation | Dataset & Split | Accuracy | Weighted Precision | Weighted Recall | Weighted F1 |
| --- | --- | --- | --- | --- | --- |
| Zero-Shot Baseline (Cell 24) | PlantDoc compatible test/all (`877` images) | **15.17%** | 56.76% | 15.17% | 23.03% |
| PlantDoc Fine-Tune v1 (Cell 30) | PlantDoc compatible (`877` images) | **36.15%** | 68.14% | 36.15% | 43.63% |
| PlantDoc Fine-Tune v2 (Cell 31) | PlantDoc validation split (`160` images, Epoch 8) | **47.50%** | — | — | — |
| Combined Real-World Fine-Tune (Cell 35) | PlantWild val (`448`) + PlantDoc val (`469`), Epoch 8 | **54.38%** combined (`52.90%` PlantWild / `55.86%` PlantDoc) | — | — | — |

### 3. Clean Real-World Subset & Confidence Calibration (Cell 36, 208 Images)

On a 208-image clean real-world evaluation subset in Cell 36:

- **Top-1 (Plain):** `57.7%`
- **Top-1 (Horizontal-Flip TTA):** `59.6%`
- **Top-3 Accuracy:** `84.1%`

| Confidence Threshold | Coverage (% Answered) | Accuracy on Answered |
| --- | --- | --- |
| `>= 0.30` | 92.8% | 61.7% |
| `>= 0.50` | 69.2% | 72.9% |
| `>= 0.70` | 46.6% | 78.4% |
| `>= 0.80` | 40.9% | 84.7% |
| `>= 0.90` | 28.4% | 89.8% |

Based on this calibration, inference uses three confidence tiers (Cell 37 & Cell 39):
- `>= 80%`: **CONFIDENT**
- `50% – 79.9%`: **LIKELY - VERIFY**
- `< 50%`: **UNSURE - RETAKE IMAGE**

---

## Confusion Matrix and Visualizations

### PlantVillage 38-Class Confusion Matrix (Stage 1, Cell 16)
![PlantVillage Confusion Matrix](results/confusion_matrix.png)

### Real-World Zero-Shot PlantDoc Confusion Matrix (Cell 24)
![PlantDoc Zero-Shot Confusion Matrix](results/plantdoc_zeroshot_confusion_matrix.png)

### Training & Validation Curves (Plotted from Notebook Cell 12 & Cell 35 Logs)
![Training and Validation Curves](results/training_curves.png)

### PlantVillage Validation Prediction Examples (Cell 17)
![PlantVillage Prediction Examples](results/prediction_examples/plantvillage_validation_examples.png)

---

## Repository Structure

```text
Plant-Disease-Detection/
│
├── notebooks/
│   └── SMLD project (1).ipynb                              # Original Google Colab notebook (preserved unchanged)
│
├── models/
│   └── plant_disease_efficientnetv2s_FINAL_realworld.pth   # Final trained state_dict checkpoint (preserved unchanged)
│
├── src/
│   ├── __init__.py                                         # Package exports
│   ├── model.py                                            # EfficientNetV2-S architecture & checkpoint loader
│   ├── preprocessing.py                                    # RGB validation & 384x384 ImageNet transform
│   ├── predict.py                                          # TTA inference pipeline, PlantDiseasePredictor, CLI
│   └── utils.py                                            # Config loading, device selection, label formatting
│
├── app/
│   └── app.py                                              # Streamlit leaf disease prediction UI
│
├── results/
│   ├── confusion_matrix.png                                # Exported PlantVillage 38-class confusion matrix
│   ├── plantdoc_zeroshot_confusion_matrix.png              # Exported PlantDoc zero-shot confusion matrix
│   ├── training_curves.png                                 # Stage 1 & Stage 4 curves from notebook logs
│   └── prediction_examples/
│       └── plantvillage_validation_examples.png            # Exported validation sample predictions
│
├── configs/
│   └── config.yaml                                         # Model, preprocessing, and inference configuration
│
├── tests/
│   └── test_prediction.py                                  # Lightweight unit tests (no training)
│
├── .gitattributes                                          # Git LFS tracking for *.pth checkpoints
├── .gitignore                                              # Ignored caches, venvs, datasets, temp files
├── LICENSE                                                 # MIT License
├── README.md                                               # Project documentation
└── requirements.txt                                        # Minimal inference & app dependencies
```

---

## Installation Instructions

1. **Clone the repository (with Git LFS for the model checkpoint):**

   ```bash
   git lfs install
   git clone <your-repository-url>
   cd Plant-Disease-Detection
   git lfs pull
   ```

2. **Create and activate a virtual environment (recommended):**

   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   # Linux / macOS:
   source .venv/bin/activate
   ```

3. **Install required dependencies:**

   ```bash
   pip install -r requirements.txt
   ```

---

## How to Run the Prediction Application

Start the Streamlit app from the repository root:

```bash
streamlit run app/app.py
```

Then open the local URL printed by Streamlit in your browser, upload a `.jpg`, `.jpeg`, `.png`, or `.webp` leaf image, and click **Predict Disease** to view the top prediction, confidence tier, and top-3 classes.

---

## How to Use the Trained Model

### Python API

```python
from src.predict import PlantDiseasePredictor

predictor = PlantDiseasePredictor()
result = predictor.predict("path/to/leaf.jpg", top_k=3)

print("Predicted:", result["display_name"])
print("Confidence:", f"{result['confidence_percent']:.2f}%")
print("Status:", result["status"])
print("Top 3:", result["top_predictions"])
```

### Command-Line Interface

```bash
python -m src.predict --image path/to/leaf.jpg --top-k 3
```

Pass `--no-tta` to disable horizontal-flip Test-Time Augmentation.

---

## Model Checkpoint Information

- **File:** [models/plant_disease_efficientnetv2s_FINAL_realworld.pth](models/plant_disease_efficientnetv2s_FINAL_realworld.pth)
- **Size:** 81,813,659 bytes (~78.02 MB)
- **Format:** PyTorch `OrderedDict` (`state_dict`) loaded with `weights_only=True`
- **Architecture:** `timm` `tf_efficientnetv2_s.in21k_ft_in1k`, `num_classes=38`
- **Git Storage:** Tracked via **Git LFS** in [.gitattributes](.gitattributes) (`*.pth`) because 78.02 MB exceeds GitHub's 50 MB recommended file-size threshold.

---

## Limitations and Future Improvements

- **Lab-to-Field Domain Gap:** While fine-tuning on PlantDoc and PlantWild substantially improved real-world performance over the 15.17% zero-shot baseline, real-world top-1 accuracy (~57.7%–59.6% on the 208-image clean subset, 54.38% combined PlantWild/PlantDoc validation) remains much lower than PlantVillage's 99%+ lab accuracy.
- **Unseen Classes in Real-World Fine-Tuning:** PlantDoc and PlantWild only overlap with subsets of the 38 PlantVillage classes, so real-world robustness is uneven across classes.
- **Background & Lighting Sensitivity:** Cluttered backgrounds, multiple leaves, shadows, or blurry photos reduce confidence; the `UNSURE - RETAKE IMAGE` tier flags predictions under 50% confidence.
- **No Agronomic or Treatment Advice:** This model performs visual classification only. It does not guarantee diagnostic accuracy and should not replace expert agricultural inspection.
- **Future Improvements:** Expand labeled field datasets across all 38 classes, apply leaf segmentation/background removal before classification, export ONNX/TorchScript for faster CPU deployment, and add temperature scaling for confidence calibration.

---

## Acknowledgements and References

- **PlantVillage Dataset:** Hughes & Salathé (Hugging Face mirror `geraldmc/plantvillage-full`, `v0.1.0`)
- **PlantDoc Dataset:** Singh et al., [`pratikkayal/PlantDoc-Dataset`](https://github.com/pratikkayal/PlantDoc-Dataset)
- **PlantWild Dataset:** Real-world plant disease image collection used during fine-tuning
- **Frameworks & Libraries:** [PyTorch](https://pytorch.org/), [TorchVision](https://pytorch.org/vision/), [`timm`](https://github.com/huggingface/pytorch-image-models), [Streamlit](https://streamlit.io/)

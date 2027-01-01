# AquaVision ViT-GWO

> **Reviewer guide:** [Quickstart, evidence and validation](#reviewer-quickstart-and-evaluation-integrity).


## Freshwater Fish Disease Classification using Vision Transformers, Binary Grey Wolf Optimization, Explainability, and a FastAPI Web Application

AquaVision is an end-to-end computer-vision research project for classifying fish images into **seven freshwater disease and health categories**. It combines:

- supervised training of ViT-B/16, Swin-Tiny, and DeiT-Small;
- SAM2-Tiny and GrabCut segmentation experiments;
- 768-dimensional penultimate feature extraction;
- Binary Grey Wolf Optimization (BGWO) for feature selection;
- a regularized MLP classifier;
- probability-weighted ensembling;
- test-time augmentation (TTA);
- Grad-CAM++ explainability;
- SAM2 foreground visualization;
- and a FastAPI-based web interface.

The deployed model is **3-Transformer + BGWO Ensemble (4-View Multi-Resolution TTA)**:

1. Swin-Tiny + BGWO mask + standardized 341-feature vector + 192-96 regularized MLP;
2. ViT-B/16 auxiliary classifier;
3. DeiT-Small auxiliary classifier.

Final ensemble probability weights are:

| Component | Weight |
|---|---:|
| Swin-Tiny + BGWO + Regularized MLP | 50% |
| ViT-B/16 | 25% |
| DeiT-Small | 25% |

The complete end-to-end checkpoint is `models/final_fish_disease_gwo_model.pt` (540.60 MB). It contains the model configuration, class names, transformer weights, BGWO feature mask, classifier, and auxiliary model state.

---

## Table of Contents

- [Disease Classes](#disease-classes)
- [Model Summary](#model-summary)
- [Dataset and Leakage Control](#dataset-and-leakage-control)
- [Complete Processing Pipeline](#complete-processing-pipeline)
- [Transformer Training](#transformer-training)
- [Feature Extraction](#feature-extraction)
- [Binary Grey Wolf Optimization](#binary-grey-wolf-optimization)
- [Classifier Training](#classifier-training)
- [Ensemble and Test-Time Augmentation](#ensemble-and-test-time-augmentation)
- [Explainability](#explainability)
- [Experimental Results](#experimental-results)
- [Web Application](#web-application)
- [API Reference](#api-reference)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Running the Project](#running-the-project)
- [Reproducing the Pipeline](#reproducing-the-pipeline)
- [Limitations and Responsible Use](#limitations-and-responsible-use)

---

## Disease Classes

The final model predicts one of the following seven classes:

| Index | Class |
|---:|---|
| 0 | Bacterial Red disease |
| 1 | Bacterial diseases - Aeromoniasis |
| 2 | Bacterial gill disease |
| 3 | Fungal diseases Saprolegniasis |
| 4 | Healthy Fish |
| 5 | Parasitic diseases |
| 6 | Viral diseases White tail disease |

Mapping is stored in `dataset/splits/class_to_idx.json` and `models/final_model_metadata.json`.

---

## Model Summary

| Item | Final Configuration |
|---|---|
| Primary backbone | Swin-Tiny, `swin_tiny_patch4_window7_224` |
| Auxiliary backbones | ViT-B/16 and DeiT-Small |
| Input size | 224 x 224 RGB |
| Primary embedding size | 768 |
| BGWO-selected size | 341 |
| Feature reduction | 55.60% |
| Final head | MLP 192-96 with BatchNorm, GELU, and dropout |
| Ensemble weights | 0.50 / 0.25 / 0.25 |
| Inference views | Original, horizontal flip, 144-to-224 resize, 144-to-224 resize plus flip |
| Output | Seven softmax probabilities |
| Image resolution | RGB normalized with ImageNet mean and standard deviation |

The project treats prediction as a probability distribution rather than only one class label. The highest probability is reported as the predicted class and also displayed as confidence. The remaining probabilities are used to show uncertainty and the behavior of individual model components.

---

## Dataset and Leakage Control

The raw dataset is in `dataset/raw/`:

- `dataset/raw/Train/`: 1,750 original training-folder images
- `dataset/raw/Test/`: 700 held-out test-folder images
- `dataset/raw/Train.csv`: metadata for 1,747 training-folder entries

The raw CSV omits three `.webp` files that are present on disk. The preprocessing code discovers images directly from folders, not only from the CSV, so these files are included.

### Important leakage audit

The dataset audit found exact or highly similar duplicate content between the raw `Train/` and `Test/` folders:

- all 700 test files were exact MD5 matches to files found in the training folder;
- the audit also removed additional perceptual matches and horizontal-flip matches;
- a pHash threshold of 4 was used for near-duplicate detection;
- 701 exact-MD5 matches and 20 pHash near-duplicates were excluded from the training material;
- 1,029 unique training images remained for splitting;
- the original `Test/` folder was retained as the official frozen 700-image test set.

This is a critical data-hygiene point: the test images must not be mixed into training, validation, feature selection, or model tuning.

### Leak-free split

Cluster-aware stratified splitting was applied using pHash/MD5 groups and seed 42:

| Partition | Images | Purpose |
|---|---:|---|
| Train | 877 | Backbone, feature, BGWO, and classifier fitting |
| Validation | 152 | Backbone selection and hyperparameter decisions |
| Held-out Test | 700 | Frozen final evaluation |

Split manifests are:

- `dataset/splits/train.csv`
- `dataset/splits/val.csv`
- `dataset/splits/test.csv`
- `dataset/splits/class_to_idx.json`

The same partitions are verified to contain no exact-MD5 or pHash-near-duplicate leakage.

---

## Complete Processing Pipeline

### Stage 1: Image loading

For every uploaded or stored image:

1. PIL opens the file and corrects EXIF orientation.
2. RGB conversion is forced for consistent three-channel input.
3. OpenCV decoding is used as a fallback for unsupported or corrupted PIL cases.
4. The image is resized to 224 x 224.

The preprocessor also supports JPEG, PNG, WebP, BMP, TIFF, and TIF files. Invalid or unreadable uploads return an API 400 error.

### Stage 2: EXIF and format normalization

Original and processed data are converted to RGB. EXIF orientation is corrected before tensor conversion. This prevents landscape/portrait metadata from changing the apparent image orientation.

### Stage 3: Processed image export

Training images are exported to:

- `dataset/processed/original/`
- `dataset/processed/segmented/`

Full-frame original images are used for the final model.

### Stage 4: Segmentation experiment

SAM2-Tiny was evaluated as a foreground-segmentation preprocessing option. Its masks and overlays are stored in `dataset/segmentation_masks/`.

The segmentation ablation showed that Swin-Tiny trained on original full-frame images reached validation Macro-F1 `0.9805`, while SAM2-segmented images reached `0.9150`. Full-frame original images were therefore retained for the production model.

In the web application, SAM2 remains an optional visualization feature. It creates a foreground mask and cutout but does not replace the original image used for the final class prediction.

### Stage 5: Tensor preparation

The final inference tensor uses:

```text
RGB resize 224 x 224
-> PIL to torch.FloatTensor, scaled to [0, 1]
-> ImageNet normalization
```

Normalization parameters are:

```text
mean = (0.485, 0.456, 0.406)
std  = (0.229, 0.224, 0.225)
```

### Stage 6: Transformer feature generation

Swin-Tiny processes the normalized tensor through its feature hierarchy and outputs a 768-dimensional pooled penultimate vector before the final classifier.

ViT-B/16 and DeiT-Small similarly produce their own direct class logits for auxiliary ensemble members.

### Stage 7: Feature selection

The Swin-Tiny 768-dimensional vector is filtered through the learned BGWO mask. Exactly 341 dimensions are retained.

The retained vector is standardized using the training-derived scaler:

```text
scaled_feature = (selected_feature - train_mean) / train_scale
```

The final checkpoint stores the reconstruction of this pipeline.

### Stage 8: Classification

The MLP converts 341 standardized features into seven class logits. The logits are converted to probabilities using softmax.

### Stage 9: Ensemble and TTA

For every selected view, softmax probabilities are computed by all three model components. Their probabilities are combined using fixed weights. The view probabilities are then averaged.

### Stage 10: Output

The service returns:

- predicted class;
- confidence percentage;
- ordered probability vector;
- individual sub-model predictions and weights;
- inference time;
- TTA mode;
- optional Grad-CAM++ heatmap;
- optional SAM2 mask and cutout;
- aquaculture guidance for the predicted class.

---

## Transformer Training

All three transformers use ImageNet-pretrained timm architectures and are fine-tuned on the leak-free training split.

### Training configuration

| Setting | Value |
|---|---|
| Backbone input | 224 x 224 |
| Optimizer | AdamW |
| Learning rate | 8e-5 |
| Weight decay | 2e-2 |
| Batch size | 16 |
| Gradient accumulation | 2 |
| Effective batch size | 32 |
| MixUp alpha | 0.20 |
| MixUp probability | 0.40 |
| Label smoothing | 0.08 |
| Drop path | 0.12 |
| LR schedule | Linear warmup followed by cosine decay |
| Mixed precision | AMP |
| Early stopping | 8 epochs on validation Macro-F1 |
| Seed | 42 |

### Training augmentations

The training transform includes:

- RandomResizedCrop: scale 0.70-1.00, aspect ratio 0.88-1.12;
- RandomHorizontalFlip at 50%;
- random rotation up to 15 degrees;
- brightness, contrast, saturation, and hue jitter;
- GaussianBlur at 25%;
- sharpness adjustment at 35%;
- ImageNet normalization;
- RandomErasing at 15%.

MixUp is also applied during training. MixUp creates convex combinations of samples and targets, making the network less reliant on memorized examples and a few exact visual cues.

Validation and test transforms only resize to 224 x 224, convert to tensor, and apply normalization. No random augmentation is used during evaluation.

### Transformer validation comparison

| Model | Parameters | Epochs | Val Accuracy | Val Macro-F1 |
|---|---:|---:|---:|---:|
| Swin-Tiny | 27.52 M | 29 | 0.9803 | 0.9805 |
| ViT-B/16 | 85.80 M | 17 | 0.9737 | 0.9740 |
| DeiT-Small | 21.67 M | 34 | 0.9737 | 0.9740 |

Swin-Tiny was selected as the primary backbone because it had the best validation Macro-F1. ViT-B/16 and DeiT-Small were retained as complementary ensemble members.

---

## Feature Extraction

After backbone training, each image is passed through the frozen Swin-Tiny backbone.

The extracted penultimate features are the pooled `forward_features()` representation returned before the final classification head. Each training, validation, and test sample receives a 768-dimensional vector.

Artifacts include:

- `results/embeddings/features_train.npz`
- `results/embeddings/features_val.npz`
- `results/embeddings/features_test.npz`
- `results/embeddings/feature_metadata.json`

The feature vectors are aligned with the split labels and filenames. Extraction and downstream BGWO/classifier fitting use no test-set labels for model selection.

### Why feature extraction is used

The pipeline separates representation learning from a compact, interpretable classifier:

```text
image
-> pretrained/fine-tuned transformer
-> pooled 768-D representation
-> BGWO feature selection
-> 341-D standardized representation
-> regularized MLP
```

This allows 341 informative transformer dimensions to be selected with cross-validation instead of passing all 768 dimensions directly to the final head.

---

## Binary Grey Wolf Optimization

Binary Grey Wolf Optimization is used to decide which penultimate Swin-Tiny features to keep.

### How the binary search works

Each wolf is a binary vector with the same length as the feature space:

```text
0 = remove this feature
1 = retain this feature
```

BGWO starts with a population of 16 random masks. It maintains the three best solutions: alpha, beta, and delta wolves. During each of 25 iterations, the wolves update their positions through a sigmoid binary transfer function and crossover aggregation.

The optimizer uses fitness:

```text
fitness = inner-CV Macro-F1 - 0.02 x (selected_features / total_features)
```

The small sparsity penalty favors a more compact feature set when cross-validation performance is similar.

### Training-only validation

The mask is optimized using:

- the training feature matrix only;
- 3-fold stratified inner cross-validation;
- seed 42;
- ridge regression with closed-form multiclass one-hot fitting;
- Macro-F1 as the primary objective;
- a minimum feature count of 8.

The validation and test matrices are never used to create or modify the mask.

### BGWO result

| Item | Result |
|---|---:|
| Population size | 16 |
| Maximum iterations | 25 |
| Total features | 768 |
| Selected features | 341 |
| Reduction | 55.60% |
| Training 3-fold Macro-F1 | 1.0000 |
| Optimization time | approximately 16.35 seconds |

The mask is stored in `results/embeddings/bgwo_mask.npy` and `results/embeddings/bgwo_selected_indices.npy`.

### Selection comparison

| Feature Set | Features | Train 3-Fold Macro-F1 | Val Probe Macro-F1 |
|---|---:|---:|---:|
| All features | 768 | 0.9978 | 0.9675 |
| BGWO features | 341 | 1.0000 | 0.9672 |
| Random 341-feature baseline | 341 | 0.9985 | 0.9734 |

The random baseline was stronger on the feature-probe validation metric, but final classifier comparison and the selected training protocol still led to the 341-feature BGWO MLP pipeline.

---

## Classifier Training

The selected 341-dimensional training embeddings are standardized, then classified with:

- Regularized MLP;
- LinearLogisticHead;
- pure-NumPy RandomForestNP fallback.

### Final MLP architecture

```text
341 input features
-> Linear 341 x 192
-> BatchNorm
-> GELU
-> Dropout 0.45
-> Linear 192 x 96
-> BatchNorm
-> GELU
-> Dropout 0.3375
-> Linear 96 x 7
-> Softmax at inference
```

The final MLP configuration is:

| Setting | Value |
|---|---|
| Hidden dimensions | 192, 96 |
| Dropout | 0.45 |
| Weight decay | 3e-2 |
| Learning rate | 8e-4 |
| Label smoothing | 0.05 |
| Batch size | 64 |
| Maximum epochs | 120 |
| Patience | 15 epochs |
| Selection metric | Validation Macro-F1 |

The final MLP reached:

| Metric | Validation |
|---|---:|
| Accuracy | 0.9737 |
| Macro-F1 | 0.9738 |
| ROC-AUC | 0.9997 |

The fallback `RandomForestNP` implementation avoids blocked or unavailable native XGBoost/lightgbm C-extension dependencies and is implemented with NumPy decision stumps and bagged trees.

---

## Ensemble and Test-Time Augmentation

The auxiliary ViT-B/16 and DeiT-Small models operate end to end on the input image and produce seven softmax probabilities.

The primary Swin-Tiny pipeline:

```text
input
-> Swin-Tiny forward_features
-> 768-D pooled vector
-> BGWO mask: 768 -> 341
-> standardization
-> RegularizedMLP
-> 7 probabilities
```

Final probability combination:

```text
P_final = 0.50 x P_Swin_BGWO_MLP
        + 0.25 x P_ViT_B16
        + 0.25 x P_DeiT_Small
```

### Four inference views

The production inference method creates:

1. original 224 x 224 input;
2. horizontally flipped 224 x 224 input;
3. 224-to-144 reduction, followed by bilinear 144-to-224 enlargement;
4. the third view with horizontal flip.

The probabilities from these four views are averaged:

```text
P_TTA = mean(P_original, P_flip, P_multires, P_multires_flip)
```

TTA can be disabled for a faster single-view prediction.

---

## Explainability

### Grad-CAM++

The web interface can generate Grad-CAM++ using the last normalization layer of the Swin-Tiny backbone. Grad-CAM++ estimates the spatial importance of the target class by combining activation maps with closed-form higher-order gradient weights.

The generated heatmap is resized to 224 x 224 and blended with the original RGB image. A JET colormap is used for visualization:

- red/yellow: strongest predicted-class influence;
- blue/green: weaker influence.

Grad-CAM++ does not prove biological causality and is not a diagnosis. It highlights pixels that influenced the selected class prediction.

### SAM2 foreground cutout

The optional SAM2 feature:

1. uses the image center plus four corner prompts;
2. runs SAM2-Tiny;
3. validates the resulting foreground area;
4. applies morphological closing;
5. falls back to GrabCut;
6. finally falls back to a central ellipse mask.

The foreground mask is shown only as an optional segmentation visualization. The final model is trained on original full-frame images and is not made to rely on the cutout at production inference.

---

## Experimental Results

### Validation backbone comparison

| Model | Val Accuracy | Val Macro-F1 | Val ROC-AUC |
|---|---:|---:|---:|
| Swin-Tiny | 0.9803 | 0.9805 | 0.9999 |
| ViT-B/16 | 0.9737 | 0.9740 | 0.9979 |
| DeiT-Small | 0.9737 | 0.9740 | 0.9976 |

### Frozen held-out test set

The held-out test set contains 700 images, 100 per class.

| Pipeline | Test Accuracy | Macro-F1 | Macro ROC-AUC |
|---|---:|---:|---:|
| ViT-B/16, 2-TTA | 0.7729 | 0.7641 | 0.9655 |
| Swin-Tiny, 2-TTA | 0.7900 | 0.7901 | 0.9651 |
| DeiT-Small, 2-TTA | 0.7986 | 0.7979 | 0.9522 |
| Swin-Tiny + BGWO + MLP, 2-TTA | 0.7943 | 0.7940 | 0.9574 |
| 3-transformer + BGWO, 2-TTA | 0.8186 | 0.8167 | 0.9710 |
| **3-transformer + BGWO, 4-TTA Multi-Res** | **0.8257** | **0.8237** | **0.9725** |

Final test metrics:

- Accuracy: 82.57%
- Macro precision: 83.18%
- Macro recall: 82.57%
- Macro-F1: 82.37%
- Weighted-F1: 82.37%
- Macro ROC-AUC: 97.25%
- Mean confidence: 74.28%

### Per-class final test performance

| Class | Precision | Recall | F1 | Support | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Bacterial Red disease | 0.8119 | 0.8200 | 0.8159 | 100 | 0.9834 |
| Aeromoniasis | 0.9000 | 0.8100 | 0.8526 | 100 | 0.9853 |
| Bacterial gill disease | 0.9158 | 0.8700 | 0.8923 | 100 | 0.9629 |
| Saprolegniasis | 0.7520 | 0.9400 | 0.8356 | 100 | 0.9841 |
| Healthy Fish | 0.7805 | 0.9600 | 0.8610 | 100 | 0.9928 |
| Parasitic diseases | 0.8554 | 0.7100 | 0.7760 | 100 | 0.9756 |
| Viral diseases - White tail disease | 0.8072 | 0.6700 | 0.7322 | 100 | 0.9236 |

### Robustness

The robustness suite evaluated clean images and controlled transformations:

| Disturbance | Accuracy |
|---|---:|
| Clean baseline | 0.8186 |
| Gaussian blur k=3 | 0.8286 |
| Gaussian blur k=5 | 0.8329 |
| Gaussian blur k=7 | 0.8171 |
| Brightness 0.6x-1.4x | 0.7929-0.8186 |
| Contrast 0.6x-1.4x | 0.8057-0.8200 |
| Gaussian noise sigma 0.03 | 0.8129 |
| Gaussian noise sigma 0.06 | 0.8100 |
| Gaussian noise sigma 0.10 | 0.8157 |

Robustness numbers are useful for sensitivity analysis but should not be interpreted as biological field accuracy.

Detailed metrics are saved in:

- `results/metrics/final_test_metrics.json`
- `results/metrics/final_research_summary_table.csv`
- `results/metrics/final_classifier_comparison.csv`
- `results/metrics/ablation_study_table.csv`
- `results/metrics/robustness_evaluation.csv`
- `results/predictions/test_predictions.csv`

---

## Web Application

The web application is a FastAPI backend with HTML/CSS/JavaScript frontend.

Features:

- drag-and-drop or file-picker image upload;
- live 7-class probability bars;
- toggle for 4-view TTA;
- toggle for Grad-CAM++;
- toggle for SAM2 segmentation;
- sub-model ensemble consensus;
- one-click held-out test samples;
- batch upload of up to 25 images;
- downloadable batch CSV;
- benchmark charts and metrics;
- aquaculture guidance based on the predicted class.

The frontend files are:

- `app/static/index.html`
- `app/static/styles.css`
- `app/static/app.js`

The inference service is thread-safe and lazy-loads SAM2 only when segmentation is requested.

---

## API Reference

The API is available at `http://127.0.0.1:8000`.

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Web interface |
| GET | `/api/health` | Device, framework, class count, BGWO dimensions, and model file |
| GET | `/api/samples` | Available held-out sample metadata |
| GET | `/api/sample-image/{sample_id}` | PNG bytes for a sample |
| GET | `/api/benchmarks` | Metrics, ablations, and robustness data |
| POST | `/api/predict` | Predict one uploaded image |
| POST | `/api/predict-batch` | Predict up to 25 uploaded images |

### Single prediction parameters

`POST /api/predict` uses multipart form fields:

| Field | Type | Default |
|---|---|---|
| `file` | uploaded image | required |
| `use_tta` | Boolean | true |
| `use_gradcam_pp` | Boolean | true |
| `use_sam2` | Boolean | false |

Example:

```powershell
curl.exe -X POST "http://127.0.0.1:8000/api/predict" `
  -F "file=@dataset/raw/Test/Healthy Fish/Healthy Fish (1).jpg" `
  -F "use_tta=true" `
  -F "use_gradcam_pp=true" `
  -F "use_sam2=false"
```

Example batch:

```powershell
curl.exe -X POST "http://127.0.0.1:8000/api/predict-batch" `
  -F "files=@dataset/raw/Test/Healthy Fish/Healthy Fish (1).jpg" `
  -F "files=@dataset/raw/Test/Bacterial gill disease/Bacterial gill disease (1).jpg" `
  -F "use_tta=true"
```

---

## Project Structure

```text
Fish_Disease_Classification_GWO/
├── app/
│   ├── static/
│   │   ├── index.html
│   │   ├── styles.css
│   │   └── app.js
│   ├── inference.py
│   ├── main.py
│   ├── run.py
│   └── __init__.py
├── dataset/
│   ├── raw/
│   ├── processed/
│   ├── segmentation_masks/
│   └── splits/
├── models/
│   ├── final_fish_disease_gwo_model.pt
│   ├── final_model_metadata.json
│   └── sam2_t.pt
├── notebooks/
├── results/
│   ├── checkpoints/
│   ├── embeddings/
│   ├── logs/
│   ├── metrics/
│   ├── plots/
│   └── predictions/
├── src/
│   ├── bgwo.py
│   ├── classifiers.py
│   ├── config.py
│   ├── data.py
│   ├── explainability.py
│   ├── metrics.py
│   ├── models.py
│   ├── trainer.py
│   └── utils.py
├── README.md
└── requirements.txt
```

---

## Installation

Python 3.12 is recommended because the recorded environment and CUDA packages use Python 3.12.

```powershell
cd C:\Users\ankit\Downloads\Fish_Disease_Classification_GWO

python -m venv .venv
.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
python -m pip install -r requirements.txt

python -m ipykernel install --user --name fish-gwo --display-name "Python (fish-gwo)"
```

### GPU support

CUDA is detected automatically. CPU inference is supported, but it is slower.

The implementation expects PyTorch, torchvision, timm, ultralytics, OpenCV, FastAPI, pandas, NumPy, SciPy, scikit-learn, and Pillow.

The 540.60 MB final checkpoint requires enough memory to initialize the three transformer backbones. A CUDA-enabled GPU is recommended for real-time Grad-CAM++ and 4-view TTA.

### Native package warning

XGBoost and lightgbm are optional. If they are blocked by Windows Application Control or unavailable, the pure-NumPy/PyTorch implementations in `src/classifiers.py` provide fallback behavior.

---

## Running the Project

### FastAPI web application

From the project root:

```powershell
python app/run.py
```

`app/run.py` re-executes itself through `C:\Users\ankit\AppData\Local\Programs\Python\Python312\python.exe` if that installation exists and the current interpreter is not Python 3.12.

Then open:

```text
http://127.0.0.1:8000
```

Direct launcher alternative:

```powershell
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

### Health check

```powershell
curl.exe http://127.0.0.1:8000/api/health
```

---

## Reproducing the Pipeline

The notebooks are numbered as the complete workflow:

| Notebook | Purpose |
|---|---|
| `00_Environment_Setup.ipynb` | Environment and hardware audit |
| `01_Dataset_Inspection_EDA.ipynb` | Dataset counts and duplicate audit |
| `02_Image_Preprocessing.ipynb` | RGB normalization and 224 px exports |
| `03_Fish_Image_Segmentation.ipynb` | SAM2 and GrabCut masks |
| `04_Dataset_Splitting.ipynb` | Leak-free cluster-aware split |
| `05_ViT_B16_Training.ipynb` | ViT training |
| `06_Swin_Transformer_Training.ipynb` | Swin-Tiny training |
| `07_DeiT_Small_Training.ipynb` | DeiT-Small training |
| `08_Transformer_Comparison.ipynb` | Backbones and segmentation ablation |
| `09_Feature_Extraction.ipynb` | 768-D embeddings |
| `10_Grey_Wolf_Optimization.ipynb` | BGWO feature selection |
| `11_Final_Optimized_Classifier.ipynb` | MLP/logistic/random forest comparison |
| `12_Explainability.ipynb` | Attention and Grad-CAM explainability |
| `13_Final_Evaluation_And_Results.ipynb` | Frozen test evaluation |
| `14_GradCAMPP_Robustness_And_Final_Model.ipynb` | Final checkpoint and robustness analysis |

To reproduce in Jupyter:

```powershell
jupyter notebook
```

Select the `fish-gwo` kernel and execute notebooks `00` through `14` in order.

The final model can be rebuilt by the packaging logic in `src/models.py` and the final-model notebook. The saved ensemble can be loaded with:

```python
import torch
from src.models import load_final_end_to_end_model
from src.utils import get_device

device = get_device()
model, payload = load_final_end_to_end_model(
    "models/final_fish_disease_gwo_model.pt",
    device,
)
model.eval()

print(payload["class_names"])
print(payload["in_features_selected"], payload["in_features_total"])
```

---

## Limitations and Responsible Use

- This project is for research and demonstration, not a substitute for veterinary diagnosis.
- The test set includes 100 images per class, but external aquaculture conditions may differ.
- Disease categories are visually similar and confidence does not imply certainty.
- A class probability can be high even when the species, camera, water color, or capture environment is outside the training domain.
- Grad-CAM++ shows influential regions but cannot establish the biological cause of a disease.
- SAM2 segmentation is optional and is not used as the final production classifier representation.
- Field decisions should include water-quality measurements, clinical examination, microscopy, and laboratory testing where appropriate.
- Potentially severe categories such as Aeromoniasis, bacterial gill disease, parasites, saprolegniasis, and white tail disease should trigger quarantine and professional aquaculture or veterinary review.


## Reviewer quickstart and evaluation integrity

**Review scope:** seven-class fish-image research classifier with a local web application. The original dataset duplicate audit is a critical part of this project. The numbers above are repository-reported, not independently reproduced by this documentation update or a veterinary field validation.

### Reproduce inference and inspect the API

1. Clone the repository and install [requirements.txt](./requirements.txt) in an isolated Python 3.12 environment from the repository root. Verify a compatible PyTorch/CUDA build if using a GPU.
2. Confirm the 540.60 MB checkpoint listed in [Model Summary](#model-summary) is a real downloaded model artifact, not a Git LFS pointer. Check [models](./models/) for the expected file and metadata. Never load untrusted model checkpoints. Record its checksum and exact commit ID.
3. Start the direct launcher below (avoids machine-specific Windows launcher paths). Keep this service on localhost for demonstration unless authentication, upload limits and deployment security have been reviewed.

```bash
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000 and inspect `/api/health`. Test an authorized image with TTA off, then with TTA on, and optionally Grad-CAM++ or SAM2. Record probability vector, latency, model mode, and whether the visualization is available. This verifies interface behavior, not biological diagnosis.

### Research evidence map

| Evidence | Reviewer check |
| --- | --- |
| [Split manifests](./dataset/splits/) and [notebooks](./notebooks/) | Re-run the MD5/pHash duplicate audit and verify disjoint grouped training, validation and 700-image test partitions. Preserve dataset provenance, permissions, seed and hashes. |
| [Embeddings and feature selection](./results/embeddings/) | BGWO and standardization must be derived from training data only; keep the original feature ordering. Compare all-feature and equally sized random baselines, since the README reports the random probe performed better than BGWO on validation. |
| [Metrics](./results/metrics/) and [predictions](./results/predictions/) | Recompute the final test metrics from matching labels and predictions; report per-class support, macro-F1 and confusion matrix. Do not substitute validation metrics for held-out performance. |
| [Inference service](./app/) and [model implementation](./src/) | Check 50/25/25 weights, exact four TTA views, 341-feature mask, fitted scaler and class order against model metadata. |
| Calibration and generalization | Softmax confidence is not calibrated reliability. Report reliability diagrams or calibration errors and evaluate independent fish species, farms, cameras and conditions before field claims. |

Freeze configuration and ensemble/TTA choices before final testing; if comparison of test variants influenced selection, obtain another untouched evaluation set. The large validation-to-test performance gap and class-specific errors should be discussed explicitly alongside the reported 82.37% test macro-F1. Test runs and external dataset evaluations are separate future verification steps, not asserted here.

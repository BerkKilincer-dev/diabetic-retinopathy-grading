# Diabetic Retinopathy Grading from a Single Retina Photo

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/BerkKilincer-dev/diabetic-retinopathy-grading/blob/main/notebooks/retina_dr_colab.ipynb)
![Python](https://img.shields.io/badge/python-3.9%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)
![License](https://img.shields.io/badge/license-MIT-green)

Grading diabetic eye damage from **0 (no retinopathy) to 4 (proliferative)** using one fundus photograph. The model is an ImageNet-pretrained EfficientNet fine-tuned on 35,126 EyePACS images, evaluated on patients it has never seen and explained with Grad-CAM.

## Task

Diabetic retinopathy is a leading cause of preventable blindness. Screening programs photograph the retina and grade it on the international 5-point scale:

| Grade | Meaning |
|---|---|
| 0 | No DR |
| 1 | Mild non-proliferative DR |
| 2 | Moderate non-proliferative DR |
| 3 | Severe non-proliferative DR |
| 4 | Proliferative DR |

Grade 2 or above is **referable DR**: the patient should see an ophthalmologist. The dataset is heavily imbalanced, with about 73% of images at grade 0.

## Approach

- **Preprocessing:** crop the black border around the retina, pad to a square and resize to 384 x 384.
- **Split by patient:** 70 / 10 / 20 train / validation / test. A patient's left and right eyes are highly correlated, so they always stay in the same split. Without this, scores would be inflated.
- **Model:** EfficientNet-B2 (ImageNet-pretrained, via `timm`) with a single regression output. Treating the grade as a continuous severity score respects its ordering: predicting 3 for a true 4 is penalized less than predicting 0.
- **Training:** Smooth L1 loss, AdamW, warmup + cosine LR, mixed precision. Augmentation: 360-degree rotation, flips, crops, color jitter.
- **Score to grade:** the four cut-points are optimized for quadratic weighted kappa on the validation split, then applied unchanged to test. Horizontal-flip TTA is used at test time.
- **Metrics:**
  - **Quadratic weighted kappa (QWK):** the standard metric for DR grading.
  - Accuracy and per-grade recall.
  - Referable-DR AUC, sensitivity and specificity.
- **Explainability:** Grad-CAM on the last feature map shows which retinal regions pushed the severity score up.

## Results

_Results will be added after the training run._ The run produces:

- `prediction_gallery.png` - test photos with true vs predicted grade and Grad-CAM, one correct example per grade plus the largest misses
- `confusion_and_roc.png` - 5x5 confusion matrix and referable-DR ROC curve
- `training_curves.png`

## Run it

**Colab (recommended):** click the badge above, select a GPU runtime and run all cells.

**Locally:**

```bash
git clone https://github.com/BerkKilincer-dev/diabetic-retinopathy-grading.git
cd diabetic-retinopathy-grading
pip install -e ".[dev]"

python -m retina.data --root data            # download (~1.35 GB) and preprocess
python -m retina.train --data-root data      # train, saves runs/effnet/best.pt
python -m retina.evaluate --data-root data   # test metrics and figures
python -m retina.explain --data-root data    # Grad-CAM gallery
pytest
```

Any `timm` backbone can be used with `--arch`, for example `--arch resnet50` or `--arch efficientnet_b4 --img-size 512`.

## Project structure

```
src/retina/
  data.py       download, fundus cropping, patient-level split, dataset
  metrics.py    QWK, score-to-grade cut-points and their optimization
  train.py      training loop
  evaluate.py   test metrics, confusion matrix, referable-DR ROC
  explain.py    Grad-CAM gallery
  utils.py      model construction, inference, checkpoint loading
notebooks/      Colab notebook running the full pipeline
tests/          unit tests
```

## Data

The images come from the [Kaggle Diabetic Retinopathy Detection](https://www.kaggle.com/c/diabetic-retinopathy-detection) competition (2015), provided by [EyePACS](https://www.eyepacs.com/). They are downloaded at runtime from a [resized Hugging Face mirror](https://huggingface.co/datasets/youssefedweqd/Diabetic_Retinopathy_Detection) and are not stored in this repository. The original images are subject to the competition's terms, which restrict use to non-commercial research.

## Disclaimer

This is a research and portfolio project. It is not a medical device and must not be used for clinical decisions.

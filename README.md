# Magnetic Tile Surface Defect Classification Using Deep Learning

## Project Overview

This project develops a deep learning-based image classification system for automated industrial magnetic tile surface inspection.

The system classifies magnetic tile images into six categories: Blowhole, Break, Crack, Fray, Defect-free and Uneven.

## Dataset

The Magnetic Tile Surface Defects dataset contains 1,344 original images with corresponding annotation masks. Only the original JPG images are used for classification.

- Kaggle: https://www.kaggle.com/datasets/alex000kim/magnetic-tile-surface-defects
- Original source: https://github.com/abin24/Magnetic-tile-defect-datasets.

## Deep Learning Models

Three models were implemented, trained and evaluated:

1. Custom CNN
2. MobileNetV2
3. EfficientNetB0

## Test Performance

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1-score |
|---|---:|---:|---:|---:|
| Custom CNN | 7.43% | 1.24% | 16.67% | 2.30% |
| MobileNetV2 | 87.13% | 81.77% | 74.44% | 77.35% |
| EfficientNetB0 | 84.65% | 73.87% | 77.46% | 74.59% |

EfficientNetB0 was selected for dashboard deployment based on validation macro F1-score. MobileNetV2 recorded stronger overall test accuracy and test F1-score.

## Training Instructions

1. Open the provided Jupyter Notebook in Google Colab.
2. Enable the T4 GPU accelerator if available.
3. Run the notebook cells in sequence.
4. The dataset is downloaded using KaggleHub.
5. Train and evaluate the three models using the prepared dataset splits.

## Dashboard Instructions

Install the packages listed in requirements.txt using Python 3.13:

`pip install -r requirements.txt`

Launch the dashboard:

`streamlit run app.py`

The dashboard supports image uploads, camera input, predicted defect categories, confidence scores, inference time and classification probabilities.

## Limitations

The dataset has an imbalanced class distribution. The model may incorrectly classify some defect categories and requires further validation before industrial deployment.

## Acknowledgements

The original dataset authors, TensorFlow, Keras, Google Colab and Streamlit are acknowledged. ChatGPT was used for programming guidance and troubleshooting during project development.

## Course

IMJ41203 – Artificial Intelligence

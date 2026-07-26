# Plant Disease Binary Classification 🍃

![PyTorch](https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?style=for-the-badge&logo=PyTorch&logoColor=white)
![EfficientNet](https://img.shields.io/badge/Model-EfficientNet--B0-blue?style=for-the-badge)
![Accuracy](https://img.shields.io/badge/Accuracy-98%25-success?style=for-the-badge)

## 📌 Overview
This repository contains a robust deep learning pipeline for the binary classification of plant leaves into **Healthy (0)** and **Diseased (1)** categories. The model leverages a pre-trained **EfficientNet-B0** architecture fine-tuned via PyTorch, implementing strict class balancing and data augmentation to ensure high generalization capabilities and mitigate overfitting.

## 🏗️ Core Technical Architecture
* **Base Model**: `EfficientNet-B0` (Pre-trained weights initialized).
* **Custom Classification Head**: A modified `nn.Linear` fully connected layer configured specifically for binary classification (2 output logits).
* **Optimizer**: `AdamW` (Learning Rate: `1e-3`, Weight Decay: `1e-4`).
* **Loss Function**: `CrossEntropyLoss` (Optimized for strictly balanced datasets).
* **Automated Checkpointing**: Model weights are continually monitored and saved based on minimum validation loss (`best_val_loss`).

## 📊 Data Pipeline & Preprocessing
**Dataset**: [PlantVillage](https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset) (High-Quality Colored Version)

1. **Data Cleaning**: Automatically filters out unneeded single-class folders (e.g., `Blueberry___healthy`, `Raspberry___healthy`, `Soybean___healthy`).
2. **Strict Class Balancing**: Undersamples the massive majority class (Diseased: 39,221) to exactly match the minority class (Healthy: 8,121). This yields a perfectly balanced working dataset of 16,242 images.
3. **Stratified Splitting** (Targeting a 70/15/15 ratio): 
    * **Training Set**: 11,369 images
    * **Validation Set**: 2,436 images
    * **Testing Set**: ~2,437 images
4. **Transformations & Data Augmentation**:
    * *Training Pipeline*: `RandomResizedCrop(224)`, `RandomHorizontalFlip()`, `RandomRotation(15)`, `ToTensor()`, standard ImageNet Normalization `([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])`.
    * *Validation Pipeline*: `Resize(256)`, `CenterCrop(224)`, `ToTensor()`, standard ImageNet Normalization.

## 🚀 Training & Validation Metrics
The training loop records comprehensive metrics per epoch, evaluating precision, recall, and computing confusion matrices. During validation, the model achieves the following metrics:
* **Validation Loss**: `0.0578` (Epoch 1)
* **Validation Accuracy**: `98%`
* **Precision (Macro Avg)**: `0.98`
* **Recall (Macro Avg)**: `0.98`
* **F1-Score (Macro Avg)**: `0.98`

## 🛠️ Usage & Setup
### Prerequisites
Make sure your Python environment has the following libraries installed. You also need an active Kaggle API token (`kaggle.json`) configured to pull the dataset programmatically.

```bash
pip install torch torchvision scikit-learn matplotlib seaborn Pillow kaggle
```

### Execution Steps
1. Insert your Kaggle credentials (`KAGGLE_USERNAME` and `KAGGLE_KEY`) in the designated cell to enable dataset downloads.
2. Run the pipeline sequentially. The script will handle:
    * Dataset download, extraction, and validation.
    * Directory parsing and strict minority-majority balancing.
    * `DataLoader` initialization and PyTorch tensor preparation.
    * EfficientNet-B0 training loop and backpropagation.
    * Automated evaluation generating `sklearn` classification reports and `seaborn` confusion matrix heatmaps.
3. Upon completion (or interruption), the best performing model weights will be available at `/content/binary_best_checkpoint.pth`.

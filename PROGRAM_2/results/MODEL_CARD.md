---
datasets:
- uoft-cs/cifar10
language: en
library_name: pytorch
license: mit
metrics:
- accuracy
tags:
- image-classification
- cifar10
- cnn
---

# CIFAR-10 Basic CNN

A small convolutional network trained from scratch on CIFAR-10 for a college lab (BMSCE).

## Model details
- Architecture: 3 x [Conv3x3 -> BatchNorm -> ReLU -> MaxPool2x2] (32, 64, 128 channels) -> FC(256) -> Dropout(0.3) -> FC(10)
- Parameters: 620,810
- Framework: PyTorch

## Training
- Data: CIFAR-10 (45,000 train / 5,000 validation split from the training set; 10,000 test)
- Preprocessing: per-channel mean/std normalisation; random horizontal flip
- Optimiser: Adam (lr 1e-3, cosine schedule), batch size 128, 15 epochs

## Evaluation
- Test accuracy: **0.8180**
- Test loss: 0.5357

## Intended use and limitations
- For learning and demonstration only.
- Trained on 32x32 images of 10 classes; it will not work well on other image sizes, domains or classes.
- Weakest classes are visually similar ones (see confusion matrix in the repo); no fairness or robustness evaluation was done.

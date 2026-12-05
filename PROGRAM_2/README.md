# Program 2: Hugging Face Hub, NumPy Convolution & Pooling, and a CNN on CIFAR-10

**Name:** Puneeta Thareja
**USN:** 1BF24AI138
**College:** B.M.S. College of Engineering, Bangalore
**Department:** AIML

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/puneetathareja/Deep_Learning_1BF24AI138_PuneetaThareja/blob/main/PROGRAM_2/program2.ipynb)

---

## 1. Aim
- Introduce the Hugging Face Hub, dataset loading and model cards.
- Implement convolution and max-pooling from scratch in NumPy.
- Explore the effect of kernel size, stride and padding.
- Build a basic CNN for CIFAR-10 classification and study its design choices.

## 2. Setup
| Item | Details |
|---|---|
| Dataset | CIFAR-10 from the Hugging Face Hub (`uoft-cs/cifar10`): 50,000 train / 10,000 test, 10 classes, 32×32 RGB |
| Split | 45,000 train / 5,000 validation / 10,000 test |
| Frameworks | NumPy, PyTorch, Hugging Face `datasets` and `huggingface_hub` |
| Platform | Google Colab (T4 GPU) |
| Seed | 0 |

**How to run:** open `program2.ipynb` in Colab (badge above), choose **Runtime → Change runtime type → T4 GPU**, then **Runtime → Run all**.

## 3. Repository contents
```
PROGRAM_2/
├── README.md
├── program2.ipynb
├── MODEL_CARD.md
├── results/        (plots and CSV tables)
└── screenshots/    (Colab output screenshots)
```

---

## 4. Part A: Hugging Face Hub, dataset loading and model cards

**Hugging Face Hub** hosts models, datasets and demo apps as Git repositories. `load_dataset()` downloads and caches a dataset and returns a `DatasetDict` of splits. A **model card** is the model repo's `README.md`: a YAML header (license, tags, datasets, metrics) plus a description, intended use, training data and limitations.

**Output screenshots**

![Dataset loading](screenshots/A_dataset.PNG)

![Model card of resnet-18](screenshots/A_model_card.PNG)

**Result plot: one sample image per class**

![CIFAR-10 samples](results/A_cifar10_samples.png)

**Observations**
- CIFAR-10 loaded with two splits: 50,000 train and 10,000 test. Each record has an `img` (32×32 RGB) and a `label` (10 classes: airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck).
- Split slicing (`train[:100]`) and streaming (`streaming=True`) both worked, so large datasets can be used without a full download.
- The `microsoft/resnet-18` card shows its license (apache-2.0), training data (imagenet-1k), description, intended uses and limitations. This is the structure used for my own card in Part F.

---

## 5. Part B: Convolution and max-pooling in NumPy

`conv2d_np` slides a kernel over the padded input and sums the element-wise products (cross-correlation, as in CNN libraries). `maxpool_np` takes the maximum in each window.

**Output screenshot**

![NumPy verification](screenshots/B_numpy_verify.PNG)

| Check | Output shape | Matches PyTorch |
|---|---|---|
| conv stride 1, pad 0 | (4, 14, 14) | True |
| conv stride 1, pad 1 | (4, 16, 16) | True |
| conv stride 2, pad 0 | (4, 7, 7) | True |
| conv stride 2, pad 1 | (4, 8, 8) | True |
| conv stride 3, pad 2 | (4, 6, 6) | True |
| maxpool 2, stride 2 | (3, 8, 8) | True |
| maxpool 3, stride 2 | (3, 7, 7) | True |
| maxpool 2, stride 1 | (3, 15, 15) | True |

Hand example: max-pooling a 4×4 matrix (1 to 16) with a 2×2 window and stride 2 gives `[[6, 8], [14, 16]]`.

**Observation:** the NumPy convolution and pooling match PyTorch for every stride and padding combination tested, so the implementations are correct.

---

## 6. Part C: Kernel size, stride and padding

**Output screenshots**

![Kernel, stride, padding](screenshots/C_kernel_stride_padding_1.PNG)

**Result plots**

*Different 3×3 filters (blur, sharpen, Sobel-X, Sobel-Y)*
![Filters](results/C_filters.png)

*Effect of kernel size*
![Kernel size](results/C_kernel_size.png)

*Effect of stride*
![Stride](results/C_stride.png)

*Effect of padding*
![Padding](results/C_padding.png)

*Max-pooling on a feature map*
![Pooling](results/C_pooling.png)

**Result table:** [`results/C_output_shapes.csv`](results/C_output_shapes.csv)

Output size of a 32×32 input: `out = floor((n + 2p - k) / s) + 1`

| Kernel | Stride | Padding | Formula | Actual |
|---|---|---|---|---|
| 3 | 1 | 0 | 30 | 30×30 |
| 3 | 1 | 1 | 32 | 32×32 |
| 3 | 2 | 0 | 15 | 15×15 |
| 3 | 2 | 1 | 16 | 16×16 |
| 5 | 1 | 0 | 28 | 28×28 |
| 5 | 1 | 2 | 32 | 32×32 |
| 5 | 2 | 0 | 14 | 14×14 |
| 5 | 2 | 2 | 16 | 16×16 |
| 7 | 1 | 0 | 26 | 26×26 |
| 7 | 1 | 3 | 32 | 32×32 |
| 7 | 2 | 0 | 13 | 13×13 |
| 7 | 2 | 3 | 16 | 16×16 |

**Observations**
- The formula matched the actual output shape in all 12 cases.
- **Kernel size:** a larger kernel looks at a bigger neighbourhood, so a box blur removes more detail as the kernel grows from 3×3 to 9×9. Without padding, a k×k kernel shrinks the output by k-1 pixels.
- **Stride:** a larger stride skips positions, so the output is smaller (stride 2 gives about half the size) and some fine detail is lost.
- **Padding:** with p = (k-1)/2 ("same") the spatial size is preserved at stride 1. With no padding ("valid") the output shrinks and border pixels are used less.
- Different 3×3 kernels act as different feature detectors (blur, sharpen, Sobel-X and Sobel-Y edges). Max-pooling 2×2 halves the feature map while keeping the strongest responses.

---

## 7. Part D: Basic CNN on CIFAR-10

**Architecture:** 3 × [Conv 3×3 → BatchNorm → ReLU → MaxPool 2×2] with 32, 64 and 128 channels → Flatten → FC(256) → ReLU → Dropout(0.3) → FC(10).
**Training:** Adam (lr 1e-3, cosine schedule), batch size 128, 15 epochs, random horizontal flip. Parameters: **620,810**.

**Result and Output plots**

*Training and validation curves*
![Training curves](results/D_training_curves.png)

*Confusion matrix (test set)*
![Confusion matrix](results/D_confusion_matrix.png)

*Sample predictions (green = correct, red = wrong)*
![Sample predictions](results/D_predictions.png)

*Learned first-layer filters*
![Learned filters](results/D_filters.png)

*Feature maps after the first layer*
![Feature maps](results/D_feature_maps.png)

| Metric | Value |
|---|---|
| Final train accuracy | 87.6% |
| Final validation accuracy | 82.5% |
| **Test accuracy** | **81.80%** |
| Test loss | 0.536 |
| Training time | 43 s |

Per-class test accuracy:

| Class | Acc | Class | Acc |
|---|---|---|---|
| automobile | 91.1% | horse | 84.6% |
| ship | 89.7% | deer | 81.1% |
| truck | 89.0% | dog | 73.8% |
| frog | 87.5% | bird | 69.9% |
| airplane | 84.9% | cat | 66.4% |

**Observations**
- Validation accuracy rose steadily from 62.6% to 82.5% over 15 epochs and the test accuracy (81.8%) agrees with it, so the model generalizes as expected.
- The final train-validation gap is about 5 points, which is mild overfitting.
- Vehicles (automobile, ship, truck) are classified best. Animals with similar shapes and textures (cat, dog, bird) are the hardest and are mostly confused with each other.

---

## 8. Part E: Effect of kernel size, padding and stride in the CNN
Each configuration trained for 8 epochs with the same seed and optimizer.

**Output screenshot**

![Ablation output](screenshots/E_ablation.PNG)

**Result plot**

![Ablation curves](results/E_cnn_ablation.png)

**Result table:** [`results/E_cnn_ablation.csv`](results/E_cnn_ablation.csv)

| Configuration | Params | Val acc | Test acc | Time |
|---|---|---|---|---|
| k=3, same, MaxPool (baseline) | 620,810 | 80.10% | 79.13% | 23 s |
| k=5, same, MaxPool | 786,186 | 80.44% | **79.92%** | 43 s |
| k=7, same, MaxPool | 1,034,250 | 79.02% | 79.14% | 52 s |
| k=3, valid (no padding), MaxPool | 227,594 | 77.98% | 78.29% | 14 s |
| k=3, same, stride-2 conv | 620,810 | 75.60% | 74.88% | 10 s |

**Observations**
- **Kernel size:** k=5 scored highest (79.92%), but the three kernel sizes are within 0.8 points. With one seed and a 10,000-image test set (about ±0.4% standard error) this is not conclusive. k=7 added about 67% more parameters and over twice the training time with no accuracy gain, so 3×3 is the most efficient.
- **Padding:** valid padding lost only 0.84 points but used 63% fewer parameters (the final feature map is 2×2 instead of 4×4) and was faster. "Same" padding preserves border information and spatial size.
- **Downsampling method:** replacing max-pooling with a stride-2 convolution cut accuracy by about 4 points (74.88%) at the same parameter count. It was the fastest, but pooling gave much better accuracy here.
- These runs use 8 epochs, so the baseline (79.13%) is lower than the 15-epoch model in Part D (81.80%).

---

## 9. Part F: Model card
A model card for the CNN was generated with `huggingface_hub.ModelCard` and saved as [`MODEL_CARD.md`](MODEL_CARD.md). It includes metadata (license, tags, dataset, metric), architecture, training details, test accuracy (0.8180) and limitations.

**Output screenshot**

![Model card](screenshots/F_model_card.PNG)

---

## 10. Conclusion
1. The Hugging Face Hub makes datasets and models available in a few lines of code. `load_dataset` handled downloading, caching, slicing and streaming, and model cards document a model's data, use and limits.
2. My NumPy convolution and max-pooling match PyTorch exactly for all tested strides and paddings.
3. The output-size formula `floor((n + 2p - k)/s) + 1` was verified in all 12 cases: padding preserves size, stride downsamples and larger kernels see more context.
4. A basic 3-block CNN reached **81.80% test accuracy** on CIFAR-10 with 620,810 parameters. Cats, birds and dogs were the hardest classes and vehicles the easiest.
5. Among the design choices, 3×3 kernels were the best value, valid padding saved parameters at a small accuracy cost, and max-pooling clearly beat a stride-2 convolution.

## 11. Limitations
- Ablation runs use a single seed and 8 epochs, so differences under about 1 point should not be over-interpreted.
- The CNN is a basic model (no residual connections or heavy augmentation), so accuracy is below state-of-the-art CIFAR-10 models.

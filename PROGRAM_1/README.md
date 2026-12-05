# Program 1: Gradient Descent, Optimizers, Regularization and Residual MLPs

**Name:** Puneeta Thareja
**College:** B.M.S. College of Engineering, Bangalore
**Department:** AIML
**Subject:** Deep Learning

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/12lU3mnIIqVjJB8NAyn35IJI9Uw8o58R5?usp=sharing)
---

## 1. Aim
To demonstrate batch, stochastic and mini-batch gradient descent on a small dataset, and using an MLP on a
subset of Fashion-MNIST to:
- compare momentum-based and adaptive optimizers with constant and scheduled learning rates,
- investigate overfitting and evaluate dropout, L2 regularization and data augmentation,
- apply early stopping,
- compare plain and residual MLPs under controlled training conditions.

## 2. Setup
| Item | Details |
|---|---|
| Dataset | Fashion-MNIST subset: 3000 train / 1000 validation / 2000 test images |
| Model | MLP (ReLU), optional dropout and skip connections |
| Framework | PyTorch |
| Platform | Google Colab (T4 GPU) |
| Random seed | 0 for all experiments |

**How to run:** open `notebook.ipynb` in Colab (use the badge above), select **Runtime → Change runtime type → T4 GPU**,
then click **Runtime → Run all**.

## 3. Repository contents
```
Lab01-gradient-descent/
├── README.md
├── code.ipynb
├── screenshots/      (Colab output screenshots)
├── results/
```

---

## 4. Part A: Batch vs Stochastic vs Mini-batch Gradient Descent
Trained on 1000 images for 20 epochs with a 128-unit MLP.

**Output screenshot:**
![Part A output](screenshots/A.PNG)

| Method | Final train loss | Val acc | Time |
|---|---|---|---|
| Batch GD (bs=1000) | 1.124 | 56.2% | 0.1 s |
| Mini-batch GD (bs=32) | 0.233 | 80.3% | 0.9 s |
| Stochastic GD (bs=1) | 0.078 | 80.9% | 25.0 s |

**Observations**
- Batch GD makes only one update per epoch, so it was fastest but under-trained.
- SGD reached the lowest training loss but was noisy and about 28x slower than mini-batch.
- Mini-batch matched SGD's accuracy within 0.6% in under 1 s, the best trade-off.

---

## 5. Part B: Optimizers × Learning-rate Schedules
Optimizers: SGD, Momentum, Nesterov, Adagrad, RMSprop, Adam. Schedules: Constant, StepLR, Cosine (30 epochs).

**Output screenshot:**
![Part B output](screenshots/B.PNG)

Test accuracy (%):

| Optimizer | Constant | StepLR | Cosine |
|---|---|---|---|
| SGD | 83.00 | 82.50 | 83.15 |
| Momentum | 82.25 | 83.00 | 83.20 |
| Nesterov | 82.05 | 82.70 | **83.70** |
| Adagrad | 82.80 | 83.25 | 83.65 |
| RMSprop | 82.80 | 82.55 | 83.55 |
| Adam | 82.80 | 83.05 | 83.35 |

**Observations**
- Best: Nesterov + Cosine (83.70%). Worst: Nesterov + Constant (82.05%).
- Cosine annealing was the best schedule for all six optimizers.
- The spread across all runs is about 1.6 points, which is within noise for a single seed and a 2000-image test set.

---

## 6. Part C: Overfitting and Regularization
512-unit MLP trained for 60 epochs with Adam.

**Output screenshot:**
![Part C output](screenshots/C.PNG)

| Config | Train | Val | Gap | Test |
|---|---|---|---|---|
| Baseline | 99.90 | 84.2 | 15.7 | 83.70 |
| Dropout 0.3 | 98.10 | 84.5 | 13.6 | 82.95 |
| L2 (1e-4) | 98.87 | 82.4 | 16.5 | 82.60 |
| Augmentation | 89.17 | 82.0 | 7.2 | 81.20 |
| All combined | 86.03 | 82.9 | 3.1 | 81.85 |

**Observations**
- The baseline memorized the training set (99.9% train vs 84.2% val).
- Augmentation and the combined setup reduced the train-val gap most, though test accuracy did not improve.
- L2 at 1e-4 was too weak to have a visible effect.

---

## 7. Part D: Early Stopping
Patience = 7, up to 100 epochs.

**Output screenshot:**
![Part D output](screenshots/D.PNG)

- Best validation loss at epoch **6**; training stopped at epoch **13** (87 epochs saved).
- Test accuracy with best weights: **80.55%**.
- Validation loss and accuracy do not peak at the same epoch, so stopping on loss chose an earlier model with lower accuracy than the fully trained baseline.

---

## 8. Part E: Plain vs Residual MLP
Same parameter count, seed, optimizer (Adam), epochs and batch size; only the skip connection differs.

**Output screenshot:**
![Part E output](screenshots/E.PNG)

| Model | Params | Train | Val | Test |
|---|---|---|---|---|
| Plain-4 | 151,306 | 97.00 | 80.8 | 81.85 |
| Residual-4 | 151,306 | 99.47 | 82.4 | 82.50 |
| Plain-16 | 349,450 | 62.53 | 60.9 | 58.65 |
| Residual-16 | 349,450 | 95.90 | 81.5 | 80.75 |
| Plain-32 | 613,642 | 10.80 | 9.6 | 8.55 |
| Residual-32 | 613,642 | 93.00 | 81.5 | 80.80 |

**Observations**
- The plain 32-layer MLP failed to train (chance level), while the residual one reached 80.8%.
- Skip connections give gradients a direct path, keeping deep MLPs trainable.

---
## 9. Conclusion
1. Mini-batch GD gave the best balance of accuracy and speed.
2. Cosine annealing was the most consistent improvement; the best result was Nesterov + Cosine (83.70%).
3. The MLP overfit the small subset; augmentation and combined regularization narrowed the gap most.
4. Early stopping saved 87% of the epochs but selected a model with lower test accuracy.
5. Residual connections made 16- and 32-layer MLPs trainable, while the plain ones degraded or failed.

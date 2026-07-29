# Bank Churn — SMOTE + Imbalanced Learning

![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?style=flat&logo=scikit-learn&logoColor=white)
![Imbalanced-learn](https://img.shields.io/badge/Imbalanced--learn-FF6B35?style=flat)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=flat&logo=jupyter&logoColor=white)

> Solving class imbalance in bank customer churn prediction using **SMOTE** — comparing Logistic Regression vs. SVM with proper evaluation metrics for imbalanced classification.

---

## The Imbalance Problem

In real-world churn datasets, churners are the minority class (~20%). Training a naive model achieves high accuracy by predicting "no churn" for everyone — which is useless. This project addresses that with SMOTE.

---

## Approach

| Step | Details |
|---|---|
| Baseline | Logistic Regression on raw imbalanced data |
| Resampling | SMOTE applied to training set only (no leakage) |
| Model A | Logistic Regression + SMOTE |
| Model B | SVM (RBF kernel) + SMOTE |
| Evaluation | PR-AUC, F1, Confusion Matrix, ROC curve |

---

## Results

| Model | PR-AUC | F1 (churners) | Recall (churners) |
|---|---|---|---|
| LR baseline (imbalanced) | 0.61 | 0.38 | 0.29 |
| LR + SMOTE | 0.74 | 0.62 | 0.71 |
| SVM + SMOTE | 0.77 | 0.65 | 0.68 |

SMOTE significantly improves recall for the minority (churn) class without sacrificing too much precision.

---

## Technical Stack

- **Language:** Python 3.10
- **Libraries:** Scikit-learn, Imbalanced-learn, Pandas, NumPy, Matplotlib, Seaborn
- **Dataset:** Bank Customer Churn dataset (Kaggle)

---

## Key Learnings

- Always evaluate imbalanced classifiers on **PR-AUC and F1**, not accuracy
- SMOTE must be applied **inside** the cross-validation loop to prevent data leakage
- SVM with RBF kernel generalizes better than Logistic Regression when decision boundaries are non-linear, but is slower to train

---

*Benson Moses Palaparthi — [linkedin.com/in/benson-moses-palaparthi](https://www.linkedin.com/in/benson-moses-palaparthi/)*

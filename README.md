# 🔍 FraudLens — Credit Card Fraud Detection

### Handling extreme class imbalance with tree-based models, SMOTE, and cost-sensitive evaluation

![Status](https://img.shields.io/badge/status-in--progress-yellow)
![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.x-orange)
![License](https://img.shields.io/badge/license-MIT-green)

---

## 📖 Overview

Credit card fraud detection is a **rare-event classification problem**. Fraudulent
transactions typically represent **less than 0.2%** of all transactions, making
standard accuracy a misleading metric. A model that predicts "legitimate" for every
transaction would achieve **>99.8% accuracy** while catching zero fraud.

This project builds a complete, end-to-end fraud detection pipeline on the classic
Kaggle credit card fraud dataset, with a focus on:

- **Correct handling of extreme class imbalance** (SMOTE, class weighting, threshold tuning).
- **Evaluation with imbalance-sensitive metrics** (PR-AUC, precision, recall, F1, MCC).
- **Interpretability** (SHAP attribution for the strongest fraud predictors).
- **Business-aligned decision threshold selection** (F2-score optimization).

---

## 🎯 Why This Project

The dataset is a **standard benchmark**: 284,807 real credit card transactions,
of which only **492 are fraudulent (0.172%)** [reference:0]. This extreme imbalance
is exactly what makes fraud detection a non-trivial machine learning problem.

Existing research on this dataset shows that:

- **SMOTE-balanced LightGBM** achieves a **PR-AUC of 85.7%**, a fraud detection
  rate of **87.8%**, and a **false positive rate of 0.37%** [reference:1].
- **SHAP analysis** identifies PCA components **V14, V17, V12, and V10** as the
  strongest predictors of fraud [reference:2].
- **Threshold optimization** using the F2-score increases detection performance to
  **88.0%**, aligning predictions with cost-sensitive business objectives [reference:3].

This project reproduces and extends that workflow: compare multiple models,
handle imbalance rigorously, and deploy an interpretable classifier.

---

## 🧩 Problem Statement

| Aspect | Detail |
|---|---|
| **Task type** | Binary classification (fraud vs. legitimate) |
| **Input** | Transaction features (V1–V28 PCA components, Amount, Time) |
| **Output** | Fraud probability + binary decision at a chosen threshold |
| **Training data** | 284,807 transactions, 492 fraud (0.172%) |
| **Primary challenge** | Extreme class imbalance |
| **Evaluation** | PR-AUC, precision, recall, F1, MCC, ROC-AUC |

---

## 📊 Dataset

**Source:** [Kaggle — Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

- **284,807 transactions** over two days
- **492 fraudulent transactions (0.172%)** [reference:4]
- **30 features**: V1–V28 (PCA-anonymized), `Amount`, `Time`
- **Target**: `Class` (1 = fraud, 0 = legitimate)

**Why this dataset:** It is the de facto standard for imbalanced fraud detection
research, making results directly comparable to published baselines.

**Access note:** Download from Kaggle (free account required). The CSV is ~150 MB.

---

## 🛠️ Methodology

### Class Imbalance Strategy

| Technique | How it works | When to use |
|---|---|---|
| **SMOTE** | Synthesizes new minority-class samples by interpolating between existing fraud cases | Standard starting point; used in the best-performing published results [reference:5] |
| **Class weighting** | Assigns higher loss weight to fraud samples during training | Lightweight; no data duplication |
| **Threshold tuning** | Adjusts the decision boundary away from 0.50 to optimize F1 or F2 | Post-training; aligns with business cost trade-offs  |

### Models to Compare

1. **Logistic Regression** — interpretable baseline.
2. **Random Forest** — strong tree-based baseline.
3. **XGBoost** — gradient boosting; reported **AUC-ROC 0.9956, PR-AUC 0.8633** on a related dataset .
4. **LightGBM** — best published PR-AUC (**85.7%**) on this dataset [reference:8].

### Interpretability

- **SHAP attribution** to explain which features drive fraud predictions.
- Published analysis highlights **V14, V17, V12, and V10** as the strongest
  predictors [reference:9].

---

## 📏 Evaluation Metrics

Accuracy is **not** used as a primary metric because a trivial "all legitimate"
classifier scores >99.8%.

| Metric | What it measures | Why it matters |
|---|---|---|
| **PR-AUC (AUPRC)** | Area under Precision-Recall curve | **Primary metric** for imbalanced classification; focuses on the minority class [reference:10] |
| **Precision** | Of predicted frauds, how many are real frauds | Controls false-positive friction (declining valid customers) |
| **Recall** | Of real frauds, how many are caught | Controls missed-fraud losses |
| **F1-score** | Harmonic mean of precision and recall | Balanced summary |
| **MCC** | Matthews Correlation Coefficient | Single balanced measure robust to imbalance [reference:11] |
| **ROC-AUC** | Rank-ordering across all thresholds | Complementary; useful for threshold-independent comparison [reference:12] |

**Threshold selection:** Optimize for **F2-score** (weights recall higher than
precision) because missing fraud is typically more costly than a false alarm .

---

## 🗺️ Roadmap

### Phase 1 — Setup and EDA
- [ ] Download dataset from Kaggle
- [ ] Explore class distribution, feature distributions, and correlations
- [ ] Visualize fraud vs. legitimate transaction patterns
- [ ] Check for missing values and duplicates

### Phase 2 — Baseline Models
- [ ] Train Logistic Regression baseline
- [ ] Train Random Forest baseline
- [ ] Evaluate with PR-AUC, precision, recall, F1, MCC

### Phase 3 — Imbalance Handling
- [ ] Apply SMOTE to training data
- [ ] Apply class weighting
- [ ] Compare balanced vs. imbalanced training results
- [ ] Train XGBoost and LightGBM on SMOTE-balanced data

### Phase 4 — Threshold Optimization
- [ ] Sweep decision thresholds
- [ ] Optimize for F1 and F2
- [ ] Report precision/recall at the chosen threshold

### Phase 5 — Interpretability
- [ ] Compute SHAP values for the best model
- [ ] Identify top fraud predictors
- [ ] Generate SHAP summary and dependence plots

### Phase 6 — Deployment (stretch)
- [ ] Build a Streamlit app for transaction-level prediction
- [ ] Add threshold analysis and diagnostic visualizations

---

## 🧰 Tech Stack

| Layer | Tools |
|---|---|
| **Language** | Python 3.10+ |
| **Data** | Pandas, NumPy |
| **ML** | scikit-learn, XGBoost, LightGBM |
| **Imbalance** | imbalanced-learn (SMOTE) |
| **Interpretability** | SHAP |
| **Visualization** | Matplotlib, Seaborn |
| **Deployment** | Streamlit (stretch) |
| **Environment** | Jupyter Notebook, venv/conda |

---

## 📚 References

- **Kaggle dataset**: [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) — 284,807 transactions, 0.172% fraud.
- **LightGBM + SHAP study**: *Explainable Credit Card Fraud Detection via Imbalance Mitigation and LightGBM with SHAP Attribution* — PR-AUC 85.7%, FPR 0.37% [reference:14].
- **XGBoost benchmark**: *Real-Time Credit Card Fraud Detection* — AUC-ROC 0.9956, PR-AUC 0.8633 .
- **TabConFraud**: Supervised contrastive learning on this dataset — F1 0.8125, AUPRC 0.8082, AUROC 0.9880 [reference:16].

---

## 📌 Project Status

**Current phase:** Phase 1 — Setup and EDA

This repository is under active development. The dataset, methodology, and
evaluation plan are finalized. Implementation is in progress.

---

## 👤 Author

**Lesedi Magongoa**
📍 South Africa, Gauteng

- GitHub: [@LesediM20](https://github.com/LesediM20)

---

## 📄 License

MIT License — see the `LICENSE` file for details.

---

⭐ *Built as part of an ongoing portfolio in machine learning and applied AI.*

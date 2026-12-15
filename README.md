# 🔍 FraudLens — Credit Card Fraud Detection

### An End-to-End Machine Learning Project for Detecting Fraudulent Credit Card Transactions

![Project Status](https://img.shields.io/badge/Status-Model%20Development%20Complete-success)
![Python](https://img.shields.io/badge/Python-3.x-blue)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Classification-orange)
![XGBoost](https://img.shields.io/badge/Model-XGBoost-red)

---

## 📖 Project Overview

FraudLens is a machine learning project focused on identifying potentially fraudulent credit card transactions using supervised classification techniques.

Credit card fraud detection presents a significant machine learning challenge because fraudulent transactions represent an extremely small proportion of overall transactions. This creates a highly imbalanced classification problem in which a model can achieve high accuracy while failing to identify fraudulent activity.

The project investigates different approaches to handling class imbalance, develops and compares multiple classification algorithms, and evaluates their ability to distinguish between legitimate and fraudulent transactions.

The final selected model is an **XGBoost classifier**, trained using the original training distribution and evaluated using fraud-sensitive performance metrics.

The project also includes a saved model artifact, providing the foundation for a future FastAPI-based web application.

---

## 🎯 Project Objectives

The main objectives of FraudLens are to:

- Explore and understand the characteristics of fraudulent and legitimate transactions.
- Investigate class imbalance and its impact on classification performance.
- Identify and treat duplicate records and extreme feature values.
- Engineer additional features to support model development.
- Compare multiple machine learning algorithms.
- Evaluate the impact of Random Oversampling and SMOTE.
- Select a model based on its ability to detect fraud while controlling false positives.
- Save the trained model for future integration into a web application.

---

## 📊 Dataset Overview

**Dataset:** [Credit Card Fraud Detection — Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

The dataset contains anonymised credit card transactions collected over a two-day period.

### Original dataset

| Attribute | Value |
|---|---:|
| Total transactions | 284,807 |
| Legitimate transactions | 284,315 |
| Fraudulent transactions | 492 |
| Input features | 30 |
| Target variable | Class |
| Fraud percentage | 0.172% |

### Dataset features

| Feature | Description |
|---|---|
| `Time` | Seconds elapsed between each transaction and the first transaction |
| `V1`–`V28` | Anonymised features obtained through PCA transformation |
| `Amount` | Transaction amount |
| `Class` | Target variable: 0 = Legitimate, 1 = Fraud |

The dataset contains significant class imbalance, with fraudulent transactions accounting for approximately 0.172% of the original records.

### Data cleaning

Initial investigation identified 1,081 duplicate occurrences. Exact duplicate records were removed before further analysis.

| Attribute | Before cleaning | After cleaning |
|---|---:|---:|
| Total records | 284,807 | 283,726 |
| Legitimate | 284,315 | 283,253 |
| Fraudulent | 492 | 473 |

The cleaned dataset contains 283,726 transactions, with fraudulent transactions representing approximately 0.167% of the records.

The raw dataset is not included in this repository. It can be obtained from the Kaggle source above.

---

## 🔎 Exploratory Data Analysis

The first notebook focuses on understanding the dataset, investigating transaction patterns and identifying characteristics relevant to fraud detection.

The following areas were investigated:

- Dataset structure and statistical summaries.
- Missing-value analysis.
- Duplicate transaction identification.
- Legitimate versus fraudulent transaction distribution.
- Transaction amount distributions.
- Transaction time patterns.
- Feature correlations with the target variable.
- Outlier detection and treatment.

### Key observations

- The dataset exhibits severe class imbalance.
- Transaction amounts are strongly right-skewed.
- Fraudulent transactions have a higher mean transaction amount than legitimate transactions, but a lower median.
- Transaction amount alone is insufficient to reliably distinguish fraudulent transactions.
- Several anonymised PCA features show notable relationships with the fraud target.
- Features V17, V14 and V12 have particularly strong negative correlations with the target variable.

These observations informed the subsequent feature engineering and model development stages.

---

## ⚙️ Data Preprocessing and Feature Engineering

Data preparation was performed before model training to ensure consistency across the experiments.

### 1. Duplicate removal

Exact duplicate records were removed while preserving the original class labels.

### 2. Outlier treatment

The Interquartile Range (IQR) method was applied to the transaction amount and PCA-derived features.

Extreme values were capped using the calculated lower and upper IQR boundaries rather than removing transaction records.

### 3. Feature engineering

Two additional features were created:

| Feature | Transformation | Purpose |
|---|---|---|
| `Amount_Log` | `log1p(Amount)` | Reduce the effect of transaction amount skewness |
| `Time_Hours` | `Time / 3600` | Represent transaction time in hours |

### 4. Feature selection

The final model input consists of 30 features:

- V1–V28
- Amount_Log
- Time_Hours

The original `Time`, `Amount` and `Class` columns were not used directly as model inputs.

### 5. Train-test splitting

The cleaned dataset was divided into training and testing sets using stratified sampling.

| Dataset | Records | Fraud cases |
|---|---:|---:|
| Training set | 226,980 | 378 |
| Testing set | 56,746 | 95 |

An 80:20 split was used, with `random_state=56`.

### 6. Feature scaling

StandardScaler was fitted on the training data and subsequently applied to the training and testing features.

This ensured that the test data did not influence the scaling parameters.

### 7. Class imbalance handling

Two resampling techniques were investigated:

- **Random Oversampling (ROS):** Increased the representation of the minority fraud class by randomly duplicating existing fraud observations.
- **SMOTE:** Generated synthetic minority-class observations using interpolation between existing fraud samples.

Both techniques were applied exclusively to the training data.

The original training distribution was retained as a separate experimental approach.

---

## 🤖 Model Development

Five classification algorithms were trained and evaluated.

| Model | Description |
|---|---|
| Logistic Regression | Baseline linear classification algorithm |
| Decision Tree | Tree-based classification algorithm |
| Random Forest | Ensemble of decision trees |
| K-Nearest Neighbors (KNN) | Distance-based classification algorithm |
| XGBoost | Gradient-boosted decision tree ensemble |

### Experimental approach

Each algorithm was evaluated using three training approaches:

1. Original training data.
2. Random Oversampling.
3. SMOTE.

This produced 15 model configurations for comparison.

The testing dataset remained unchanged across all experiments to ensure a consistent evaluation.

---

## 📏 Model Evaluation Metrics

Because fraud detection involves highly imbalanced data, accuracy alone is insufficient for evaluating model performance.

The following metrics were used:

| Metric | Purpose |
|---|---|
| Accuracy | Measures overall classification correctness |
| Precision | Measures how many predicted fraudulent transactions were actually fraudulent |
| Recall | Measures how many actual fraudulent transactions were successfully detected |
| F1-score | Balances precision and recall |
| ROC-AUC | Measures the model's ability to distinguish between classes across classification thresholds |
| PR-AUC | Evaluates the precision-recall trade-off, particularly important for minority-class detection |

The precision-recall curve and its area under the curve were particularly important when comparing models because of the extreme class imbalance.

---

## 🏆 Model Comparison and Selection

After evaluating all 15 configurations, the original-data XGBoost model achieved the highest F1-score.

### Best-performing model configurations

| Model | Training approach | F1-score |
|---|---|---:|
| XGBoost | Original Data | **0.8555** |
| KNN | Original Data | 0.8457 |
| Random Forest | Original Data | 0.8214 |
| Logistic Regression | Original Data | 0.7907 |
| Decision Tree | Original Data | 0.7857 |

### Why XGBoost?

XGBoost was selected because it achieved the highest F1-score among the 15 evaluated configurations while also demonstrating strong precision, recall and PR-AUC performance.

The experiments also demonstrated that oversampling does not automatically improve overall classification performance.

Although Random Oversampling and SMOTE increased fraud recall for several algorithms, they sometimes resulted in substantially lower precision and F1-scores due to increased false-positive predictions.

The original-data XGBoost configuration provided the strongest overall balance for this experiment.

---

## 📈 Final Model Performance

**Selected model:** XGBoost — Original Training Data

The final model was evaluated on the untouched test set containing 56,746 transactions, including 95 fraudulent transactions.

### Performance metrics

| Metric | Score |
|---|---:|
| Accuracy | 99.96% |
| Precision | 94.87% |
| Recall | 77.89% |
| F1-score | 85.55% |
| ROC-AUC | 98.31% |
| PR-AUC | 84.77% |

### Confusion Matrix

| Actual / Predicted | Legitimate | Fraud |
|---|---:|---:|
| Legitimate | 56,647 | 4 |
| Fraud | 21 | 74 |

### Interpretation

- **74 fraudulent transactions** were correctly identified.
- **21 fraudulent transactions** were incorrectly classified as legitimate.
- **4 legitimate transactions** were incorrectly flagged as fraudulent.
- **56,647 legitimate transactions** were correctly classified.

The model achieved 94.87% precision, indicating that most transactions classified as fraudulent were genuinely fraudulent within the test set.

Its recall of 77.89% indicates that approximately 78% of actual fraudulent transactions were detected.

These results demonstrate the importance of evaluating fraud detection models beyond overall accuracy.

### Feature Importance

The XGBoost feature importance analysis identified the following leading predictors:

| Feature | Importance |
|---|---:|
| V17 | 0.4983 |
| V14 | 0.0914 |
| V7 | 0.0731 |
| V9 | 0.0616 |
| V16 | 0.0321 |

V17 contributed the largest share of the model's reported feature importance.

The V1–V28 features are anonymised PCA-derived components, so their original financial meanings cannot be directly inferred from these importance scores.

Feature importance represents the model's use of features, not causation.

---

## 💾 Model Saving and Validation

The selected XGBoost model was saved using Joblib.

The saved model artifact includes:

- Trained XGBoost classifier.
- Fitted StandardScaler.
- Required feature column names.
- Model identification information.
- Training approach information.

**Model file:**

`models/credit_card_fraud_detection_model.pkl`

The saved artifact was subsequently loaded and tested to verify that the model and preprocessing components could be recovered successfully.

Sample prediction tests included:

- A legitimate transaction correctly classified as legitimate.
- A fraudulent transaction correctly classified as fraudulent, with a predicted fraud probability of 0.9774.

These sample predictions demonstrate successful model loading and inference, but do not replace the overall test-set evaluation.

---

## 🧰 Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Manipulation | Pandas, NumPy |
| Machine Learning | Scikit-learn, XGBoost |
| Imbalance Handling | Imbalanced-learn |
| Data Visualisation | Matplotlib, Seaborn |
| Model Persistence | Joblib |
| Development Environment | Jupyter Notebook |
| Version Control | Git, GitHub |
| Planned Backend | FastAPI |
| Planned Frontend | HTML, CSS, JavaScript |

---

## 📁 Project Structure

```text
FraudLens/
│
├── data/
│
├── models/
│   └── credit_card_fraud_detection_model.pkl
│
├── notebooks/
│   ├── 01_EDA.ipynb
│   └── 02_Model_Development_and_Evaluation.ipynb
│
├── .gitignore
├── requirements.txt
└── README.md
```

**Note:** The local `data/` directory and Python virtual environment are excluded from version control. The dataset must be obtained separately from Kaggle.

---

## 🚀 Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/LesediM20/FraudLens-.git
```

### 2. Navigate to the project directory

```bash
cd FraudLens-
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Obtain the dataset

Download the Credit Card Fraud Detection dataset from Kaggle:

https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

Place the downloaded CSV inside the local `data/` directory.

### 6. Run the notebooks

Start Jupyter Notebook:

```bash
jupyter notebook
```

Execute the notebooks in the following order:

1. `01_EDA.ipynb`
2. `02_Model_Development_and_Evaluation.ipynb`

The saved model artifact is available in the `models/` directory.

---

## 🗺️ Project Roadmap

### Phase 1 — Data Exploration and Preparation

- [x] Dataset inspection and statistical analysis
- [x] Missing-value investigation
- [x] Duplicate detection and removal
- [x] Class distribution analysis
- [x] Transaction amount and time analysis
- [x] Correlation analysis
- [x] Outlier detection and treatment
- [x] Feature engineering
- [x] Data scaling and train-test splitting

### Phase 2 — Model Development and Evaluation

- [x] Logistic Regression
- [x] Decision Tree
- [x] Random Forest
- [x] K-Nearest Neighbors
- [x] XGBoost
- [x] Random Oversampling
- [x] SMOTE
- [x] Model comparison across 15 configurations
- [x] Final model selection
- [x] Classification report and confusion matrix
- [x] ROC and precision-recall analysis
- [x] Feature importance analysis

### Phase 3 — Model Persistence

- [x] Save selected model using Joblib
- [x] Save fitted scaler and feature configuration
- [x] Reload saved model
- [x] Validate sample predictions

### Phase 4 — Web Application Development

- [ ] Develop FastAPI backend
- [ ] Integrate the saved XGBoost model
- [ ] Build a transaction prediction interface
- [ ] Display fraud probabilities and classification results
- [ ] Develop a transaction history feature
- [ ] Build a professional FraudLens dashboard

### Phase 5 — Future Enhancements

- [ ] Add additional model diagnostics
- [ ] Investigate decision-threshold optimisation
- [ ] Explore model explainability techniques
- [ ] Improve prediction input validation
- [ ] Add automated testing
- [ ] Prepare application deployment

---

## ⚠️ Current Model Input Limitation

The selected model was trained using anonymised PCA-derived features (V1–V28), together with engineered transaction amount and time features.

Consequently, the current model expects transactions in the same prepared feature format used during training.

It cannot directly process an ordinary card number or raw banking transaction details and independently generate the anonymised PCA features.

The planned web application will initially provide predictions using the model's required feature inputs.

---

## 👤 Author

**Lesedi Magongoa**

Machine Learning | Data Science | Artificial Intelligence | Software Development

📍 South Africa

- GitHub: [@LesediM20](https://github.com/LesediM20)
- Project Repository: [FraudLens](https://github.com/LesediM20/FraudLens-)

---

## 📄 License

License information will be added when the repository's licensing terms are finalised.

---

⭐ **FraudLens — Exploring machine learning approaches to identifying fraudulent financial transactions.**

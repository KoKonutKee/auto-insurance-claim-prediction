# Auto Insurance Claim Prediction & Risk Modeling

## 📌 Project Overview
This project focuses on predicting the likelihood of auto insurance claims using policyholder demographics, vehicle specifications, and historical policy data. Built from an actuarial and data science perspective, the workflow emphasizes rigorous data validation, target leakage prevention, class imbalance handling, and multi-model benchmarking to support underwriting and risk pricing decisions.

## 🎯 Business Objectives
* **Risk Identification:** Accurately classify high-risk policies prone to filing claims to optimize underwriting criteria.
* **Leakage Prevention:** Audit feature definitions to prevent post-event target leakage, ensuring the model remains valid for real-world deployment prior to claim occurrence.
* **Model Benchmarking:** Compare traditional actuarial statistical models (GLMs) against modern machine learning classifiers to evaluate trade-offs between interpretability and predictive power.

## 🛠️ Tech Stack
* **Language:** Python / R *(keep whichever primary language you used for this repo)*
* **Data Manipulation & Analysis:** `pandas`, `numpy` (or `dplyr`, `tidyverse`)
* **Machine Learning & Modeling:** `scikit-learn`, `statsmodels` (GLM, Random Forest, Gradient Boosting, SVM)
* **Visualization:** `matplotlib`, `seaborn` (or `ggplot2`)

## 🔄 End-to-End Methodology

### 1. Exploratory Data Analysis (EDA) & Data Hygiene
* Inspected feature distributions, missing values, and categorical cardinality across policyholder and vehicle attributes.
* Identified severe **class imbalance** typical of insurance claim datasets, guiding the selection of evaluation metrics beyond raw accuracy.

### 2. Feature Engineering & Target Leakage Audit
* **Leakage Removal:** Audited features to detect and drop variables containing post-claim or outcome-dependent information that would artificially inflate validation scores.
* **Preprocessing:** Applied appropriate encoding for categorical risk factors and feature scaling where required for distance- and margin-based algorithms.

### 3. Imbalance Handling & Modeling Pipeline
* Addressed class imbalance using stratified splitting and class-weighting / resampling strategies within the training pipeline (strictly isolated from test data to prevent data leakage).
* Benchmarked four distinct modeling families:
  1. **Generalized Linear Model (GLM):** Industry-standard actuarial baseline offering high interpretability for risk factor relativities.
  2. **Random Forest:** Ensemble tree-based model capturing non-linear feature interactions.
  3. **Gradient Boosting:** Sequential boosting framework optimized for tabular classification performance.
  4. **Support Vector Machine (SVM):** Margin-based classifier evaluated for complex decision boundaries.

### 4. Evaluation & Model Selection
* Evaluated models using **ROC-AUC**, **Precision-Recall AUC**, **F1-Score**, and **Recall (Sensitivity)** to prioritize catching actual claims while controlling false-positive underwriting rejections.

## 📊 Key Results & Insights
| Model | ROC-AUC | Recall (Claim Class) | Precision | F1-Score | Key Takeaway |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Generalized Linear Model (GLM)** | `[0.XX]` | `[0.XX]` | `[0.XX]` | `[0.XX]` | Strong interpretable baseline; clear risk factor coefficients |
| **Random Forest** | `[0.XX]` | `[0.XX]` | `[0.XX]` | `[0.XX]` | Captures non-linear interactions; robust against outliers |
| **Gradient Boosting** | `[0.XX]` | `[0.XX]` | `[0.XX]` | `[0.XX]` | Top overall discriminatory power (`[Best AUC/F1]`) |
| **Support Vector Machine (SVM)** | `[0.XX]` | `[0.XX]` | `[0.XX]` | `[0.XX]` | Competitive margin separation after feature scaling |

*(Note: Replace `[0.XX]` placeholders with your exact test-set metrics.)*

### 💡 Actuarial & Business Takeaways
* **Top Risk Drivers:** `[e.g., Policy tenure, vehicle age, prior claim history, and region]` emerged as the strongest predictors of claim frequency.
* **Leakage Impact:** Removing leaky variables caused an expected drop in raw validation scores, resulting in a realistic, production-ready risk model.
* **Deployment Trade-off:** While **Gradient Boosting** achieved superior predictive lift, **GLM** remains valuable for regulatory pricing transparency and explaining rate adjustments to stakeholders.

## 📂 Repository Structure
```text
├── data/                   # Dataset link or sample schema (raw data excluded if restricted)
├── notebooks/              # Step-by-step EDA, leakage audit, and modeling notebooks
├── src/                    # Reusable preprocessing and evaluation scripts (optional)
├── outputs/                # Confusion matrices, ROC curves, and feature importance plots
└── README.md               # Project documentation

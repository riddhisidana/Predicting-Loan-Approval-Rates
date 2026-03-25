# 🏦 Loan Approval Prediction — Universal Bank

> **HST-105 | Business Analytics** · Riddhi Sidana (23322023)

A production-style ML pipeline that automates personal loan approval decisions for a mid-sized US bank — built with fairness, compliance, and business impact at its core.

---

## 🎯 Problem Statement

Universal Bank faces growing competitive pressure from online lenders offering instant automated approvals. This project builds a predictive model trained on **5,000 historical loan decisions** to replicate and automate the human approval process — while ensuring **regulatory compliance with the Equal Credit Opportunity Act (ECOA)**.

---

## 📦 Dataset

| Property | Details |
|---|---|
| **Source** | UniversalBank (Synthetic · Cytel Inc., 2005) |
| **Shape** | 5,000 rows × 14 features |
| **Target** | `Personal Loan` (Binary: Approved / Rejected) |
| **Class Balance** | 9.6% Approved · 90.4% Rejected |
| **Missing Values** | None |

**Key Features:** Income, CCAvg (Credit Card Avg Spend), Family Size, Education, Mortgage, CD Account, Online Banking, Securities Account

---

## ⚙️ Pipeline Overview

```
Raw Data → ECOA Compliance Check → EDA → Preprocessing
         → SMOTE (Imbalance Handling) → Model Training
         → Threshold Tuning → Fairness Audit → Fair Model
```

### Preprocessing Highlights
- **Dropped:** `ID` (identifier), `ZIP Code` (redlining risk), `Age` (ECOA-protected; high collinearity with `Experience`)
- **Encoded:** `Education` and `Family` as dummy variables
- **Scaled:** Numeric features with `StandardScaler` (for LR, SVM, KNN)
- **Balanced:** Training set via **SMOTE** to address 9.6% minority class

---

## 🤖 Models Trained & Compared

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
|---|---|---|---|---|---|
| **LightGBM** ✅ | 0.957 | 0.699 | **0.969** | **0.812** | **0.995** |
| XGBoost | 0.955 | 0.695 | 0.948 | 0.802 | 0.992 |
| Random Forest | 0.951 | 0.677 | 0.938 | 0.786 | 0.986 |
| Decision Tree | 0.946 | 0.667 | 0.875 | 0.757 | 0.914 |
| SVM | 0.915 | 0.532 | 0.948 | 0.682 | 0.971 |
| KNN | 0.911 | 0.523 | 0.833 | 0.643 | 0.936 |
| Logistic Regression | 0.898 | 0.482 | 0.823 | 0.608 | 0.934 |

> **Why not accuracy?** With a 90.4% majority class, a naive model achieves 90% accuracy by predicting "No Loan" every time. Recall and ROC-AUC are the meaningful metrics here.

**Winner: LightGBM** — highest ROC-AUC (0.9949) with strong recall, minimizing false negatives (eligible customers wrongly rejected).

---

## 🔧 Optimizations Applied

- **Threshold Tuning** on LightGBM → improved F1 score post-training
- **Feature Importance (SHAP):** Top drivers — `CCAvg`, `Income`, `Experience`
- **ROC Curves** plotted for all 7 models for comparative evaluation

---

## ⚖️ Fairness & ECOA Compliance

| Protected Attribute | Finding |
|---|---|
| **Age** | Uniform approval rates (0.082–0.089) — model is fair ✅ |
| **Education** | Original model biased — undergrads had only ~3% approval rate ⚠️ |

### Fairness Interventions (within-dataset only)
1. `class_weight='balanced'` in LightGBM, XGBoost, Random Forest
2. Regularization (`reg_lambda`, `reg_alpha`) to reduce dependency on income-correlated features
3. SMOTE to prevent majority-class dominance

**Result:** Undergrad approval rate rose from **~3% → ~17%**, narrowing the education-level disparity significantly.

---

## 🛠 Tech Stack

![Python](https://img.shields.io/badge/Python-3.10-blue?logo=python)
![LightGBM](https://img.shields.io/badge/LightGBM-Gradient%20Boosting-green)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange?logo=scikit-learn)
![SHAP](https://img.shields.io/badge/SHAP-Explainability-purple)
![imbalanced-learn](https://img.shields.io/badge/imbalanced--learn-SMOTE-red)
![Pandas](https://img.shields.io/badge/Pandas-Data-lightgrey?logo=pandas)
![Matplotlib](https://img.shields.io/badge/Matplotlib-Viz-blue)

---

## 📁 Repository Structure

```
loan-approval/
├── data/
│   └── UniversalBank.csv
├── notebooks/
│   └── loan_approval_analysis.ipynb
├── reports/
│   ├── Step-1_Understanding_the_Case.pdf
│   └── Step-3_Report.pdf
└── README.md
```

---

## 💡 Key Takeaways

- Real-world ML isn't just about accuracy — **fairness, compliance, and business context** matter equally
- SMOTE + threshold tuning together outperform either technique alone on imbalanced data
- SHAP-based explainability bridges the gap between model performance and stakeholder trust
- Proxy bias (income/education correlation) can persist even after removing protected features directly

---

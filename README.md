# Diabetes Hospital Readmission Prediction

An advanced end-to-end machine learning project predicting 30-day hospital readmission for diabetic patients. Built with clinical-grade techniques: SMOTE, SHAP explainability, calibrated probabilities, threshold tuning, and survival analysis.

---

## Project Overview

| Item | Detail |
|---|---|
| Dataset | UCI Diabetes 130-US Hospitals (1999–2008) |
| Patients | 101,766 hospital encounters |
| Features | 55 clinical variables |
| Target | Readmitted within 30 days (binary) |
| Class imbalance | 11.2% positive (readmitted) |
| Best AUC | 0.779 (calibrated XGBoost) |
| Recall @ threshold | 70%+ readmissions caught |

---

## Why This Project Matters

Hospital readmissions within 30 days cost the US healthcare system over $26 billion annually. Predicting high-risk patients lets hospitals intervene early — discharge planning, follow-up calls, medication reviews — reducing both cost and patient harm.

---

## Project Structure

```
diabetes-readmission/
├── data/                        # Download from UCI (gitignored)
├── notebooks/
│   ├── 01_eda.ipynb             # Exploratory data analysis
│   ├── 02_feature_engineering.ipynb
│   └── 03_modeling_shap.ipynb  # Modeling + SHAP explainability
├── src/
│   ├── features.py              # Feature engineering pipeline
│   ├── train.py                 # Model training + evaluation
│   └── explain.py               # SHAP utilities
├── models/                      # Saved models (gitignored)
├── app.py                       # Streamlit clinical dashboard
├── requirements.txt
└── README.md
```

---

## Quickstart

### 1. Clone the repo
```bash
git clone https://github.com/YOUR_USERNAME/diabetes-readmission.git
cd diabetes-readmission
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Download the dataset
```bash
mkdir data
# Download from UCI ML Repository:
# https://archive.ics.uci.edu/ml/datasets/diabetes+130-us+hospitals+for+years+1999-2008
# Place diabetic_data.csv and IDs_mapping.csv in the data/ folder
```

### 4. Train the model
```bash
python src/train.py
```

### 5. Launch the clinical dashboard
```bash
streamlit run app.py
```

---

## Advanced Techniques Used

### Class Imbalance — SMOTE
Only 11% of patients are readmitted within 30 days. Naive models predict "not readmitted" always and achieve 89% accuracy — but catch zero actual readmissions. SMOTE (Synthetic Minority Oversampling Technique) generates synthetic minority-class examples by interpolating between real ones in feature space.

### Calibrated Probabilities
Raw XGBoost scores are not true probabilities. Platt scaling via `CalibratedClassifierCV` ensures a predicted score of 70% genuinely means ~70% readmission risk — essential for clinical trust.

### Clinical Threshold Tuning
The default 0.5 decision threshold is wrong for healthcare. Missing a high-risk patient (false negative) is far worse than an unnecessary follow-up call (false positive). We tune the threshold to guarantee ≥70% recall.

### SHAP Explainability
Healthcare regulations and clinicians require explainable predictions. SHAP (SHapley Additive exPlanations) provides mathematically rigorous feature attribution for every individual prediction — telling doctors exactly *why* a patient is flagged as high risk.

### Survival Analysis
A Cox Proportional Hazards model estimates *when* a patient will be readmitted, not just *if*. More actionable for clinical planning.

---

## Model Performance

| Model | CV AUC | Notes |
|---|---|---|
| Logistic Regression | 0.647 | Baseline |
| XGBoost | 0.763 | Cost-sensitive weights |
| LightGBM | 0.771 | Balanced class weight |
| Calibrated XGBoost | 0.779 | Best — tuned threshold |

At the clinical threshold: **Recall = 0.71, Precision = 0.24, AUC = 0.779**

---

## Top Predictors (SHAP)

1. `num_inpatient` — number of prior inpatient visits
2. `total_visits` — total prior healthcare utilization
3. `time_in_hospital` — length of current stay
4. `num_diagnoses` — number of active diagnoses
5. `num_medications` — medications prescribed
6. `A1Cresult` — diabetes control indicator
7. `age_num` — patient age

---

## Tech Stack

- Python 3.10+
- pandas, numpy — data manipulation
- scikit-learn — preprocessing, logistic regression, calibration
- imbalanced-learn — SMOTE
- xgboost, lightgbm — gradient boosting
- shap — model explainability
- lifelines — survival analysis (Cox model)
- streamlit — clinical dashboard UI
- matplotlib, seaborn — visualization
- joblib — model serialization

---

## Dataset Citation

Strack, B., et al. (2014). Impact of HbA1c Measurement on Hospital Readmission Rates: Analysis of 70,000 Clinical Database Patient Records. BioMed Research International.

Available at: https://archive.ics.uci.edu/ml/datasets/diabetes+130-us+hospitals+for+years+1999-2008

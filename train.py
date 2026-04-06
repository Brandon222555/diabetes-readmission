"""
src/train.py
=============
Full training pipeline:
  load → engineer features → SMOTE → train → calibrate → tune threshold → save

Usage:
    python src/train.py
"""

import os
import sys
import warnings
import numpy as np
import pandas as pd
import joblib
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    roc_auc_score, precision_recall_curve,
    classification_report, confusion_matrix
)
from imblearn.over_sampling import SMOTE
import xgboost as xgb
import lightgbm as lgb

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.features import engineer_features, get_X_y


# ─────────────────────────────────────────────
# 1. LOAD & ENGINEER
# ─────────────────────────────────────────────

def load_and_prepare(path='data/diabetic_data.csv'):
    print("Loading data...")
    df = pd.read_csv(path, na_values='?')
    print(f"  Raw shape: {df.shape}")

    print("Engineering features...")
    df_feat = engineer_features(df)
    X, y = get_X_y(df_feat)
    print(f"  Feature shape: {X.shape}")
    print(f"  Positive rate: {y.mean():.3f} ({y.sum()} readmissions)")
    return X, y


# ─────────────────────────────────────────────
# 2. SMOTE BALANCING
# ─────────────────────────────────────────────

def apply_smote(X_train, y_train):
    print("\nApplying SMOTE...")
    sm = SMOTE(random_state=42, k_neighbors=5)
    X_res, y_res = sm.fit_resample(X_train, y_train)
    print(f"  Before: {dict(zip(*np.unique(y_train, return_counts=True)))}")
    print(f"  After:  {dict(zip(*np.unique(y_res, return_counts=True)))}")
    return X_res, y_res


# ─────────────────────────────────────────────
# 3. CROSS-VALIDATED TRAINING
# ─────────────────────────────────────────────

def evaluate_models(X_train, y_train):
    print("\nCross-validating models (5-fold stratified)...")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # Logistic Regression baseline
    lr = LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42)
    lr_scores = cross_val_score(lr, X_train, y_train, cv=skf, scoring='roc_auc')
    print(f"  Logistic Regression AUC: {lr_scores.mean():.4f} ± {lr_scores.std():.4f}")

    # XGBoost
    neg, pos = np.bincount(y_train)
    xgb_clf = xgb.XGBClassifier(
        n_estimators=500, learning_rate=0.05, max_depth=5,
        subsample=0.8, colsample_bytree=0.8,
        scale_pos_weight=neg / pos,
        eval_metric='auc', random_state=42, verbosity=0
    )
    xgb_scores = cross_val_score(xgb_clf, X_train, y_train, cv=skf, scoring='roc_auc')
    print(f"  XGBoost AUC:             {xgb_scores.mean():.4f} ± {xgb_scores.std():.4f}")

    # LightGBM
    lgb_clf = lgb.LGBMClassifier(
        n_estimators=500, learning_rate=0.05, num_leaves=63,
        class_weight='balanced', random_state=42, verbose=-1
    )
    lgb_scores = cross_val_score(lgb_clf, X_train, y_train, cv=skf, scoring='roc_auc')
    print(f"  LightGBM AUC:            {lgb_scores.mean():.4f} ± {lgb_scores.std():.4f}")

    return lr, xgb_clf, lgb_clf


# ─────────────────────────────────────────────
# 4. FIT, CALIBRATE, TUNE THRESHOLD
# ─────────────────────────────────────────────

def fit_and_calibrate(xgb_clf, X_train, y_train, X_test, y_test,
                      target_recall=0.70):
    print("\nFitting XGBoost on full training set...")
    xgb_clf.fit(X_train, y_train)

    print("Calibrating probabilities (Platt scaling)...")
    calibrated = CalibratedClassifierCV(xgb_clf, method='sigmoid', cv='prefit')
    calibrated.fit(X_train, y_train)

    # Evaluate on test set
    y_proba = calibrated.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, y_proba)
    print(f"  Calibrated AUC on test set: {auc:.4f}")

    # Find threshold for target recall
    prec, rec, thresholds = precision_recall_curve(y_test, y_proba)
    # Find lowest threshold that still achieves target_recall
    valid = np.where(rec >= target_recall)[0]
    if len(valid) == 0:
        idx = np.argmax(rec)
    else:
        idx = valid[-1]  # highest threshold still meeting recall
    best_threshold = float(thresholds[idx]) if idx < len(thresholds) else 0.5

    y_pred = (y_proba >= best_threshold).astype(int)
    print(f"\nAt threshold {best_threshold:.3f}:")
    print(f"  Recall:    {rec[idx]:.3f}  (catching {rec[idx]*100:.0f}% of readmissions)")
    print(f"  Precision: {prec[idx]:.3f}")
    print(f"\nClassification report:")
    print(classification_report(y_test, y_pred, target_names=['Not readmitted', 'Readmitted <30d']))
    print("Confusion matrix:")
    print(confusion_matrix(y_test, y_pred))

    return calibrated, best_threshold


# ─────────────────────────────────────────────
# 5. SAVE MODELS
# ─────────────────────────────────────────────

def save_models(calibrated_model, threshold, feature_names, model_dir='models'):
    os.makedirs(model_dir, exist_ok=True)
    joblib.dump(calibrated_model,       os.path.join(model_dir, 'xgb_calibrated.pkl'))
    joblib.dump(threshold,              os.path.join(model_dir, 'threshold.pkl'))
    joblib.dump(list(feature_names),    os.path.join(model_dir, 'feature_names.pkl'))
    print(f"\nModels saved to {model_dir}/")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def main():
    X, y = load_and_prepare()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    X_train_sm, y_train_sm = apply_smote(X_train, y_train)

    lr, xgb_clf, lgb_clf = evaluate_models(X_train_sm, y_train_sm)

    calibrated, threshold = fit_and_calibrate(
        xgb_clf, X_train_sm, y_train_sm, X_test, y_test, target_recall=0.70
    )

    save_models(calibrated, threshold, X.columns)

    print("\nTraining complete. Run: streamlit run app.py")


if __name__ == '__main__':
    main()

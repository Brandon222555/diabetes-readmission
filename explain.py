"""
src/explain.py
===============
SHAP explainability utilities for the diabetes readmission model.

Usage:
    python src/explain.py
"""

import os
import sys
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    import shap
except ImportError:
    raise ImportError("Run: pip install shap")


def load_model_and_data(model_dir='models', data_path='data/diabetic_data.csv'):
    from src.features import engineer_features, get_X_y
    from sklearn.model_selection import train_test_split

    model     = joblib.load(os.path.join(model_dir, 'xgb_calibrated.pkl'))
    features  = joblib.load(os.path.join(model_dir, 'feature_names.pkl'))

    df = pd.read_csv(data_path, na_values='?')
    df_feat = engineer_features(df)
    X, y = get_X_y(df_feat)
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    return model, X_test, y_test, features


def build_shap_explainer(model, X_sample, model_dir='models'):
    """Build and cache SHAP TreeExplainer."""
    cache_path = os.path.join(model_dir, 'shap_explainer.pkl')
    if os.path.exists(cache_path):
        print("Loading cached SHAP explainer...")
        return joblib.load(cache_path)

    print("Building SHAP TreeExplainer (this may take a minute)...")
    base_model = model.calibrated_classifiers_[0].estimator
    explainer  = shap.TreeExplainer(base_model)
    joblib.dump(explainer, cache_path)
    print(f"SHAP explainer saved to {cache_path}")
    return explainer


def plot_global_importance(explainer, X_sample, top_n=15, save_path=None):
    """Global SHAP summary bar plot."""
    print("Computing SHAP values for global importance...")
    shap_values = explainer.shap_values(X_sample)

    plt.figure(figsize=(10, 7))
    shap.summary_plot(
        shap_values, X_sample,
        plot_type='bar', max_display=top_n, show=False
    )
    plt.title(f'Top {top_n} features by mean absolute SHAP value')
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved to {save_path}")
    plt.show()
    return shap_values


def plot_beeswarm(explainer, X_sample, top_n=15, save_path=None):
    """SHAP beeswarm plot — shows direction and magnitude."""
    shap_values = explainer.shap_values(X_sample)
    plt.figure(figsize=(10, 8))
    shap.summary_plot(shap_values, X_sample, max_display=top_n, show=False)
    plt.title('SHAP beeswarm — feature impact direction')
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def explain_single_patient(explainer, X_test, patient_idx=0):
    """Generate a force plot for a single patient."""
    shap_values = explainer.shap_values(X_test)
    print(f"\nExplaining patient #{patient_idx}:")
    print(f"  Top features pushing risk UP:")
    sv = shap_values[patient_idx]
    feature_names = X_test.columns.tolist()
    pairs = sorted(zip(sv, feature_names), reverse=True)
    for val, feat in pairs[:5]:
        direction = "UP" if val > 0 else "DOWN"
        print(f"    {feat:<35} {direction}  ({val:+.4f})")

    shap.force_plot(
        explainer.expected_value,
        shap_values[patient_idx],
        X_test.iloc[patient_idx],
        matplotlib=True,
        show=True
    )


def run_survival_analysis(data_path='data/diabetic_data.csv'):
    """Cox proportional hazards model for time-to-readmission."""
    try:
        from lifelines import CoxPHFitter
    except ImportError:
        print("Install lifelines: pip install lifelines")
        return

    from src.features import engineer_features
    df = pd.read_csv(data_path, na_values='?')
    df_feat = engineer_features(df)

    surv_cols = [
        'time_in_hospital', 'target',
        'num_medications', 'num_diagnoses',
        'age_num', 'total_visits', 'A1Cresult'
    ]
    surv_df = df_feat[surv_cols].dropna().copy()
    surv_df = surv_df.rename(columns={
        'time_in_hospital': 'duration',
        'target': 'event'
    })

    print("\nFitting Cox Proportional Hazards model...")
    cph = CoxPHFitter()
    cph.fit(surv_df, duration_col='duration', event_col='event')
    cph.print_summary()

    print("\nPlotting survival curves by medication count...")
    cph.plot_partial_effects_on_outcome(
        covariates='num_medications',
        values=[5, 15, 25],
        cmap='coolwarm'
    )
    plt.title('Survival curves — effect of medication count')
    plt.show()

    return cph


if __name__ == '__main__':
    os.makedirs('outputs', exist_ok=True)

    model, X_test, y_test, features = load_model_and_data()

    X_sample = X_test.sample(500, random_state=42)

    explainer  = build_shap_explainer(model, X_sample)
    shap_vals  = plot_global_importance(
        explainer, X_sample, save_path='outputs/shap_global.png'
    )
    plot_beeswarm(explainer, X_sample, save_path='outputs/shap_beeswarm.png')
    explain_single_patient(explainer, X_test, patient_idx=42)
    run_survival_analysis()

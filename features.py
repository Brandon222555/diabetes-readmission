"""
src/features.py
================
Feature engineering pipeline for the diabetes readmission dataset.
"""

import pandas as pd
import numpy as np


# ─────────────────────────────────────────────
# ICD-9 diagnosis code grouping
# ─────────────────────────────────────────────

def map_icd9(code):
    """Map raw ICD-9 code to clinical category."""
    if pd.isna(code):
        return 'Unknown'
    code = str(code)
    if code.startswith('V') or code.startswith('E'):
        return 'External'
    try:
        c = float(code)
        if 390 <= c <= 459 or c == 785:  return 'Circulatory'
        if 460 <= c <= 519 or c == 786:  return 'Respiratory'
        if 520 <= c <= 579 or c == 787:  return 'Digestive'
        if 250 <= c <= 250.99:           return 'Diabetes'
        if 800 <= c <= 999:              return 'Injury'
        if 710 <= c <= 739:              return 'Musculoskeletal'
        if 580 <= c <= 629:              return 'Genitourinary'
        if 140 <= c <= 239:              return 'Neoplasm'
        return 'Other'
    except ValueError:
        return 'Other'


# ─────────────────────────────────────────────
# Main feature engineering function
# ─────────────────────────────────────────────

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Full feature engineering pipeline.

    Parameters
    ----------
    df : raw DataFrame loaded from diabetic_data.csv

    Returns
    -------
    df_feat : engineered feature DataFrame (no target column)
    """
    df = df.copy()

    # --- Drop useless / high-missing columns ---
    drop_cols = [
        'encounter_id', 'patient_nbr',
        'examide', 'citoglipton',   # near-zero variance
        'weight',                    # 97% missing
        'payer_code',                # 40% missing, not clinical
        'medical_specialty',         # 50% missing
    ]
    df = df.drop(columns=drop_cols, errors='ignore')

    # --- Target variable ---
    df['target'] = (df['readmitted'] == '<30').astype(int)
    df = df.drop(columns=['readmitted'])

    # --- Replace '?' with NaN ---
    df = df.replace('?', np.nan)

    # --- Age: convert band to numeric midpoint ---
    age_map = {
        '[0-10)': 5,  '[10-20)': 15, '[20-30)': 25, '[30-40)': 35,
        '[40-50)': 45, '[50-60)': 55, '[60-70)': 65, '[70-80)': 75,
        '[80-90)': 85, '[90-100)': 95
    }
    df['age_num'] = df['age'].map(age_map)
    df = df.drop(columns=['age'])

    # --- A1C result: ordinal encoding (clinical risk order) ---
    a1c_map = {'None': 0, 'Norm': 1, '>7': 2, '>8': 3}
    df['A1Cresult'] = df['A1Cresult'].map(a1c_map).fillna(0).astype(int)

    # --- Insulin: ordinal encoding ---
    insulin_map = {'No': 0, 'Steady': 1, 'Up': 2, 'Down': 2}
    df['insulin'] = df['insulin'].map(insulin_map).fillna(0).astype(int)

    # --- Medication change flag ---
    df['any_change'] = (df['change'] == 'Ch').astype(int)
    df = df.drop(columns=['change'])

    # --- Aggregate utilization features ---
    df['total_visits'] = (
        df['number_outpatient'] +
        df['number_emergency'] +
        df['number_inpatient']
    )
    df['high_utilizer'] = (df['total_visits'] >= 3).astype(int)

    # --- ICD-9 diagnosis grouping ---
    for col in ['diag_1', 'diag_2', 'diag_3']:
        df[col + '_group'] = df[col].apply(map_icd9)
        df = df.drop(columns=[col])

    # --- Has diabetes as primary diagnosis ---
    df['primary_diabetes'] = (df['diag_1_group'] == 'Diabetes').astype(int)

    # --- Admission type simplification ---
    # 1=Emergency, 2=Urgent, 3=Elective — group rest as Other
    df['admission_emergency'] = (df['admission_type_id'] == 1).astype(int)
    df['admission_urgent']    = (df['admission_type_id'] == 2).astype(int)

    # --- Fill remaining missing values ---
    cat_cols = df.select_dtypes('object').columns
    for col in cat_cols:
        df[col] = df[col].fillna('Unknown')

    num_cols = df.select_dtypes(include=[np.number]).columns
    for col in num_cols:
        df[col] = df[col].fillna(df[col].median())

    # --- One-hot encode remaining categoricals ---
    remaining_cats = df.select_dtypes('object').columns.tolist()
    df = pd.get_dummies(df, columns=remaining_cats, drop_first=True)

    return df


def get_X_y(df_feat: pd.DataFrame):
    """Split engineered DataFrame into features and target."""
    y = df_feat['target']
    X = df_feat.drop(columns=['target'])
    return X, y

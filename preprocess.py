"""
preprocess.py
────────────────────────────────────────────────────────
Step 2 of the ML pipeline:
  • Load raw data (CSV or Excel)
  • Handle missing values
  • Encode categorical variables
  • Normalize / standardize numerical features
  • Return clean X, y arrays ready for modelling
"""
import sys
sys.stdout.reconfigure(encoding="utf-8")



import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
import joblib
import os

# ── Feature columns used for modelling ──────────────────
FEATURE_COLS = [
    "Study_Hours", "Attendance", "Previous_Marks",
    "Assignment_Score", "Internal_Marks",
    "SES_encoded", "Gender_encoded",
]
TARGET_COL_BIN  = "Result_encoded"   # 0 = Fail, 1 = Pass
TARGET_COL_GRADE = "Grade_encoded"   # A+/A/B/C/D/F → 0-5


def load_raw(path: str = "student_data.csv") -> pd.DataFrame:
    ext = os.path.splitext(path)[-1].lower()
    if ext == ".xlsx":
        df = pd.read_excel(path)
    else:
        df = pd.read_csv(path)
    print(f"📂 Loaded: {len(df)} rows, {df.shape[1]} columns from '{path}'")
    return df


def handle_missing(df: pd.DataFrame) -> pd.DataFrame:
    """Fill numeric NaNs with column median; categorical with mode."""
    num_cols = df.select_dtypes(include=np.number).columns
    for c in num_cols:
        n = df[c].isna().sum()
        if n:
            df[c].fillna(df[c].median(), inplace=True)
            print(f"  ✔ Filled {n} NaN(s) in '{c}' with median")

    cat_cols = df.select_dtypes(include="object").columns
    for c in cat_cols:
        n = df[c].isna().sum()
        if n:
            df[c].fillna(df[c].mode()[0], inplace=True)
            print(f"  ✔ Filled {n} NaN(s) in '{c}' with mode")
    return df


def encode_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    """Encode SES, Gender, Grade, Final_Result to numeric."""
    # SES ordinal encoding
    ses_order = {"Low": 0, "Middle": 1, "High": 2}
    df["SES_encoded"] = df["SES"].map(ses_order)

    # Gender binary
    df["Gender_encoded"] = (df["Gender"] == "Female").astype(int)

    # Binary target: Pass=1, Fail=0
    df[TARGET_COL_BIN] = (df["Final_Result"] == "Pass").astype(int)

    # Grade ordinal: A+=5, A=4, B=3, C=2, D=1, F=0
    grade_order = {"F": 0, "D": 1, "C": 2, "B": 3, "A": 4, "A+": 5}
    df[TARGET_COL_GRADE] = df["Grade"].map(grade_order)

    print("✅ Categorical encoding complete")
    return df


def normalize(df: pd.DataFrame, scaler=None):
    """
    Standardise numerical features.
    Returns (X_scaled, y_binary, y_grade, fitted_scaler)
    """
    X = df[FEATURE_COLS].values
    y_bin   = df[TARGET_COL_BIN].values
    y_grade = df[TARGET_COL_GRADE].values

    if scaler is None:
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        joblib.dump(scaler, "models/scaler.pkl")
        print("💾 Scaler saved → models/scaler.pkl")
    else:
        X_scaled = scaler.transform(X)

    return X_scaled, y_bin, y_grade, scaler


def preprocess(path: str = "student_data.csv"):
    os.makedirs("models", exist_ok=True)
    df = load_raw(path)
    df = handle_missing(df)
    df = encode_categoricals(df)
    X, y_bin, y_grade, scaler = normalize(df)
    print(f"\n📊 Dataset shape : X={X.shape}, y_binary={y_bin.shape}")
    print(f"   Pass count : {y_bin.sum()}  |  Fail count : {len(y_bin)-y_bin.sum()}")
    return X, y_bin, y_grade, df, scaler


if __name__ == "__main__":
    preprocess()

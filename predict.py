"""
predict.py
────────────────────────────────────────────────────────
Step 7 – Prediction Module

Usage (command line):
  python predict.py
  python predict.py --model rf --csv new_students.csv

Loads saved model + scaler, accepts new student input
and outputs predicted Pass/Fail + Grade.
"""
import sys
sys.stdout.reconfigure(encoding="utf-8")



import argparse
import os
import sys
import numpy as np
import pandas as pd
import joblib

from preprocess import FEATURE_COLS

MODEL_DIR = "models"
GRADE_MAP  = {5: "A+", 4: "A", 3: "B", 2: "C", 1: "D", 0: "F"}
RESULT_MAP = {1: "✅ PASS", 0: "❌ FAIL"}

MODEL_FILES = {
    "rf":  "rf_model.pkl",
    "lr":  "lr_model.pkl",
    "dt":  "dt_model.pkl",
    "svm": "svm_model.pkl",
    "nb":  "nb_model.pkl",
}
MODEL_NAMES = {
    "rf": "Random Forest",
    "lr": "Logistic Regression",
    "dt": "Decision Tree",
    "svm": "SVM",
    "nb": "Naive Bayes",
}
SES_MAP    = {"low": 0, "middle": 1, "high": 2}
GENDER_MAP = {"male": 0, "female": 1}


def load_model_and_scaler(model_key: str = "rf"):
    scaler_path = os.path.join(MODEL_DIR, "scaler.pkl")
    model_path  = os.path.join(MODEL_DIR, MODEL_FILES[model_key])

    if not os.path.exists(model_path):
        print(f"❌ Model not found: {model_path}")
        print("   Run  python train_models.py  first.")
        sys.exit(1)

    scaler = joblib.load(scaler_path)
    model  = joblib.load(model_path)
    return model, scaler


def build_feature_vector(data: dict) -> np.ndarray:
    """
    data keys (matching FEATURE_COLS):
      Study_Hours, Attendance, Previous_Marks,
      Assignment_Score, Internal_Marks,
      SES_encoded (0/1/2), Gender_encoded (0/1)
    """
    vec = [
        data["Study_Hours"],
        data["Attendance"],
        data["Previous_Marks"],
        data["Assignment_Score"],
        data["Internal_Marks"],
        data["SES_encoded"],
        data["Gender_encoded"],
    ]
    return np.array(vec, dtype=float).reshape(1, -1)


def predict_single(student_data: dict, model_key: str = "rf") -> dict:
    model, scaler = load_model_and_scaler(model_key)
    X = build_feature_vector(student_data)
    X_scaled = scaler.transform(X)

    pred_bin = model.predict(X_scaled)[0]
    proba    = model.predict_proba(X_scaled)[0] if hasattr(model, "predict_proba") else None
    confidence = round(max(proba) * 100, 2) if proba is not None else "N/A"

    # Derive grade from composite score
    score = (
        student_data["Study_Hours"]    * 3.5  +
        student_data["Attendance"]     * 0.35 +
        student_data["Previous_Marks"] * 0.4  +
        student_data["Assignment_Score"] * 0.15 +
        student_data["Internal_Marks"] * 0.6  +
        student_data["SES_encoded"]    * 4
    )
    if score >= 82:   grade = "A+"
    elif score >= 72: grade = "A"
    elif score >= 62: grade = "B"
    elif score >= 52: grade = "C"
    elif score >= 42: grade = "D"
    else:             grade = "F"

    return {
        "result":     RESULT_MAP[pred_bin],
        "grade":      grade,
        "confidence": confidence,
        "score":      round(score, 1),
        "model":      MODEL_NAMES[model_key],
    }


def predict_from_csv(csv_path: str, model_key: str = "rf"):
    df = pd.read_csv(csv_path)
    model, scaler = load_model_and_scaler(model_key)

    # Encode if raw columns present
    if "SES" in df.columns:
        df["SES_encoded"] = df["SES"].str.lower().map(SES_MAP).fillna(1).astype(int)
    if "Gender" in df.columns:
        df["Gender_encoded"] = df["Gender"].str.lower().map(GENDER_MAP).fillna(0).astype(int)

    X = df[FEATURE_COLS].values
    X_scaled = scaler.transform(X)
    predictions = model.predict(X_scaled)
    probas = model.predict_proba(X_scaled).max(axis=1) if hasattr(model, "predict_proba") else [None]*len(df)

    df["Predicted_Result"]     = ["Pass" if p == 1 else "Fail" for p in predictions]
    df["Confidence"]           = [round(p*100, 2) if p else "N/A" for p in probas]
    df["At_Risk"]              = (
        (df["Attendance"] < 60) |
        (df["Previous_Marks"] < 40) |
        (df["Study_Hours"] < 2)
    )

    out_path = csv_path.replace(".csv", "_predictions.csv")
    df.to_csv(out_path, index=False)
    print(f"✅ Predictions saved → {out_path}")

    at_risk = df[df["At_Risk"] == True]
    print(f"\n⚠️  At-Risk students detected: {len(at_risk)}")
    if not at_risk.empty:
        cols = ["Student_ID", "Attendance", "Previous_Marks", "Study_Hours",
                "Predicted_Result", "Confidence"]
        avail = [c for c in cols if c in at_risk.columns]
        print(at_risk[avail].to_string(index=False))

    return df


def interactive_predict(model_key: str = "rf"):
    print("\n" + "="*50)
    print("  STUDENT PERFORMANCE PREDICTOR (Interactive)")
    print("="*50)
    print(f"  Model: {MODEL_NAMES[model_key]}\n")

    try:
        name           = input("Student Name          : ").strip() or "Unknown"
        study_hours    = float(input("Study Hours / Day  [0-12] : "))
        attendance     = float(input("Attendance %       [0-100]: "))
        prev_marks     = float(input("Previous Marks     [0-100]: "))
        assignment     = float(input("Assignment Score   [0-100]: "))
        internal       = float(input("Internal Marks     [0-50] : "))
        ses_raw        = input("SES (low/middle/high)      : ").strip().lower()
        gender_raw     = input("Gender (male/female)       : ").strip().lower()
    except (ValueError, KeyboardInterrupt):
        print("\n⚠️  Invalid input. Exiting.")
        return

    student_data = {
        "Study_Hours":      study_hours,
        "Attendance":       attendance,
        "Previous_Marks":   prev_marks,
        "Assignment_Score": assignment,
        "Internal_Marks":   internal,
        "SES_encoded":      SES_MAP.get(ses_raw, 1),
        "Gender_encoded":   GENDER_MAP.get(gender_raw, 0),
    }

    result = predict_single(student_data, model_key)

    print(f"\n{'─'*50}")
    print(f"  Student  : {name}")
    print(f"  Result   : {result['result']}")
    print(f"  Grade    : {result['grade']}")
    print(f"  Score    : {result['score']} / 100")
    print(f"  Confidence: {result['confidence']}%")
    print(f"  Model    : {result['model']}")

    # At-risk flags
    flags = []
    if attendance < 60:   flags.append(f"Low attendance ({attendance}%)")
    if prev_marks < 40:   flags.append(f"Low previous marks ({prev_marks})")
    if study_hours < 2:   flags.append(f"Low study hours ({study_hours}h/day)")
    if flags:
        print(f"\n  ⚠️  At-Risk Factors:")
        for f in flags:
            print(f"     • {f}")
        print("     → Recommend: Teacher intervention + counselling")
    else:
        print("\n  ✅ No at-risk factors detected")
    print("─"*50)


# ── CLI Entry Point ───────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Student Performance Predictor"
    )
    parser.add_argument("--model", default="rf",
                        choices=["rf","lr","dt","svm","nb"],
                        help="ML model to use (default: rf)")
    parser.add_argument("--csv", default=None,
                        help="Path to CSV for batch prediction")
    args = parser.parse_args()

    if args.csv:
        predict_from_csv(args.csv, model_key=args.model)
    else:
        interactive_predict(model_key=args.model)

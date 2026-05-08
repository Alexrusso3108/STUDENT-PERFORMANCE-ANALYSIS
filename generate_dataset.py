"""
generate_dataset.py
────────────────────────────────────────────────────────
Generates a realistic synthetic student dataset and saves
it as both CSV and Excel for use in model training.
"""
import sys
sys.stdout.reconfigure(encoding='utf-8')

import numpy as np
import pandas as pd

np.random.seed(42)
N = 1248  # total students

# ── Raw feature generation ──────────────────────────────
student_ids = [f"STU-{str(i+1).zfill(4)}" for i in range(N)]

# Socio-economic status (categorical)
ses_choices = np.random.choice(["High", "Middle", "Low"],
                                size=N, p=[0.25, 0.55, 0.20])
ses_map = {"High": 2, "Middle": 1, "Low": 0}
ses_numeric = np.array([ses_map[s] for s in ses_choices])

# Study hours influenced by SES
study_hours = np.clip(
    np.random.normal(loc=4 + ses_numeric * 0.8, scale=1.8), 0, 12
).round(1)

# Attendance influenced by study hours
attendance = np.clip(
    np.random.normal(loc=55 + study_hours * 4 + ses_numeric * 3, scale=12), 0, 100
).round(1)

# Previous marks
prev_marks = np.clip(
    np.random.normal(loc=45 + study_hours * 3.5 + ses_numeric * 4, scale=15), 0, 100
).round(1)

# Assignment score
assignment_score = np.clip(
    np.random.normal(loc=prev_marks * 0.85 + 5 + ses_numeric * 2, scale=10), 0, 100
).round(1)

# Internal marks (out of 50)
internal_marks = np.clip(
    np.random.normal(loc=prev_marks * 0.4 + ses_numeric * 2, scale=7), 0, 50
).round(1)

# Gender
gender = np.random.choice(["Male", "Female"], size=N, p=[0.52, 0.48])

# ── Composite score for label generation ────────────────
composite = (
    study_hours * 3.5 +
    attendance  * 0.35 +
    prev_marks  * 0.4 +
    assignment_score * 0.15 +
    internal_marks   * 0.6 +
    ses_numeric * 4
)

# Grade thresholds
def assign_grade(score):
    if score >= 82: return "A+"
    if score >= 72: return "A"
    if score >= 62: return "B"
    if score >= 52: return "C"
    if score >= 42: return "D"
    return "F"

grades = [assign_grade(s) for s in composite]
results = ["Pass" if g != "F" else "Fail" for g in grades]

# ── Build DataFrame ──────────────────────────────────────
df = pd.DataFrame({
    "Student_ID":        student_ids,
    "Gender":            gender,
    "SES":               ses_choices,
    "Study_Hours":       study_hours,
    "Attendance":        attendance,
    "Previous_Marks":    prev_marks,
    "Assignment_Score":  assignment_score,
    "Internal_Marks":    internal_marks,
    "Grade":             grades,
    "Final_Result":      results,
})

# ── Save ─────────────────────────────────────────────────
df.to_csv("student_data.csv", index=False)
df.to_excel("student_data.xlsx", index=False)

print(f"[OK] Dataset generated: {N} students")
print(df["Final_Result"].value_counts())
print(df["Grade"].value_counts().sort_index())
print(df.head())

"""
eda.py
────────────────────────────────────────────────────────
Step 3 – Exploratory Data Analysis (EDA)
Generates 6 publication-quality plots saved to plots/
"""
import sys
sys.stdout.reconfigure(encoding="utf-8")



import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import os

sns.set_theme(style="darkgrid", palette="muted")
plt.rcParams.update({
    "figure.facecolor": "#0d1527",
    "axes.facecolor":   "#111d38",
    "axes.edgecolor":   "#1e2d4a",
    "axes.labelcolor":  "#94a3b8",
    "xtick.color":      "#94a3b8",
    "ytick.color":      "#94a3b8",
    "grid.color":       "#1e2d4a",
    "text.color":       "#e2e8f0",
    "figure.titlesize": 14,
})
PALETTE = {"Pass": "#10b981", "Fail": "#ef4444"}
os.makedirs("plots", exist_ok=True)


def load(path="student_data.csv"):
    df = pd.read_csv(path) if path.endswith(".csv") else pd.read_excel(path)
    return df


# ── Plot 1: Pass / Fail Pie ──────────────────────────────
def plot_pass_fail(df):
    counts = df["Final_Result"].value_counts()
    fig, ax = plt.subplots(figsize=(6, 5), facecolor="#0d1527")
    ax.set_facecolor("#111d38")
    wedges, texts, autotexts = ax.pie(
        counts, labels=counts.index, autopct="%1.1f%%",
        colors=["#10b981", "#ef4444"], startangle=140,
        wedgeprops=dict(width=0.55, edgecolor="#0d1527", linewidth=2),
        textprops={"color": "#e2e8f0", "fontsize": 12},
    )
    ax.set_title("Pass / Fail Distribution", color="#e2e8f0", fontsize=14, pad=15)
    plt.tight_layout()
    plt.savefig("plots/01_pass_fail.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("✅ Plot saved: plots/01_pass_fail.png")


# ── Plot 2: Grade Distribution ───────────────────────────
def plot_grade_dist(df):
    order = ["A+", "A", "B", "C", "D", "F"]
    colors = ["#7c3aed","#a855f7","#06b6d4","#10b981","#f59e0b","#ef4444"]
    fig, ax = plt.subplots(figsize=(8, 5), facecolor="#0d1527")
    ax.set_facecolor("#111d38")
    counts = df["Grade"].value_counts().reindex(order, fill_value=0)
    bars = ax.bar(order, counts.values, color=colors, edgecolor="#0d1527",
                  linewidth=1.5, width=0.6)
    for bar, val in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 4,
                str(val), ha="center", va="bottom", color="#e2e8f0", fontsize=10)
    ax.set_title("Grade Distribution", color="#e2e8f0", fontsize=14)
    ax.set_xlabel("Grade"); ax.set_ylabel("Number of Students")
    plt.tight_layout()
    plt.savefig("plots/02_grade_distribution.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("✅ Plot saved: plots/02_grade_distribution.png")


# ── Plot 3: Study Hours vs Result (Box Plot) ─────────────
def plot_study_hours(df):
    fig, ax = plt.subplots(figsize=(8, 5), facecolor="#0d1527")
    ax.set_facecolor("#111d38")
    sns.boxplot(data=df, x="Final_Result", y="Study_Hours",
                palette=PALETTE, ax=ax,
                boxprops=dict(edgecolor="#1e2d4a"),
                medianprops=dict(color="#f59e0b", linewidth=2))
    ax.set_title("Study Hours vs Final Result", color="#e2e8f0", fontsize=14)
    ax.set_xlabel("Final Result"); ax.set_ylabel("Study Hours / Day")
    plt.tight_layout()
    plt.savefig("plots/03_study_hours_vs_result.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("✅ Plot saved: plots/03_study_hours_vs_result.png")


# ── Plot 4: Attendance vs Result (Violin) ────────────────
def plot_attendance(df):
    fig, ax = plt.subplots(figsize=(8, 5), facecolor="#0d1527")
    ax.set_facecolor("#111d38")
    sns.violinplot(data=df, x="Final_Result", y="Attendance",
                   palette=PALETTE, ax=ax, inner="quartile",
                   linewidth=1.2)
    ax.set_title("Attendance % vs Final Result", color="#e2e8f0", fontsize=14)
    ax.set_xlabel("Final Result"); ax.set_ylabel("Attendance (%)")
    plt.tight_layout()
    plt.savefig("plots/04_attendance_vs_result.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("✅ Plot saved: plots/04_attendance_vs_result.png")


# ── Plot 5: Correlation Heatmap ──────────────────────────
def plot_correlation(df):
    num_df = df[["Study_Hours","Attendance","Previous_Marks",
                 "Assignment_Score","Internal_Marks"]].copy()
    corr = num_df.corr()
    fig, ax = plt.subplots(figsize=(7, 6), facecolor="#0d1527")
    ax.set_facecolor("#111d38")
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm",
                ax=ax, linewidths=0.5, linecolor="#0d1527",
                annot_kws={"size": 10},
                cbar_kws={"shrink": 0.8})
    ax.set_title("Feature Correlation Heatmap", color="#e2e8f0", fontsize=14)
    plt.tight_layout()
    plt.savefig("plots/05_correlation_heatmap.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("✅ Plot saved: plots/05_correlation_heatmap.png")


# ── Plot 6: Previous Marks vs Attendance (Scatter) ───────
def plot_scatter(df):
    fig, ax = plt.subplots(figsize=(8, 6), facecolor="#0d1527")
    ax.set_facecolor("#111d38")
    for result, grp in df.groupby("Final_Result"):
        ax.scatter(grp["Attendance"], grp["Previous_Marks"],
                   c=PALETTE[result], label=result, alpha=0.45,
                   edgecolors="none", s=22)
    ax.set_title("Attendance vs Previous Marks (coloured by Result)",
                 color="#e2e8f0", fontsize=13)
    ax.set_xlabel("Attendance (%)"); ax.set_ylabel("Previous Marks")
    ax.legend(facecolor="#0d1527", edgecolor="#1e2d4a", labelcolor="#e2e8f0")
    plt.tight_layout()
    plt.savefig("plots/06_scatter_attend_vs_marks.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("✅ Plot saved: plots/06_scatter_attend_vs_marks.png")


# ── Run All ──────────────────────────────────────────────
def run_eda(path="student_data.csv"):
    df = load(path)
    print(f"\n🔍 EDA on {len(df)} student records\n{'─'*45}")
    print(df.describe().round(2))
    print(f"\nMissing values:\n{df.isnull().sum()}")
    plot_pass_fail(df)
    plot_grade_dist(df)
    plot_study_hours(df)
    plot_attendance(df)
    plot_correlation(df)
    plot_scatter(df)
    print("\n✅ All EDA plots saved to plots/")


if __name__ == "__main__":
    run_eda()

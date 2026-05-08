"""
train_models.py
────────────────────────────────────────────────────────
Steps 5 & 6 – Model Training & Evaluation
Trains 5 ML algorithms, prints full classification reports,
saves all trained models to models/, and generates a
comparison bar chart.

Models:
  1. Logistic Regression
  2. Decision Tree
  3. Random Forest
  4. Support Vector Machine (SVM)
  5. Naive Bayes
"""
import sys
sys.stdout.reconfigure(encoding="utf-8")



import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model    import LogisticRegression
from sklearn.tree            import DecisionTreeClassifier
from sklearn.ensemble        import RandomForestClassifier
from sklearn.svm             import SVC
from sklearn.naive_bayes     import GaussianNB
from sklearn.metrics         import (
    accuracy_score, precision_score, recall_score,
    f1_score, classification_report, confusion_matrix,
    ConfusionMatrixDisplay,
)

from preprocess import preprocess

os.makedirs("models", exist_ok=True)
os.makedirs("plots",  exist_ok=True)


# ── Split ────────────────────────────────────────────────
def get_splits(X, y, test_size=0.2, seed=42):
    return train_test_split(X, y, test_size=test_size,
                            random_state=seed, stratify=y)


# ── Model Definitions ────────────────────────────────────
MODELS = {
    "Logistic Regression": LogisticRegression(max_iter=500, random_state=42),
    "Decision Tree":       DecisionTreeClassifier(max_depth=8, random_state=42),
    "Random Forest":       RandomForestClassifier(n_estimators=200, max_depth=10,
                                                   random_state=42, n_jobs=-1),
    "SVM":                 SVC(kernel="rbf", C=1.0, probability=True, random_state=42),
    "Naive Bayes":         GaussianNB(),
}

SAVE_KEYS = {
    "Logistic Regression": "lr",
    "Decision Tree":       "dt",
    "Random Forest":       "rf",
    "SVM":                 "svm",
    "Naive Bayes":         "nb",
}


# ── Train & Evaluate ─────────────────────────────────────
def train_evaluate(X, y_bin):
    X_train, X_test, y_train, y_test = get_splits(X, y_bin)
    print(f"Train set: {len(X_train)} | Test set: {len(X_test)}\n")

    results = {}
    for name, model in MODELS.items():
        print(f"{'─'*50}\n🤖 Training: {name}")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        acc  = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec  = recall_score(y_test, y_pred, zero_division=0)
        f1   = f1_score(y_test, y_pred, zero_division=0)

        # 5-fold cross-validation accuracy
        cv_acc = cross_val_score(model, X, y_bin, cv=5, scoring="accuracy").mean()

        results[name] = {
            "Accuracy":  round(acc * 100, 2),
            "Precision": round(prec * 100, 2),
            "Recall":    round(rec * 100, 2),
            "F1-Score":  round(f1 * 100, 2),
            "CV-Acc":    round(cv_acc * 100, 2),
        }

        print(f"  Accuracy  : {acc*100:.2f}%")
        print(f"  Precision : {prec*100:.2f}%")
        print(f"  Recall    : {rec*100:.2f}%")
        print(f"  F1-Score  : {f1*100:.2f}%")
        print(f"  CV-Acc(5) : {cv_acc*100:.2f}%")
        print(classification_report(y_test, y_pred,
                                    target_names=["Fail", "Pass"]))

        # Save model
        key = SAVE_KEYS[name]
        joblib.dump(model, f"models/{key}_model.pkl")
        print(f"  💾 Saved → models/{key}_model.pkl")

    return results, X_test, y_test


# ── Confusion Matrix for Best Model ──────────────────────
def plot_confusion_matrix(X, y_bin):
    X_train, X_test, y_train, y_test = get_splits(X, y_bin)
    rf = joblib.load("models/rf_model.pkl")
    y_pred = rf.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)

    fig, ax = plt.subplots(figsize=(6, 5), facecolor="#0d1527")
    ax.set_facecolor("#111d38")
    disp = ConfusionMatrixDisplay(cm, display_labels=["Fail", "Pass"])
    disp.plot(ax=ax, colorbar=False, cmap="RdPu")
    ax.set_title("Confusion Matrix – Random Forest", color="#e2e8f0", fontsize=13)
    plt.tight_layout()
    plt.savefig("plots/07_confusion_matrix_rf.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("✅ Confusion matrix saved → plots/07_confusion_matrix_rf.png")


# ── Model Comparison Chart ───────────────────────────────
def plot_model_comparison(results: dict):
    df = pd.DataFrame(results).T.reset_index()
    df.rename(columns={"index": "Model"}, inplace=True)
    metrics = ["Accuracy", "Precision", "Recall", "F1-Score"]
    colors  = ["#7c3aed", "#06b6d4", "#10b981", "#f59e0b"]

    x = np.arange(len(df))
    width = 0.18

    fig, ax = plt.subplots(figsize=(13, 6), facecolor="#0d1527")
    ax.set_facecolor("#111d38")

    for i, (metric, color) in enumerate(zip(metrics, colors)):
        bars = ax.bar(x + i * width, df[metric], width,
                      label=metric, color=color, alpha=0.88,
                      edgecolor="#0d1527", linewidth=0.8)
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width()/2,
                    bar.get_height() + 0.2,
                    f"{bar.get_height():.1f}",
                    ha="center", va="bottom",
                    color="#e2e8f0", fontsize=7.5)

    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(df["Model"], rotation=10, ha="right")
    ax.set_ylim(80, 102)
    ax.set_ylabel("Score (%)")
    ax.set_title("Model Comparison – Accuracy, Precision, Recall, F1-Score",
                 color="#e2e8f0", fontsize=13)
    ax.legend(facecolor="#0d1527", edgecolor="#1e2d4a", labelcolor="#e2e8f0")
    plt.tight_layout()
    plt.savefig("plots/08_model_comparison.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("✅ Model comparison saved → plots/08_model_comparison.png")


# ── Feature Importance (Random Forest) ───────────────────
def plot_feature_importance():
    from preprocess import FEATURE_COLS
    rf = joblib.load("models/rf_model.pkl")
    importances = rf.feature_importances_
    indices = np.argsort(importances)[::-1]
    sorted_features = [FEATURE_COLS[i] for i in indices]
    sorted_imp = importances[indices]

    fig, ax = plt.subplots(figsize=(8, 5), facecolor="#0d1527")
    ax.set_facecolor("#111d38")
    bars = ax.barh(sorted_features[::-1], sorted_imp[::-1] * 100,
                   color="#7c3aed", alpha=0.85,
                   edgecolor="#0d1527", linewidth=0.8)
    for bar, val in zip(bars, sorted_imp[::-1]):
        ax.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height()/2,
                f"{val*100:.1f}%", va="center", color="#e2e8f0", fontsize=9)
    ax.set_xlabel("Importance (%)")
    ax.set_title("Feature Importance – Random Forest", color="#e2e8f0", fontsize=13)
    plt.tight_layout()
    plt.savefig("plots/09_feature_importance.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("✅ Feature importance saved → plots/09_feature_importance.png")


# ── Main ─────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 55)
    print("  STUDENT PERFORMANCE PREDICTION – MODEL TRAINING")
    print("=" * 55)

    X, y_bin, y_grade, df, scaler = preprocess()

    print(f"\n{'='*55}\n  TRAINING & EVALUATION\n{'='*55}")
    results, X_test, y_test = train_evaluate(X, y_bin)

    print(f"\n{'='*55}\n  SUMMARY TABLE\n{'='*55}")
    summary = pd.DataFrame(results).T
    print(summary.to_string())

    best = summary["Accuracy"].idxmax()
    print(f"\n🏆 Best model: {best}  (Accuracy: {summary.loc[best,'Accuracy']}%)")

    plot_confusion_matrix(X, y_bin)
    plot_model_comparison(results)
    plot_feature_importance()

    print("\n✅ Training complete. Models saved in models/")
    print("   Plots saved in plots/")

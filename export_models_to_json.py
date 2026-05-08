"""
export_models_to_json.py
────────────────────────────────────────────────────────
Exports all trained model parameters to models/models.json
so the website can perform REAL ML inference in JavaScript.

Exported:
  - Logistic Regression : coefficients + intercept
  - Decision Tree       : full tree structure (recursive)
  - Random Forest       : all tree structures
  - Naive Bayes         : class priors, theta (means), sigma (variances)
  - Scaler              : mean_ and scale_ for StandardScaler
  - Feature names       : ordered list
"""
import sys
sys.stdout.reconfigure(encoding='utf-8')

import json
import numpy as np
import joblib
import os

FEATURE_COLS = [
    "Study_Hours", "Attendance", "Previous_Marks",
    "Assignment_Score", "Internal_Marks",
    "SES_encoded", "Gender_encoded",
]

def np_convert(obj):
    """Recursively convert numpy types to Python native for JSON."""
    if isinstance(obj, (np.bool_,)):    return bool(obj)
    if isinstance(obj, (np.integer,)):  return int(obj)
    if isinstance(obj, (np.floating,)): return float(obj)
    if isinstance(obj, np.ndarray):     return obj.tolist()
    if isinstance(obj, dict):           return {k: np_convert(v) for k, v in obj.items()}
    if isinstance(obj, list):           return [np_convert(i) for i in obj]
    return obj

# ── Scaler ───────────────────────────────────────────────
def export_scaler():
    sc = joblib.load("models/scaler.pkl")
    return {
        "mean": sc.mean_.tolist(),
        "scale": sc.scale_.tolist(),
    }

# ── Logistic Regression ──────────────────────────────────
def export_lr():
    lr = joblib.load("models/lr_model.pkl")
    return {
        "type": "logistic_regression",
        "coef": lr.coef_.tolist(),
        "intercept": lr.intercept_.tolist(),
        "classes": lr.classes_.tolist(),
    }

# ── Naive Bayes ──────────────────────────────────────────
def export_nb():
    nb = joblib.load("models/nb_model.pkl")
    return {
        "type": "naive_bayes",
        "class_prior": nb.class_prior_.tolist(),
        "classes": nb.classes_.tolist(),
        "theta": nb.theta_.tolist(),     # mean per class per feature
        "var": nb.var_.tolist(),         # variance per class per feature
    }

# ── Decision Tree (recursive export) ────────────────────
def export_tree_node(tree, node_id):
    left  = tree.children_left[node_id]
    right = tree.children_right[node_id]
    is_leaf = (left == -1)

    node = {
        "id": int(node_id),
        "leaf": is_leaf,
    }
    if is_leaf:
        node["value"] = tree.value[node_id].tolist()
        node["class"] = int(np.argmax(tree.value[node_id][0]))
    else:
        node["feature"]    = int(tree.feature[node_id])
        node["threshold"]  = float(tree.threshold[node_id])
        node["left"]       = export_tree_node(tree, left)
        node["right"]      = export_tree_node(tree, right)
    return node

def export_dt():
    dt = joblib.load("models/dt_model.pkl")
    return {
        "type": "decision_tree",
        "n_features": dt.n_features_in_,
        "classes": dt.classes_.tolist(),
        "tree": export_tree_node(dt.tree_, 0),
    }

# ── Random Forest (export up to 30 trees to keep JSON small) ──
def export_rf(max_trees=30):
    rf = joblib.load("models/rf_model.pkl")
    trees = []
    for estimator in rf.estimators_[:max_trees]:
        trees.append(export_tree_node(estimator.tree_, 0))
    return {
        "type": "random_forest",
        "n_trees_exported": len(trees),
        "n_features": rf.n_features_in_,
        "classes": rf.classes_.tolist(),
        "trees": trees,
    }

# ── Main ─────────────────────────────────────────────────
if __name__ == "__main__":
    print("Exporting model parameters to JSON ...")

    payload = {
        "feature_cols": FEATURE_COLS,
        "scaler": export_scaler(),
        "logistic_regression": export_lr(),
        "naive_bayes": export_nb(),
        "decision_tree": export_dt(),
        "random_forest": export_rf(max_trees=30),
    }

    payload = np_convert(payload)

    out_path = os.path.join("models", "models.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, separators=(",", ":"))

    size_kb = os.path.getsize(out_path) / 1024
    print(f"[OK] Exported to {out_path}  ({size_kb:.1f} KB)")
    print(f"     Features : {FEATURE_COLS}")
    print(f"     LR coefs : {len(payload['logistic_regression']['coef'][0])} weights")
    print(f"     RF trees : {payload['random_forest']['n_trees_exported']}")

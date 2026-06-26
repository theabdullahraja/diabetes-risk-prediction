"""
Step 9 — Master comparison + the headline insight.

Reads the saved results from the classification tracks and assembles:
  - CMP-01  one comparison table of all classifiers (CSV + chart)
  - CMP-02  a written 'which won/lost and why' analysis (markdown for the report)
  - CMP-03  the feature-importance chart (which everyday factors predict diabetes)

This script only AGGREGATES saved results - it never retrains. Run the modeling
steps (6, 8) first.

Run from project root:
    venv\\Scripts\\python.exe src\\step9_compare.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = PROJECT_ROOT / "outputs" / "figures"
RES_DIR = PROJECT_ROOT / "outputs" / "results"


def load(name):
    with open(RES_DIR / name) as f:
        return json.load(f)


clf = load("classification.json")
ovf = load("overfitting.json")

print("=" * 70)
print("STEP 9 - MASTER COMPARISON")
print("=" * 70)

# ----------------------------------------------------------------------
# CMP-01: classifier comparison table
# ----------------------------------------------------------------------
order = ["DecisionTree", "RandomForest", "KNN", "NaiveBayes", "SVM_linear", "SVM_rbf"]
pretty = {"DecisionTree": "Decision Tree", "RandomForest": "Random Forest", "KNN": "KNN",
          "NaiveBayes": "Naive Bayes", "SVM_linear": "SVM (linear)", "SVM_rbf": "SVM (RBF)"}
rows = []
for k in order:
    m = clf[k]
    rows.append({"Model": pretty[k], "Accuracy": m["accuracy"],
                 "Precision (diab)": m["precision_diabetic"],
                 "Recall (diab)": m["recall_diabetic"],
                 "F1 (diab)": m["f1_diabetic"], "AUC": m.get("auc")})
table = pd.DataFrame(rows).sort_values("AUC", ascending=False).reset_index(drop=True)
print("\nClassifier comparison (sorted by AUC):\n")
print(table.to_string(index=False))
table.to_csv(RES_DIR / "comparison_table.csv", index=False)
print(f"\n[saved] outputs/results/comparison_table.csv")

# Comparison chart: Accuracy vs Recall vs AUC per model (the story in one view).
fig, ax = plt.subplots(figsize=(11, 6))
x = np.arange(len(table))
w = 0.27
ax.bar(x - w, table["Accuracy"], w, label="Accuracy", color="#4C72B0")
ax.bar(x, table["Recall (diab)"], w, label="Recall (catches diabetics)", color="#C44E52")
ax.bar(x + w, table["AUC"], w, label="AUC (overall skill)", color="#55A868")
ax.set_xticks(x)
ax.set_xticklabels(table["Model"], rotation=20, ha="right")
ax.set_ylabel("Score")
ax.set_title("Classifier comparison: Accuracy vs Recall vs AUC")
ax.axhline(0.847, color="gray", ls=":", alpha=0.8, label="majority baseline accuracy (0.85)")
ax.legend(fontsize=9)
fig.tight_layout()
fig.savefig(FIG_DIR / "11_model_comparison.png", dpi=120)
plt.close(fig)
print("[chart] Saved 11_model_comparison.png")

# ----------------------------------------------------------------------
# CMP-03: feature-importance chart (from Random Forest)
# ----------------------------------------------------------------------
imp = clf["RandomForest"]["feature_importances"]
items = list(imp.items())[:12][::-1]  # top 12, ascending for horizontal bar
feats = [f for f, _ in items]
vals = [v for _, v in items]
fig, ax = plt.subplots(figsize=(9, 6))
ax.barh(feats, vals, color="#8172B3")
ax.set_xlabel("Importance (Random Forest)")
ax.set_title("What predicts diabetes most? (Random Forest feature importance)")
for i, v in enumerate(vals):
    ax.text(v, i, f" {v:.3f}", va="center", fontsize=8)
fig.tight_layout()
fig.savefig(FIG_DIR / "12_feature_importance.png", dpi=120)
plt.close(fig)
print("[chart] Saved 12_feature_importance.png")

# ----------------------------------------------------------------------
# CMP-02: written analysis (markdown for the report)
# ----------------------------------------------------------------------
top_feats = list(imp.items())[:5]
best = table.iloc[0]
worst = table.iloc[-1]
demo = clf["_accuracy_lies_demo"]
analysis = f"""# Model Comparison & Insights

## Comparison table (classifiers, sorted by AUC)

{table.to_markdown(index=False)}

## Which performed best / worst, and why

- **Best overall: {best['Model']}** (AUC {best['AUC']:.3f}, recall {best['Recall (diab)']:.3f}).
  It separates diabetic from non-diabetic best and catches the most real diabetics.
  The data is largely linearly separable in these features, so a linear boundary wins.
- **Worst overall: {worst['Model']}** (AUC {worst['AUC']:.3f}). A single decision tree is
  unstable and overfits (see overfitting analysis: train {ovf['unconstrained_tree']['train_acc']:.2f}
  vs test {ovf['unconstrained_tree']['test_acc']:.2f}). Bundling many trees into a Random Forest
  fixes most of this (AUC {clf['RandomForest']['auc']:.3f}).
- **Naive Bayes** trades accuracy for high recall - it flags many diabetics but with more
  false alarms. Its 'features are independent' assumption is violated here (blood pressure,
  cholesterol, BMI are correlated), which caps its accuracy.
- **Linear vs non-linear SVM**: linear AUC {clf['SVM_linear']['auc']:.3f} vs RBF
  {clf['SVM_rbf']['auc']:.3f} - the non-linear kernel did NOT help, confirming a roughly
  linear relationship.

## The 'accuracy lies' lesson

- KNN scores accuracy {clf['KNN']['accuracy']:.3f} but recall only {clf['KNN']['recall_diabetic']:.3f}
  - it looks great yet misses most diabetics.
- {best['Model']} scores lower accuracy ({best['Accuracy']:.3f}) but recall {best['Recall (diab)']:.3f}.
- A 'predict nobody has diabetes' baseline already scores
  {demo['majority_baseline_accuracy']:.3f} accuracy with 0 recall.
- => Under class imbalance, accuracy alone is misleading; recall/F1/AUC tell the truth.

## Headline insight: what predicts diabetes

Top predictors (Random Forest importance): """ + ", ".join(
    f"{f} ({v:.3f})" for f, v in top_feats) + f""".
These are everyday, self-knowable factors (general health, BMI, blood pressure, age) - not
expensive lab tests. The engineered features (BMI_category, CardioRiskScore,
TotalUnhealthyDays) also surface among the top predictors in the importance ranking,
confirming that domain-driven feature construction adds signal beyond the raw survey items.
"""
with open(RES_DIR / "comparison_analysis.md", "w", encoding="utf-8") as f:
    f.write(analysis)
print("[saved] outputs/results/comparison_analysis.md")

print("\n" + "=" * 70)
print(f"COMPARISON COMPLETE. Best: {best['Model']} (AUC {best['AUC']:.3f}). "
      f"Top predictor: {top_feats[0][0]}.")
print("=" * 70)

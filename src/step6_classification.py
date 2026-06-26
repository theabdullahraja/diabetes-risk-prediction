"""
Step 6 — Classification track (predict diabetes yes/no).

Six algorithms (the headline task), all from the class list:
  - CLS-01  Decision Tree
  - CLS-02  Random Forest
  - CLS-03  KNN (on scaled features)
  - CLS-04  Naive Bayes (GaussianNB)
  - CLS-05  SVM, linear kernel       (stratified subsample for runtime)
  - CLS-06  SVM, non-linear RBF kernel (stratified subsample for runtime)
Plus:
  - CLS-07  the "accuracy lies" demo: Decision Tree with vs without class weights
  - CLS-08  ROC curves + AUC for all six on one plot

Imbalance handling: tree/forest/SVM use class_weight='balanced' so the rare
diabetic class isn't ignored. KNN and GaussianNB have no class_weight (we note
this in the report). We report per-class precision/recall/F1 + confusion
matrices, because raw accuracy is misleading at a 15/85 split.

Writes metrics to outputs/results/classification.json for the Phase 4 comparison.

Run from project root:
    venv\\Scripts\\python.exe src\\step6_classification.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC, LinearSVC
from sklearn.tree import DecisionTreeClassifier

import common

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = PROJECT_ROOT / "outputs" / "figures"
RES_DIR = PROJECT_ROOT / "outputs" / "results"
FIG_DIR.mkdir(parents=True, exist_ok=True)
RES_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 70)
print("STEP 6 - CLASSIFICATION TRACK (predicting diabetes, 6 models)")
print("=" * 70)

# Raw split for tree-based models (Decision Tree, Random Forest) - no scaling needed.
X_train, X_test, y_train, y_test = common.get_split()
# Scaled split for distance/scale-sensitive models (KNN, Naive Bayes, SVM).
X_train_s, X_test_s, _, _, _ = common.get_scaled_split()
print(f"\nTrain: {len(X_train):,}   Test: {len(X_test):,}   "
      f"Diabetic rate: {y_train.mean()*100:.1f}%")

results = {}
roc_data = {}  # name -> (fpr, tpr, auc)


def report(name, y_true, y_pred, scores=None, train_acc=None):
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    cm = confusion_matrix(y_true, y_pred)
    auc = roc_auc_score(y_true, scores) if scores is not None else None
    print(f"\n{name}")
    print(f"  Accuracy           : {acc:.3f}")
    print(f"  Precision (diabetic): {prec:.3f}")
    print(f"  Recall    (diabetic): {rec:.3f}   <- how many real diabetics we catch")
    print(f"  F1        (diabetic): {f1:.3f}")
    if auc is not None:
        print(f"  ROC-AUC            : {auc:.3f}")
    print(f"  Confusion [[TN FP][FN TP]]: {cm.tolist()}")
    d = {"accuracy": round(acc, 4), "precision_diabetic": round(prec, 4),
         "recall_diabetic": round(rec, 4), "f1_diabetic": round(f1, 4),
         "confusion_matrix": cm.tolist()}
    if auc is not None:
        d["auc"] = round(auc, 4)
    if train_acc is not None:
        d["train_accuracy"] = round(train_acc, 4)
        d["test_accuracy"] = round(acc, 4)
    return d


def add_roc(name, y_true, scores, auc):
    fpr, tpr, _ = roc_curve(y_true, scores)
    roc_data[name] = (fpr, tpr, auc)


# ----------------------------------------------------------------------
# CLS-01: Decision Tree (class-weighted). Also our overfitting star later.
# ----------------------------------------------------------------------
print("\n--- Decision Tree (class_weight='balanced') ---")
dt = DecisionTreeClassifier(class_weight="balanced", random_state=common.RANDOM_STATE)
dt.fit(X_train, y_train)
dt_pred = dt.predict(X_test)
dt_scores = dt.predict_proba(X_test)[:, 1]
results["DecisionTree"] = report("Decision Tree", y_test, dt_pred, dt_scores,
                                 train_acc=dt.score(X_train, y_train))
add_roc("Decision Tree", y_test, dt_scores, results["DecisionTree"]["auc"])
# Decision Tree feature importances (kept for Phase 4).
dt_imp = dict(sorted(zip(X_train.columns, dt.feature_importances_),
                     key=lambda kv: kv[1], reverse=True))
results["DecisionTree"]["feature_importances"] = {k: round(float(v), 4) for k, v in dt_imp.items()}

# ----------------------------------------------------------------------
# CLS-02: Random Forest (class-weighted)
# ----------------------------------------------------------------------
print("\n--- Random Forest (class_weight='balanced') ---")
rf = RandomForestClassifier(n_estimators=100, class_weight="balanced",
                            random_state=common.RANDOM_STATE, n_jobs=-1)
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)
rf_scores = rf.predict_proba(X_test)[:, 1]
results["RandomForest"] = report("Random Forest", y_test, rf_pred, rf_scores,
                                 train_acc=rf.score(X_train, y_train))
add_roc("Random Forest", y_test, rf_scores, results["RandomForest"]["auc"])
rf_imp = dict(sorted(zip(X_train.columns, rf.feature_importances_),
                     key=lambda kv: kv[1], reverse=True))
results["RandomForest"]["feature_importances"] = {k: round(float(v), 4) for k, v in rf_imp.items()}

# ----------------------------------------------------------------------
# CLS-03: KNN (needs scaled features - it's distance based)
# ----------------------------------------------------------------------
print("\n--- KNN (k=15, scaled features) ---")
knn = KNeighborsClassifier(n_neighbors=15, n_jobs=-1)
knn.fit(X_train_s, y_train)
knn_pred = knn.predict(X_test_s)
knn_scores = knn.predict_proba(X_test_s)[:, 1]
results["KNN"] = report("KNN", y_test, knn_pred, knn_scores)
add_roc("KNN", y_test, knn_scores, results["KNN"]["auc"])

# ----------------------------------------------------------------------
# CLS-04: Naive Bayes (GaussianNB)
# ----------------------------------------------------------------------
print("\n--- Naive Bayes (GaussianNB) ---")
nb = GaussianNB()
nb.fit(X_train_s, y_train)
nb_pred = nb.predict(X_test_s)
nb_scores = nb.predict_proba(X_test_s)[:, 1]
results["NaiveBayes"] = report("Naive Bayes", y_test, nb_pred, nb_scores)
add_roc("Naive Bayes", y_test, nb_scores, results["NaiveBayes"]["auc"])

# ----------------------------------------------------------------------
# CLS-05 & CLS-06: SVM linear vs RBF kernel (stratified subsample for runtime)
# ----------------------------------------------------------------------
SUB = 20000
Xs_sub, _, ys_sub, _ = train_test_split(
    X_train_s, y_train, train_size=SUB, stratify=y_train, random_state=common.RANDOM_STATE
)
print(f"\n--- SVM linear & RBF (class_weight='balanced', {SUB:,}-row subsample) ---")
print(f"  (Full {len(X_train):,} rows would take hours for kernel SVM.)")

# LinearSVC = linear-kernel SVM with a solver built for scale (SVC(kernel='linear')
# is far too slow even at 20k rows). Same model, tractable runtime.
print("  [linear] training LinearSVC...")
svm_lin = LinearSVC(class_weight="balanced", random_state=common.RANDOM_STATE,
                    dual="auto", max_iter=5000)
svm_lin.fit(Xs_sub, ys_sub)
lin_pred = svm_lin.predict(X_test_s)
lin_scores = svm_lin.decision_function(X_test_s)
results["SVM_linear"] = report("SVM (linear kernel)", y_test, lin_pred, lin_scores)
results["SVM_linear"]["subsample_size"] = SUB
add_roc("SVM (linear)", y_test, lin_scores, results["SVM_linear"]["auc"])
print("  [rbf] training SVC(kernel='rbf')...")

svm_rbf = SVC(kernel="rbf", class_weight="balanced", random_state=common.RANDOM_STATE)
svm_rbf.fit(Xs_sub, ys_sub)
rbf_pred = svm_rbf.predict(X_test_s)
rbf_scores = svm_rbf.decision_function(X_test_s)
results["SVM_rbf"] = report("SVM (RBF / non-linear kernel)", y_test, rbf_pred, rbf_scores)
results["SVM_rbf"]["subsample_size"] = SUB
add_roc("SVM (RBF)", y_test, rbf_scores, results["SVM_rbf"]["auc"])

print(f"\n  Linear vs non-linear kernel: AUC {results['SVM_linear']['auc']:.3f} "
      f"(linear) vs {results['SVM_rbf']['auc']:.3f} (RBF)")

# ----------------------------------------------------------------------
# CLS-07: "Accuracy lies" - Decision Tree WITHOUT class weights
# ----------------------------------------------------------------------
print("\n--- CLS-07: the 'accuracy lies' demonstration ---")
dt_plain = DecisionTreeClassifier(random_state=common.RANDOM_STATE)
dt_plain.fit(X_train, y_train)
dt_plain_pred = dt_plain.predict(X_test)
plain_acc = accuracy_score(y_test, dt_plain_pred)
plain_rec = recall_score(y_test, dt_plain_pred, zero_division=0)
print(f"  Tree no weights : accuracy {plain_acc:.3f}  recall on diabetics {plain_rec:.3f}")
print(f"  Tree balanced   : accuracy {results['DecisionTree']['accuracy']:.3f}  "
      f"recall on diabetics {results['DecisionTree']['recall_diabetic']:.3f}")
print(f"  Majority baseline (always 'no diabetes'): accuracy {1 - y_test.mean():.3f}, recall 0.000")
print("  -> A model can score high accuracy while catching almost no diabetics.")
results["_accuracy_lies_demo"] = {
    "tree_no_weight": {"accuracy": round(plain_acc, 4), "recall_diabetic": round(plain_rec, 4)},
    "tree_balanced": {"accuracy": results["DecisionTree"]["accuracy"],
                      "recall_diabetic": results["DecisionTree"]["recall_diabetic"]},
    "majority_baseline_accuracy": round(1 - y_test.mean(), 4),
}

# ----------------------------------------------------------------------
# CLS-08: ROC curves for all six classifiers
# ----------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(8, 8))
for name, (fpr, tpr, auc) in roc_data.items():
    ax.plot(fpr, tpr, lw=2, label=f"{name} (AUC = {auc:.3f})")
ax.plot([0, 1], [0, 1], "k--", lw=1, label="random guess (0.50)")
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.set_title("ROC Curves - Diabetes Classifiers")
ax.legend(loc="lower right", fontsize=9)
fig.tight_layout()
fig.savefig(FIG_DIR / "06_roc_curves.png", dpi=120)
plt.close(fig)
print("\n[chart] Saved 06_roc_curves.png")

# ----------------------------------------------------------------------
# Confusion matrices (2x3 grid)
# ----------------------------------------------------------------------
order = ["DecisionTree", "RandomForest", "KNN", "NaiveBayes", "SVM_linear", "SVM_rbf"]
fig, axes = plt.subplots(2, 3, figsize=(15, 9))
for ax, name in zip(axes.ravel(), order):
    cm = np.array(results[name]["confusion_matrix"])
    ax.imshow(cm, cmap="Blues")
    ax.set_title(f"{name}\nrecall(diab)={results[name]['recall_diabetic']:.2f}  "
                 f"acc={results[name]['accuracy']:.2f}", fontsize=10)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["No", "Yes"])
    ax.set_yticks([0, 1]); ax.set_yticklabels(["No", "Yes"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
fig.suptitle("Confusion Matrices (test set)", fontsize=13)
fig.tight_layout()
fig.savefig(FIG_DIR / "07_confusion_matrices.png", dpi=120)
plt.close(fig)
print("[chart] Saved 07_confusion_matrices.png")

with open(RES_DIR / "classification.json", "w") as f:
    json.dump(results, f, indent=2)
print("[saved] outputs/results/classification.json")

print("\n" + "=" * 70)
print("CLASSIFICATION COMPLETE - 6 models trained and compared")
print("=" * 70)

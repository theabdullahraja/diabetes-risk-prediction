"""
save_models.py (PRED-01) — train all six classifiers once and save them to disk,
so predict.py can make predictions instantly without retraining.

Saves to models/:
  - the six trained classifiers (.joblib)
  - the fitted scaler (.joblib) for the scale-sensitive models
  - feature_order.json (the exact column order a new case must follow)

The headline model (SVM linear) is wrapped in CalibratedClassifierCV so it can
output a confidence percentage (a plain LinearSVC gives only a yes/no).

Run from project root:
    venv\\Scripts\\python.exe src\\save_models.py
"""

import json
from pathlib import Path

import joblib
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC, LinearSVC
from sklearn.tree import DecisionTreeClassifier

import common

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_ROOT / "models"
MODEL_DIR.mkdir(exist_ok=True)

print("Training and saving all six models (one-time setup)...")

X_train, X_test, y_train, y_test = common.get_split()           # raw (trees)
X_train_s, X_test_s, _, _, scaler = common.get_scaled_split()   # scaled + scaler

feature_order = list(X_train.columns)

# Tree-based (raw features) ----------------------------------------------
print("  Decision Tree...")
dt = DecisionTreeClassifier(max_depth=5, class_weight="balanced",
                            random_state=common.RANDOM_STATE).fit(X_train, y_train)
print("  Random Forest...")
rf = RandomForestClassifier(n_estimators=100, class_weight="balanced",
                            random_state=common.RANDOM_STATE, n_jobs=-1).fit(X_train, y_train)

# Scaled features --------------------------------------------------------
print("  KNN...")
knn = KNeighborsClassifier(n_neighbors=15, n_jobs=-1).fit(X_train_s, y_train)
print("  Naive Bayes...")
nb = GaussianNB().fit(X_train_s, y_train)

# SVMs on a 20k stratified subsample (runtime) ---------------------------
SUB = 20000
Xs_sub, _, ys_sub, _ = train_test_split(
    X_train_s, y_train, train_size=SUB, stratify=y_train, random_state=common.RANDOM_STATE)
print("  SVM linear (calibrated for confidence %)...")
svm_linear = CalibratedClassifierCV(
    LinearSVC(class_weight="balanced", random_state=common.RANDOM_STATE, dual="auto", max_iter=5000),
    cv=3).fit(Xs_sub, ys_sub)
print("  SVM RBF...")
svm_rbf = SVC(kernel="rbf", class_weight="balanced",
              random_state=common.RANDOM_STATE).fit(Xs_sub, ys_sub)

# Save -------------------------------------------------------------------
joblib.dump(dt, MODEL_DIR / "decision_tree.joblib")
joblib.dump(rf, MODEL_DIR / "random_forest.joblib")
joblib.dump(knn, MODEL_DIR / "knn.joblib")
joblib.dump(nb, MODEL_DIR / "naive_bayes.joblib")
joblib.dump(svm_linear, MODEL_DIR / "svm_linear.joblib")
joblib.dump(svm_rbf, MODEL_DIR / "svm_rbf.joblib")
joblib.dump(scaler, MODEL_DIR / "scaler.joblib")
with open(MODEL_DIR / "feature_order.json", "w") as f:
    json.dump(feature_order, f, indent=2)

print(f"\nSaved 6 models + scaler + feature order to {MODEL_DIR.relative_to(PROJECT_ROOT)}/")
print("Run predict.py to use them on a new test case.")

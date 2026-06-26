"""
predict.py (PRED-02) — predict diabetes for ONE new person, using all six models.

This is the "actually use the models" step. It takes a single person's health
indicators, runs them through all six trained classifiers, and prints each
model's verdict side by side. The headline verdict comes from SVM (linear) -
our most reliable model by AUC. Seeing the models agree/disagree on one real
case doubles as a live demonstration of the whole comparison.

EDIT the TEST_CASE dict below to try different people, or plug in the exact
values your instructor provides.

Setup once:  venv\\Scripts\\python.exe src\\save_models.py
Then run:    venv\\Scripts\\python.exe src\\predict.py
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_ROOT / "models"

# ----------------------------------------------------------------------
# THE TEST CASE — edit these values to describe any person.
# (See docs/DATA_DICTIONARY.md for what each field means and its scale.)
# This example is a higher-risk profile.
# ----------------------------------------------------------------------
TEST_CASE = {
    "HighBP": 1,            # 1 = has high blood pressure
    "HighChol": 1,          # 1 = high cholesterol
    "CholCheck": 1,         # 1 = had cholesterol check in 5 yrs
    "BMI": 33,              # body mass index
    "Smoker": 1,            # 1 = smoked >=100 cigs in life
    "Stroke": 0,
    "HeartDiseaseorAttack": 0,
    "PhysActivity": 0,      # 1 = active in past 30 days
    "Fruits": 0,
    "Veggies": 1,
    "HvyAlcoholConsump": 0,
    "AnyHealthcare": 1,
    "NoDocbcCost": 0,
    "GenHlth": 4,           # 1=excellent .. 5=poor
    "MentHlth": 5,          # bad mental-health days in past 30
    "PhysHlth": 10,         # bad physical-health days in past 30
    "DiffWalk": 1,          # 1 = difficulty walking
    "Sex": 1,               # 0=female, 1=male
    "Age": 10,              # bracket: 10 = ~65-69
    "Education": 4,         # 1..6
    "Income": 4,            # 1..8
}

if not (MODEL_DIR / "feature_order.json").exists():
    raise SystemExit("Models not found. Run:  venv\\Scripts\\python.exe src\\save_models.py")

feature_order = json.load(open(MODEL_DIR / "feature_order.json"))
scaler = joblib.load(MODEL_DIR / "scaler.joblib")

# Build the feature row in the exact training column order.
row = pd.DataFrame([[TEST_CASE[f] for f in feature_order]], columns=feature_order)
row_scaled = pd.DataFrame(scaler.transform(row), columns=feature_order)

# Which models expect raw vs scaled input.
RAW = {"Decision Tree": "decision_tree.joblib", "Random Forest": "random_forest.joblib"}
SCALED = {"KNN": "knn.joblib", "Naive Bayes": "naive_bayes.joblib",
          "SVM (linear)": "svm_linear.joblib", "SVM (RBF)": "svm_rbf.joblib"}

print("=" * 60)
print("DIABETES PREDICTION FOR ONE NEW PERSON")
print("=" * 60)
print("\nTest case:")
for k, v in TEST_CASE.items():
    print(f"  {k:<22} {v}")
print("\n" + "-" * 60)
print(f"{'Model':<18}{'Prediction':<16}{'Confidence':<12}")
print("-" * 60)


def verdict(model, x):
    pred = int(model.predict(x)[0])
    conf = None
    if hasattr(model, "predict_proba"):
        conf = float(model.predict_proba(x)[0][1])  # P(diabetes)
    return pred, conf


results = {}
for name, fname in {**RAW, **SCALED}.items():
    model = joblib.load(MODEL_DIR / fname)
    x = row if name in RAW else row_scaled
    pred, conf = verdict(model, x)
    results[name] = (pred, conf)
    label = "DIABETIC" if pred == 1 else "not diabetic"
    conf_str = f"{conf*100:.0f}% diabetic" if conf is not None else "(label only)"
    print(f"{name:<18}{label:<16}{conf_str:<12}")

print("-" * 60)

# Headline verdict from the most reliable model.
hp, hc = results["SVM (linear)"]
print("\n>>> HEADLINE VERDICT (SVM linear - best model by AUC 0.81):")
if hp == 1:
    print(f"    DIABETIC  -  {hc*100:.0f}% confident" if hc is not None else "    DIABETIC")
else:
    print(f"    NOT DIABETIC  -  {(1-hc)*100:.0f}% confident" if hc is not None else "    NOT DIABETIC")

# How many models agree?
votes = sum(p for p, _ in results.values())
print(f"\n    Model agreement: {votes} of {len(results)} models predict DIABETIC.")
print("=" * 60)

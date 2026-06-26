"""
app.py — interactive web frontend for the diabetes prediction (bonus / demo).

A Streamlit page: enter a person's health details with sliders and dropdowns,
click Predict, and see all six trained models predict diabetes live, with the
SVM-linear model (best by AUC) as the headline verdict.

Setup once (trains + saves the models):
    venv\\Scripts\\python.exe src\\save_models.py

Run the app:
    venv\\Scripts\\streamlit run app.py

Then it opens in your browser (usually http://localhost:8501).
"""

import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_DIR = PROJECT_ROOT / "models"

MODEL_FILES = {
    "Decision Tree": ("decision_tree.joblib", "raw"),
    "Random Forest": ("random_forest.joblib", "raw"),
    "KNN": ("knn.joblib", "scaled"),
    "Naive Bayes": ("naive_bayes.joblib", "scaled"),
    "SVM (linear)": ("svm_linear.joblib", "scaled"),
    "SVM (RBF)": ("svm_rbf.joblib", "scaled"),
}


@st.cache_resource
def load_everything():
    """Load models + scaler + feature order once (cached across reruns)."""
    if not (MODEL_DIR / "feature_order.json").exists():
        return None
    feature_order = json.load(open(MODEL_DIR / "feature_order.json"))
    scaler = joblib.load(MODEL_DIR / "scaler.joblib")
    models = {name: joblib.load(MODEL_DIR / f) for name, (f, _) in MODEL_FILES.items()}
    return feature_order, scaler, models


st.set_page_config(page_title="Diabetes Risk Predictor", page_icon="🩺", layout="centered")
st.title("🩺 Diabetes Risk Predictor")
st.caption("Enter a person's health details. Six machine-learning models predict diabetes risk. "
           "Headline verdict uses SVM (linear) — the best model by AUC (0.81).")

loaded = load_everything()
if loaded is None:
    st.error("Models not found. Run this first:  `venv\\Scripts\\python.exe src\\save_models.py`")
    st.stop()
feature_order, scaler, models = loaded

# --- Input widgets ------------------------------------------------------
GENHLTH = {1: "1 - Excellent", 2: "2 - Very good", 3: "3 - Good", 4: "4 - Fair", 5: "5 - Poor"}
AGE = {1: "18-24", 2: "25-29", 3: "30-34", 4: "35-39", 5: "40-44", 6: "45-49", 7: "50-54",
       8: "55-59", 9: "60-64", 10: "65-69", 11: "70-74", 12: "75-79", 13: "80+"}
EDU = {1: "1 - None", 2: "2 - Elementary", 3: "3 - Some high school", 4: "4 - High school grad",
       5: "5 - Some college", 6: "6 - College grad"}
INC = {1: "<$10k", 2: "$10-15k", 3: "$15-20k", 4: "$20-25k", 5: "$25-35k", 6: "$35-50k",
       7: "$50-75k", 8: "$75k+"}

st.subheader("Health profile")
c1, c2, c3 = st.columns(3)
with c1:
    bmi = st.slider("BMI", 12, 60, 33)
    age = st.selectbox("Age bracket", list(AGE), index=9, format_func=lambda k: AGE[k])
    genhlth = st.selectbox("General health", list(GENHLTH), index=3, format_func=lambda k: GENHLTH[k])
    sex = st.radio("Sex", [0, 1], index=1, format_func=lambda v: "Female" if v == 0 else "Male", horizontal=True)
with c2:
    highbp = st.toggle("High blood pressure", value=True)
    highchol = st.toggle("High cholesterol", value=True)
    cholcheck = st.toggle("Cholesterol check (5 yrs)", value=True)
    stroke = st.toggle("Had a stroke", value=False)
    heart = st.toggle("Heart disease / attack", value=False)
    diffwalk = st.toggle("Difficulty walking", value=True)
with c3:
    smoker = st.toggle("Smoker (100+ cigs)", value=True)
    physact = st.toggle("Physically active", value=False)
    fruits = st.toggle("Eats fruit daily", value=False)
    veggies = st.toggle("Eats veggies daily", value=True)
    alcohol = st.toggle("Heavy alcohol use", value=False)
    healthcare = st.toggle("Has healthcare", value=True)
    nodoc = st.toggle("Skipped doctor (cost)", value=False)

c4, c5, c6 = st.columns(3)
with c4:
    menthlth = st.slider("Bad mental-health days (30)", 0, 30, 5)
with c5:
    physhlth = st.slider("Bad physical-health days (30)", 0, 30, 10)
with c6:
    education = st.selectbox("Education", list(EDU), index=3, format_func=lambda k: EDU[k])
    income = st.selectbox("Income", list(INC), index=3, format_func=lambda k: INC[k])

case = {
    "HighBP": int(highbp), "HighChol": int(highchol), "CholCheck": int(cholcheck), "BMI": bmi,
    "Smoker": int(smoker), "Stroke": int(stroke), "HeartDiseaseorAttack": int(heart),
    "PhysActivity": int(physact), "Fruits": int(fruits), "Veggies": int(veggies),
    "HvyAlcoholConsump": int(alcohol), "AnyHealthcare": int(healthcare), "NoDocbcCost": int(nodoc),
    "GenHlth": genhlth, "MentHlth": menthlth, "PhysHlth": physhlth, "DiffWalk": int(diffwalk),
    "Sex": sex, "Age": age, "Education": education, "Income": income,
}

# Engineered features — MUST match src/common.py::engineer_features exactly,
# because the models were trained on these 3 extra columns (feature_order has 24).
# BMI_category: clinical bands via pd.cut(bins=[0,25,30,35,inf], right=False).
case["BMI_category"] = 0 if bmi < 25 else 1 if bmi < 30 else 2 if bmi < 35 else 3
case["TotalUnhealthyDays"] = int(menthlth) + int(physhlth)
case["CardioRiskScore"] = (
    int(highbp) + int(highchol) + int(heart) + int(stroke) + int(smoker)
)

# --- Predict ------------------------------------------------------------
if st.button("🔮 Predict", type="primary", use_container_width=True):
    row = pd.DataFrame([[case[f] for f in feature_order]], columns=feature_order)
    row_s = pd.DataFrame(scaler.transform(row), columns=feature_order)

    preds = {}
    for name, (_, kind) in MODEL_FILES.items():
        model = models[name]
        x = row if kind == "raw" else row_s
        p = int(model.predict(x)[0])
        conf = float(model.predict_proba(x)[0][1]) if hasattr(model, "predict_proba") else None
        preds[name] = (p, conf)

    # Headline verdict (SVM linear).
    hp, hc = preds["SVM (linear)"]
    votes = sum(p for p, _ in preds.values())
    st.divider()
    if hp == 1:
        st.error(f"### 🔴 Headline verdict: **DIABETIC**" +
                 (f"  ({hc*100:.0f}% confident)" if hc is not None else ""))
    else:
        st.success(f"### 🟢 Headline verdict: **NOT DIABETIC**" +
                   (f"  ({(1-hc)*100:.0f}% confident)" if hc is not None else ""))
    st.caption(f"Model agreement: {votes} of {len(preds)} models predict DIABETIC.")

    st.subheader("All six models")
    table = pd.DataFrame([
        {"Model": n, "Prediction": "DIABETIC" if p == 1 else "not diabetic",
         "Confidence (diabetic)": f"{c*100:.0f}%" if c is not None else "—"}
        for n, (p, c) in preds.items()
    ])
    st.dataframe(table, use_container_width=True, hide_index=True)
    st.caption("Note: this is a class project for learning, not a medical tool.")

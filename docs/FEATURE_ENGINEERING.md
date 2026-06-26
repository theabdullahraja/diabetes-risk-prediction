# Feature Engineering

Three new features were created and added to the canonical data pipeline in
`src/common.py::engineer_features`. Every model receives them automatically via
`common.get_split()` and `common.get_scaled_split()`.

---

## 1. BMI_category

- **Why:** Diabetes risk does not rise linearly with BMI — it jumps at clinically
  recognised thresholds (overweight, obese, severely obese). An ordinal categorical
  band captures these non-linear threshold effects better than the raw continuous
  value for threshold-sensitive classifiers such as Decision Tree and KNN.

- **How:** `pd.cut(BMI, bins=[0, 25, 30, 35, inf], labels=[0, 1, 2, 3], right=False)`
  — each lower bound is inclusive (right=False). The four bands are:
  - 0 = underweight / normal (BMI < 25)
  - 1 = overweight (25 <= BMI < 30)
  - 2 = obese (30 <= BMI < 35)
  - 3 = severely obese (BMI >= 35)

- **Domain relevance:** WHO and CDC standard BMI classification bands. Obesity is
  a primary modifiable risk factor for type-2 diabetes; the exact thresholds are
  used in clinical screening worldwide.

---

## 2. TotalUnhealthyDays

- **Why:** Mental health burden (MentHlth) and physical health burden (PhysHlth)
  are individually weaker predictors. Their combined total captures the overall
  poor-health burden in a single signal that is more strongly associated with
  chronic disease outcomes than either measure alone.

- **How:** `TotalUnhealthyDays = MentHlth + PhysHlth`
  Both source variables count the number of days in the past 30 days when the
  respondent felt mentally or physically unhealthy (range 0–30 each), giving a
  combined range of 0–60.

- **Domain relevance:** Total poor-health burden correlates with chronic disease
  including diabetes. Persistent physical and psychological ill-health are known
  comorbidities of metabolic syndrome and type-2 diabetes.

---

## 3. CardioRiskScore

- **Why:** High blood pressure, high cholesterol, heart disease, stroke, and
  smoking are individually binary flags but together form a cluster of
  cardiometabolic risk. A single count score summarises co-occurring risk more
  compactly than five separate binary columns, providing a metabolic-syndrome
  proxy that is interpretable and likely non-linearly associated with diabetes.

- **How:** `CardioRiskScore = HighBP + HighChol + HeartDiseaseorAttack + Stroke + Smoker`
  Each of the five source columns is a binary 0/1 indicator; their sum ranges
  from 0 (no risk factors) to 5 (all five risk factors present).

- **Domain relevance:** Cardiometabolic conditions share a common biological risk
  pathway with type-2 diabetes (insulin resistance, chronic inflammation, visceral
  adiposity). The metabolic syndrome definition itself combines several of these
  factors as co-occurring criteria.

---

*All three features are implemented in `src/common.py::engineer_features` and are
present in every train/test split produced by `common.get_split()` and
`common.get_scaled_split()`, ensuring every model in the comparison benefits from
the same engineered feature set.*

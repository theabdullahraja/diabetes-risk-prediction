# Data Dictionary — CDC Diabetes Health Indicators (BRFSS 2015)

253,680 survey responses, 22 columns. All values are numeric. Source: CDC
Behavioral Risk Factor Surveillance System 2015, via Kaggle
(alexteboul/diabetes-health-indicators-dataset), imbalanced binary version.

**The target (what we predict):**

| Column | Meaning | Values |
|--------|---------|--------|
| `Diabetes_binary` | Does this person have diabetes? | 0 = No, 1 = Yes (Yes = 13.9%) |

**Binary health conditions (0 = No, 1 = Yes):**

| Column | Meaning |
|--------|---------|
| `HighBP` | Has high blood pressure |
| `HighChol` | Has high cholesterol |
| `CholCheck` | Had a cholesterol check in past 5 years |
| `Stroke` | Ever told they had a stroke |
| `HeartDiseaseorAttack` | Has coronary heart disease or had a heart attack |
| `DiffWalk` | Has serious difficulty walking or climbing stairs |

**Binary lifestyle / behavior (0 = No, 1 = Yes):**

| Column | Meaning |
|--------|---------|
| `Smoker` | Has smoked ≥100 cigarettes in their life |
| `PhysActivity` | Did physical activity in past 30 days (not job-related) |
| `Fruits` | Eats fruit 1+ times per day |
| `Veggies` | Eats vegetables 1+ times per day |
| `HvyAlcoholConsump` | Heavy drinker (men >14 drinks/wk, women >7) |

**Binary healthcare access (0 = No, 1 = Yes):**

| Column | Meaning |
|--------|---------|
| `AnyHealthcare` | Has any health coverage |
| `NoDocbcCost` | Couldn't see a doctor in past year due to cost |

**Continuous / numeric:**

| Column | Meaning | Range in data |
|--------|---------|---------------|
| `BMI` | Body Mass Index | 12 – 98 (mean ≈ 28.4) |
| `MentHlth` | Days mental health was "not good" in past 30 | 0 – 30 |
| `PhysHlth` | Days physical health was "not good" in past 30 | 0 – 30 |

**Ordinal coded scales (the ones you must NOT read as raw numbers):**

| Column | Meaning | Encoding |
|--------|---------|----------|
| `GenHlth` | Self-rated general health | 1 = Excellent → 5 = Poor (lower is better) |
| `Age` | Age bracket (NOT years) | 1 = 18-24, 2 = 25-29, … 13 = 80+ (5-year bands) |
| `Education` | Highest education level | 1 = none/kindergarten → 6 = college graduate |
| `Income` | Annual household income tier | 1 = <$10k → 8 = ≥$75k |

**Demographic:**

| Column | Meaning | Values |
|--------|---------|--------|
| `Sex` | Biological sex | 0 = Female, 1 = Male |

---

## Why the coded scales matter

`Age`, `GenHlth`, `Education`, `Income` are **ordinal codes**, not measurements.
"Age = 9" means the 9th age bracket (~60-64), not 9 years old. Treating them as
raw numbers is fine for most ML models here (the order is meaningful), but when
interpreting results and clusters we describe them by what the code *means*, not
the number. `GenHlth` is reverse-scaled: 1 is best, 5 is worst.

---
*Compiled 2026-06-13 during Phase 1 (DATA-04).*

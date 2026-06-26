# Diabetes Risk Prediction

An end-to-end machine-learning project that predicts whether a person is diabetic
from everyday health and lifestyle indicators, using the CDC BRFSS 2015 survey.
It compares six classifiers, adds a regression and a clustering view, and includes
a dedicated overfitting study and an interactive Streamlit demo.

> A learning project focused on honest model evaluation under class imbalance —
> the code favors clarity over cleverness so every step is easy to follow.

## Highlights

- **Dataset:** CDC BRFSS 2015 — 253,680 rows → **229,474 after dedup**, 21 features (15.3% diabetic).
- **Models compared:** Decision Tree, Random Forest, KNN, Naive Bayes, SVM (linear), SVM (RBF).
- **Best classifier:** **SVM (linear), AUC ≈ 0.81**, recall 0.77 on the diabetic class.
- **Feature engineering:** 3 engineered features (BMI category, total unhealthy days, cardio-risk score) — **all 3 landed in the top-12 by importance**.
- **"Accuracy lies" study:** KNN reaches 0.85 accuracy but only 0.16 recall (vs a 0.85 majority baseline) — AUC and recall are the honest metrics under class imbalance.
- **Overfitting study:** an unconstrained Decision Tree hits 0.995 train / 0.774 test (22-pt gap); constraining `max_depth=5` closes it (CV 0.8515 ± 0.0009).

## Results at a glance

| Model | Accuracy | Recall (diabetic) | AUC |
|-------|----------|-------------------|-----|
| **SVM (linear)** | 0.713 | **0.768** | **0.811** |
| SVM (RBF) | 0.714 | 0.752 | 0.794 |
| Random Forest | 0.809 | 0.434 | 0.781 |
| Naive Bayes | 0.757 | 0.600 | 0.775 |
| KNN | 0.847 | 0.159 | 0.768 |
| Decision Tree | 0.778 | 0.284 | 0.576 |

Full figures are in `outputs/figures/` and the source-of-truth metrics in `outputs/results/`.

## Tech stack

Python · pandas · scikit-learn · matplotlib · seaborn · Streamlit · Jupyter

## Project structure

```
diabetes-risk-prediction/
├── src/                 # pipeline: load, EDA, classification, overfitting, comparison, model save/predict
├── notebook/            # assembled analysis notebook
├── data/                # CDC BRFSS 2015 dataset (CSV)
├── outputs/
│   ├── figures/         # 12 generated charts
│   └── results/         # metrics (JSON/CSV/MD) — source of truth for every number
├── docs/                # feature-engineering, data dictionary, comparative analysis, discussion
├── app.py               # Streamlit interactive predictor
└── requirements.txt
```

## Quick start

```bash
# 1. (optional) create a virtual environment
python -m venv venv
# Windows: venv\Scripts\activate    |    macOS/Linux: source venv/bin/activate

# 2. install dependencies
pip install -r requirements.txt

# 3. regenerate figures / train models
python src/step3_eda.py          # 12 figures -> outputs/figures/
python src/save_models.py        # fit & save models (needed for app.py / predict.py)

# 4. launch the interactive predictor
streamlit run app.py             # http://localhost:8501
```

The dataset is bundled in `data/`. To re-download it instead: `python src/download_data.py`.

## License

[MIT](LICENSE)

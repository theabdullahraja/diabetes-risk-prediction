# RERUN_METRICS.md — Authoritative Regenerated Numbers (06-03)

**Generated:** Phase 06, Plan 03 — pipeline re-run on engineered features
**Source of truth for:** Plans 04 (comparative analysis), 05 (discussion), 06 (report/slides)
**Features used:** All 21 original survey columns + 3 engineered features (BMI_category, TotalUnhealthyDays, CardioRiskScore)
**Dataset:** 229,474 rows after dedup | 183,579 train / 45,895 test | Diabetic rate: 15.3%

---

## 1. Classifier Comparison Table (sorted by AUC)

| Model | Accuracy | Precision (diab) | Recall (diab) | F1 (diab) | AUC |
|-------|----------|------------------|---------------|-----------|-----|
| SVM (linear) | 0.7127 | 0.3181 | 0.7678 | 0.4498 | **0.8113** |
| SVM (RBF) | 0.7143 | 0.3171 | 0.7521 | 0.4461 | 0.7935 |
| Random Forest | 0.8092 | 0.3889 | 0.4338 | 0.4101 | 0.7806 |
| Naive Bayes | 0.7569 | 0.3352 | 0.5995 | 0.4300 | 0.7748 |
| KNN | 0.8472 | 0.5018 | 0.1591 | 0.2416 | 0.7683 |
| Decision Tree | 0.7777 | 0.2781 | 0.2841 | 0.2811 | **0.5761** |

- **Best model:** SVM (linear) — AUC 0.8113, Recall 0.7678
- **Worst model:** Decision Tree — AUC 0.5761 (barely above random; single unstable tree)

---

## 2. The "Accuracy Lies" Demonstration

Under class imbalance (85% non-diabetic), accuracy alone is misleading:

| | Accuracy | Recall (diabetics caught) |
|---|---|---|
| KNN | 0.8472 | 0.1591 (misses 84% of diabetics!) |
| SVM (linear) — best model | 0.7127 | 0.7678 (catches 77% of diabetics) |
| Majority baseline (predict "no diabetes" always) | 0.8471 | 0.0000 |

Key insight: KNN looks almost as good as the majority baseline (0.847 vs 0.847 accuracy),
yet the SVM with *lower* accuracy catches nearly 5x more actual diabetics. AUC and Recall
are the honest metrics here.

---

## 3. Overfitting Headline

**Unconstrained Decision Tree (no depth limit):**
- Train accuracy: 0.9946 | Test accuracy: 0.7744 | **Gap: 0.2202** (22-point overfit)
- Tree grown to 40 levels with 36,509 leaves — memorized 183k training rows

**Fix — limit tree depth:**
- Best limited depth: **max_depth=5** (test accuracy 0.8522)
- Gap eliminated; generalizes correctly

**Cross-Validation (5-fold stability check):**
- Constrained tree (depth 5): mean 0.8515 ± 0.0009 → stable, not a fluke
- Random Forest:               mean 0.8441 ± 0.0005 → even more stable (ensemble effect)

---

## 4. Random Forest Feature Importances — Top 12 (engineered features flagged with *)

| Rank | Feature | Importance |
|------|---------|------------|
| 1 | Age | 0.1268 |
| 2 | BMI | 0.1206 |
| 3 | Income | 0.0864 |
| 4 | GenHlth | 0.0858 |
| 5 | **TotalUnhealthyDays** * | 0.0630 |
| 6 | Education | 0.0610 |
| 7 | **CardioRiskScore** * | 0.0570 |
| 8 | HighBP | 0.0533 |
| 9 | PhysHlth | 0.0506 |
| 10 | MentHlth | 0.0389 |
| 11 | **BMI_category** * | 0.0347 |
| 12 | Fruits | 0.0298 |

*\* Engineered feature — proves that feature construction adds signal beyond raw survey items.*

All three engineered features entered the top-12 ranking:
- TotalUnhealthyDays (rank 5, importance 0.063) — combined wellbeing burden stronger than MentHlth or PhysHlth alone
- CardioRiskScore (rank 7, importance 0.057) — metabolic-syndrome proxy captures cardiometabolic risk pathway
- BMI_category (rank 11, importance 0.035) — threshold-based BMI bands capture non-linear clinical risk

---

## 5. Quick-Reference Numbers for Downstream Plans

| Metric | Value |
|--------|-------|
| Best model | SVM (linear) |
| Best AUC | 0.8113 |
| Worst model | Decision Tree |
| Worst AUC | 0.5761 |
| RF AUC | 0.7806 |
| Overfitting gap (unconstrained DT) | 0.2202 |
| Best depth (constrained DT) | 5 |
| DT CV mean ± std | 0.8515 ± 0.0009 |
| RF CV mean ± std | 0.8441 ± 0.0005 |
| KNN accuracy | 0.8472 |
| KNN recall | 0.1591 |
| SVM-linear recall | 0.7678 |
| Majority baseline accuracy | 0.8471 |
| Top RF feature | Age (0.1268) |
| Engineered features in top-12 | 3 of 3 (TotalUnhealthyDays, CardioRiskScore, BMI_category) |

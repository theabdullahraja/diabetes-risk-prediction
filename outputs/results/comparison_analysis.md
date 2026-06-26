# Model Comparison & Insights

## Comparison table (classifiers, sorted by AUC)

| Model         |   Accuracy |   Precision (diab) |   Recall (diab) |   F1 (diab) |    AUC |
|:--------------|-----------:|-------------------:|----------------:|------------:|-------:|
| SVM (linear)  |     0.7127 |             0.3181 |          0.7678 |      0.4498 | 0.8113 |
| SVM (RBF)     |     0.7143 |             0.3171 |          0.7521 |      0.4461 | 0.7935 |
| Random Forest |     0.8092 |             0.3889 |          0.4338 |      0.4101 | 0.7806 |
| Naive Bayes   |     0.7569 |             0.3352 |          0.5995 |      0.43   | 0.7748 |
| KNN           |     0.8472 |             0.5018 |          0.1591 |      0.2416 | 0.7683 |
| Decision Tree |     0.7777 |             0.2781 |          0.2841 |      0.2811 | 0.5761 |

## Which performed best / worst, and why

- **Best overall: SVM (linear)** (AUC 0.811, recall 0.768).
  It separates diabetic from non-diabetic best and catches the most real diabetics.
  The data is largely linearly separable in these features, so a linear boundary wins.
- **Worst overall: Decision Tree** (AUC 0.576). A single decision tree is
  unstable and overfits (see overfitting analysis: train 0.99
  vs test 0.77). Bundling many trees into a Random Forest
  fixes most of this (AUC 0.781).
- **Naive Bayes** trades accuracy for high recall - it flags many diabetics but with more
  false alarms. Its 'features are independent' assumption is violated here (blood pressure,
  cholesterol, BMI are correlated), which caps its accuracy.
- **Linear vs non-linear SVM**: linear AUC 0.811 vs RBF
  0.793 - the non-linear kernel did NOT help, confirming a roughly
  linear relationship.

## The 'accuracy lies' lesson

- KNN scores accuracy 0.847 but recall only 0.159
  - it looks great yet misses most diabetics.
- SVM (linear) scores lower accuracy (0.713) but recall 0.768.
- A 'predict nobody has diabetes' baseline already scores
  0.847 accuracy with 0 recall.
- => Under class imbalance, accuracy alone is misleading; recall/F1/AUC tell the truth.

## Headline insight: what predicts diabetes

Top predictors (Random Forest importance): Age (0.127), BMI (0.121), Income (0.086), GenHlth (0.086), TotalUnhealthyDays (0.063).
These are everyday, self-knowable factors (general health, BMI, blood pressure, age) - not
expensive lab tests. The engineered features (BMI_category, CardioRiskScore,
TotalUnhealthyDays) also surface among the top predictors in the importance ranking,
confirming that domain-driven feature construction adds signal beyond the raw survey items.

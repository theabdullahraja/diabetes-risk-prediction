# Comparative Analysis (Task 7)

**Dataset:** CDC Diabetes Health Indicators (BRFSS 2015)
**Records:** 229,474 rows after deduplication | 183,579 train / 45,895 test | Diabetic rate: 15.3%
**Features:** 21 original survey columns + 3 engineered features (BMI_category, TotalUnhealthyDays, CardioRiskScore) = 24 total
**Source of numbers:** outputs/results/RERUN_METRICS.md (regenerated in Phase 06, Plan 03)

---

## Classifier Comparison Table (sorted by AUC)

| Model | Accuracy | Precision (diab) | Recall (diab) | F1 (diab) | AUC |
|-------|----------|------------------|---------------|-----------|-----|
| SVM (linear) | 0.7127 | 0.3181 | 0.7678 | 0.4498 | **0.8113** |
| SVM (RBF) | 0.7143 | 0.3171 | 0.7521 | 0.4461 | 0.7935 |
| Random Forest | 0.8092 | 0.3889 | 0.4338 | 0.4101 | 0.7806 |
| Naive Bayes | 0.7569 | 0.3352 | 0.5995 | 0.4300 | 0.7748 |
| KNN | 0.8472 | 0.5018 | 0.1591 | 0.2416 | 0.7683 |
| Decision Tree | 0.7777 | 0.2781 | 0.2841 | 0.2811 | 0.5761 |

**Best model:** SVM (linear) — AUC 0.8113, Recall 0.7678 (catches 77% of actual diabetics)
**Worst model:** Decision Tree — AUC 0.5761 (barely above chance; severe overfitting to training data)

---

## Per-Algorithm Analysis (Task 7 — 8 Questions Each)

### KNN (K-Nearest Neighbours)

**Q1 — Why did it perform well?**
KNN achieved the highest raw accuracy among all models (0.8472) because the dominant non-diabetic class (84.7%) is densely clustered in feature space. By majority-voting from its nearest neighbours, KNN reliably predicts "no diabetes" for most inputs, which coincidentally matches ground truth most of the time. It also attained a respectable AUC of 0.7683, meaning it does distinguish the classes better than random when evaluated across all thresholds.

**Q2 — Why did it perform poorly?**
KNN's recall for diabetics is only 0.1591 — it misses 84% of actual diabetic patients. Without a class-weight mechanism, KNN's votes are dominated by the 84.7% majority class. When a diabetic point lives in a neighbourhood that is mostly non-diabetic (a frequent occurrence at a 15.3% prevalence), it is outvoted and misclassified. The F1 score of 0.2416 confirms the severe imbalance between precision and recall.

**Q3 — How did dataset characteristics influence performance?**
The 15.3% class imbalance is the dominant negative factor; KNN has no built-in imbalance correction (class_weight is not available for KNeighborsClassifier). The 24-dimensional feature space also compresses meaningful distance signals — adding engineered features (TotalUnhealthyDays, CardioRiskScore, BMI_category) beyond the original 21 means neighbour distances incorporate more axes, diluting the discriminative ones.

**Q4 — What assumptions does the algorithm make?**
KNN assumes that similar feature vectors correspond to similar class labels (the locality assumption). It implicitly assumes that all features are measured on comparable scales so that Euclidean distance is meaningful. It also assumes that local structure (the k nearest points) is representative of class membership, which breaks down when class prevalence is highly skewed.

**Q5 — Was it affected by feature scaling?**
Yes — strongly. KNN uses Euclidean distance, so unscaled features with large numerical ranges (e.g., BMI ranging 12–98, versus binary 0/1 indicators) would dominate the distance calculation. In this pipeline, KNN uses the StandardScaler-transformed split (common.get_scaled_split()), which ensures every feature contributes proportionally.

**Q6 — Was it affected by class imbalance?**
Yes — severely. KNN lacks a class_weight parameter. With 85% non-diabetic neighbours dominating every local vote, the classifier effectively defaults toward the majority class. This is evidenced by recall 0.1591 — the lowest recall of all five classifiers. The "accuracy lies" comparison shows KNN's accuracy (0.8472) is indistinguishable from the majority baseline (0.8471), yet it catches almost no diabetics.

**Q7 — Was it affected by dimensionality?**
Yes. KNN is well-known to suffer from the curse of dimensionality: as the number of features grows, all pairwise distances converge, and the concept of "nearest neighbour" loses meaning. With 24 features (21 original + 3 engineered), this dataset is moderately high-dimensional for a distance-based method. Tree-based and linear methods are less vulnerable to this effect.

**Q8 — Was it prone to overfitting or underfitting?**
KNN is prone to overfitting at very low k (memorising training data) or underfitting at very high k (over-smoothing). At typical k values, it sits between the two extremes. However, its fundamental limitation here is not variance (overfitting) but structural bias: it cannot learn a global class boundary that offsets the imbalance, so it systematically underpredicts the minority class at test time.

---

### Decision Tree

**Q1 — Why did it perform well?**
A constrained Decision Tree (max_depth=5) actually performed well on accuracy (0.8522) and cross-validated at 0.8515 ± 0.0009, showing the architecture is capable once depth is controlled. The tree exploits the dataset's roughly axis-aligned decision boundaries — clinical thresholds like GenHlth level, BMI category, and age ranges map naturally to binary splits.

**Q2 — Why did it perform poorly?**
The unconstrained Decision Tree produced an AUC of only 0.5761 — barely above random. The problem is extreme overfitting: the unconstrained tree grew to 40 levels with 36,509 leaves, achieving training accuracy of 0.9946 but test accuracy of only 0.7744 (overfitting gap = 0.2202). It memorised the 183,579 training rows instead of learning generalizable patterns.

**Q3 — How did dataset characteristics influence performance?**
The 229,474-row dataset amplified the overfitting risk: with so many training samples, an unconstrained tree had enough data to grow very deep and find spurious splits. The 24-feature space (including engineered features with continuous-valued interactions) gave the tree many splitting opportunities. Setting max_depth=5 forced the tree to find the five most discriminative split levels, which aligned well with the dataset's few dominant predictors (GenHlth, BMI, Age, HighBP).

**Q4 — What assumptions does the algorithm make?**
Decision Trees assume that the target variable can be predicted by a hierarchical sequence of threshold tests on individual features. They implicitly assume features have axis-aligned decision boundaries (no interaction terms unless explicitly created). They do not assume feature independence or Gaussian distributions, making them distribution-free.

**Q5 — Was it affected by feature scaling?**
No. Decision Trees split on one feature at a time using threshold comparisons. The actual scale of a feature does not change whether a threshold split improves the Gini impurity — only the rank ordering matters. This makes Decision Trees invariant to monotone transformations of any individual feature.

**Q6 — Was it affected by class imbalance?**
Yes, but it was mitigated. class_weight='balanced' was set, causing the tree to assign higher misclassification costs to the diabetic minority class. This explains why the constrained tree achieves better recall (0.2841 in the unconstrained version; substantially better at depth 5) than KNN, despite KNN having higher raw accuracy.

**Q7 — Was it affected by dimensionality?**
Modestly. Decision Trees evaluate one feature at a time per split, so they do not suffer from the curse of dimensionality in the same way as distance-based methods. However, adding more features increases the chance the tree will select a less-informative feature for a split (especially when unconstrained), wasting depth levels on noise. With depth constrained to 5, only the top 5 most discriminative splits are learned.

**Q8 — Was it prone to overfitting or underfitting?**
Strongly prone to overfitting. The unconstrained tree is the canonical overfitting example in this project: train accuracy 0.9946 vs test accuracy 0.7744, a gap of 0.2202 (22 percentage points). The fix — limiting max_depth to 5 — eliminates the gap entirely, and cross-validation confirms stability (0.8515 ± 0.0009). This is the primary lesson of the overfitting analysis: a single unconstrained tree learns by memorisation, not generalisation.

---

### Random Forest

**Q1 — Why did it perform well?**
Random Forest achieved AUC 0.7806 and accuracy 0.8092 with strong stability (CV: 0.8441 ± 0.0005). The ensemble method averages predictions from many decorrelated trees, which cancels out individual tree variance and reduces overfitting dramatically. Feature bagging (selecting a random subset of features at each split) ensures different trees specialise in different subsets of the 24 features, collectively covering the full signal.

**Q2 — Why did it perform poorly?**
Recall for diabetics was only 0.4338 — better than KNN but still misses over half of diabetic patients. The ensemble's tendency to vote conservatively on ambiguous cases, combined with the 15.3% minority prevalence, means the forest often assigns the non-diabetic label when evidence is mixed. Its AUC (0.7806) is also below SVM linear (0.8113), suggesting the linear separability of this dataset favours a margin-based classifier over a tree ensemble.

**Q3 — How did dataset characteristics influence performance?**
Random Forest benefited greatly from the engineered features: TotalUnhealthyDays (rank 5, importance 0.0630), CardioRiskScore (rank 7, importance 0.0570), and BMI_category (rank 11, importance 0.0347) all entered the top-12 importance ranking, confirming that domain-driven feature construction added discriminative signal. The top four predictors — Age (0.1268), BMI (0.1206), Income (0.0864), GenHlth (0.0858) — reflect everyday health indicators that genuinely correlate with diabetes risk.

**Q4 — What assumptions does the algorithm make?**
Random Forest assumes that averaging many low-correlation, moderate-accuracy trees produces a better overall predictor than any single tree (the variance reduction principle). Each tree is a distribution-free estimator that makes no assumptions about feature distributions or linear separability. The key requirement is that individual trees have some signal (better than random) and that trees are sufficiently decorrelated to cancel errors.

**Q5 — Was it affected by feature scaling?**
No. Like a single Decision Tree, Random Forest uses axis-aligned splits and is therefore scale-invariant. Applying StandardScaler to the RF input would change nothing about predictions. This is why common.get_split() (unscaled) is used for RF in this pipeline, while KNN and SVM use the scaled version.

**Q6 — Was it affected by class imbalance?**
Yes, but managed via class_weight='balanced'. This setting reweights each training sample inversely proportional to class frequency, giving diabetic samples (15.3%) approximately 5.5x the weight of non-diabetic samples during tree construction. Without this, the forest would heavily bias toward the majority class, similar to KNN's behaviour.

**Q7 — Was it affected by dimensionality?**
Random Forest handles high dimensionality well. By selecting a random subset of sqrt(n_features) ≈ 5 features at each split across 24 features, it implicitly performs feature selection at every node, preventing any single noisy or redundant feature from dominating every tree. This makes it more robust to added dimensions than KNN.

**Q8 — Was it prone to overfitting or underfitting?**
Random Forest is inherently resistant to overfitting relative to a single tree, because averaging many decorrelated trees reduces variance without increasing bias. Cross-validation confirms this: CV mean 0.8441 ± 0.0005, with the extremely small standard deviation (0.0005) showing near-zero variance across folds. This is the contrast case to the Decision Tree — the ensemble mechanism turns the high-variance single tree into a stable, generalisable model.

---

### Naive Bayes

**Q1 — Why did it perform well?**
Naive Bayes (GaussianNB) achieved AUC 0.7748 and recall 0.5995 — the second-highest recall across all classifiers. It learns the probability of each class and updates it multiplicatively for each feature, which makes it effective at flagging minority-class cases even without explicit class weighting. Its simplicity also means it requires very few parameters and is robust to small training sets.

**Q2 — Why did it perform poorly?**
The independence assumption is demonstrably violated in this dataset: BMI and GenHlth are correlated (r = 0.21), HighBP and HighChol co-occur through a shared cardiovascular pathway (r = 0.28), and GenHlth and PhysHlth are strongly dependent (r = 0.52). Worse, the engineered CardioRiskScore is by construction a linear combination of HighBP, HighChol, HeartDiseaseorAttack, Stroke, and Smoker — a direct, deterministic violation of conditional independence. This caps the classifier's precision at 0.3352 and accuracy at 0.7569 because correlated features are double-counted in the likelihood product.

**Q3 — How did dataset characteristics influence performance?**
The predominantly binary/ordinal feature distribution is partly problematic for GaussianNB, which assumes Gaussian (bell-curve) distributions for each feature within each class. Survey features like HighBP (0/1), Smoker (0/1), and PhysActivity (0/1) are Bernoulli, not Gaussian. This mismatch slightly degrades the probability estimates. BernoulliNB would be theoretically more appropriate but was out of scope for this assignment.

**Q4 — What assumptions does the algorithm make?**
Naive Bayes assumes (1) conditional independence of features given the class label (the "naive" assumption), and (2) that each feature's class-conditional distribution is Gaussian (for GaussianNB). It also implicitly assumes that the training class frequencies are representative of the true prior probabilities, making it sensitive to imbalanced priors.

**Q5 — Was it affected by feature scaling?**
Mildly. GaussianNB estimates the mean and variance of each feature per class. While the classification boundary changes with absolute scale (the Gaussian parameters shift), the relative ranking of class probabilities is not as dramatically affected as in distance-based methods. In this pipeline, Naive Bayes uses the scaled split (common.get_scaled_split()), ensuring consistent parameter estimation across features with different natural ranges.

**Q6 — Was it affected by class imbalance?**
Yes. GaussianNB incorporates the class prior probability directly (P(diabetic) ≈ 0.153, P(non-diabetic) ≈ 0.847). Unlike tree methods, GaussianNB has no class_weight parameter — the imbalanced prior is used as-is. This biases the posterior probability toward non-diabetic predictions, but Naive Bayes's high recall (0.5995) suggests its likelihood ratios are strong enough that diabetic features still produce elevated posterior probabilities for diabetics.

**Q7 — Was it affected by dimensionality?**
Less than KNN, but it is affected differently. With 24 features and the independence assumption, the joint likelihood becomes a product of 24 terms. If some features carry redundant information (like the engineered CardioRiskScore overlapping with HighBP, HighChol, etc.), they are treated as independent and their probabilities multiplied, artificially amplifying signals that should only count once. This leads to overconfident probability estimates.

**Q8 — Was it prone to overfitting or underfitting?**
Naive Bayes is prone to underfitting due to its strong independence assumption. By treating all features as conditionally independent, it cannot model feature interactions that are genuinely important for diabetes prediction (e.g., the interaction of high BMI with poor general health). However, it rarely overfits because its parameter count is tiny (2 parameters per feature per class), making it less sensitive to training set size. Its AUC of 0.7748 reflects a model that captures the main signal but misses interaction effects.

---

### SVM (Linear and RBF)

**Q1 — Why did it perform well?**
SVM (linear) achieved the best AUC of all classifiers: 0.8113, with the highest recall (0.7678) — it correctly identifies 77% of diabetic patients. SVM finds the maximum-margin hyperplane that separates classes, which is geometrically robust to individual misclassified points. The linear kernel's superiority over RBF (AUC 0.8113 vs 0.7935) confirms that the diabetes vs non-diabetes decision boundary is approximately linear in this 24-dimensional feature space — the features already capture the relevant signal without requiring complex nonlinear transformations.

**Q2 — Why did it perform poorly?**
SVM's accuracy is the lowest at 0.7127 (linear) and 0.7143 (RBF) — a direct consequence of prioritising recall over precision. With class_weight='balanced', the classifier accepts many false positives to catch more true diabetics, yielding precision of only 0.3181 (about 1 in 3 positive predictions is a true diabetic). For a medical screening use case this trade-off is intentional and desirable, but raw accuracy looks poor.

**Q3 — How did dataset characteristics influence performance?**
SVM was trained on a 20,000-row stratified subsample (due to the O(n^2) complexity of SVC on 183,579 rows), meaning it trained on approximately 11% of available data. Despite this, it achieved the best AUC, suggesting the decision boundary is well-defined and can be learned from a representative subsample. The dataset's near-linear separability — where lifestyle factors like age, BMI, general health, and blood pressure provide roughly proportional linear contributions to diabetes risk — makes the linear kernel the ideal architecture.

**Q4 — What assumptions does the algorithm make?**
SVM (linear) assumes that the two classes are linearly separable (or approximately so) in the feature space, and that the maximum-margin hyperplane generalises well. SVM (RBF) relaxes the linearity assumption by mapping data into an infinite-dimensional kernel space, but applies a radial locality assumption — nearby points are more similar. Both variants assume that the decision boundary can be described by support vectors (the closest points from each class to the margin), and that features are scaled comparably so the margin is meaningful.

**Q5 — Was it affected by feature scaling?**
Yes — strongly. SVM computes margins using dot products and distances in feature space. An unscaled feature with a large range (e.g., BMI) would dominate the margin calculation, effectively ignoring features on smaller scales (e.g., binary 0/1 indicators). In this pipeline, both SVM variants use the StandardScaler-transformed split (common.get_scaled_split()), which is a mandatory preprocessing step for SVMs.

**Q6 — Was it affected by class imbalance?**
Yes, but explicitly handled via class_weight='balanced'. This setting multiplies the C penalty parameter by n_samples / (n_classes * n_samples_in_class) for each class, giving diabetic misclassifications approximately 5.5x the penalty of non-diabetic misclassifications. This is what drives the high recall (0.7678 linear, 0.7521 RBF) at the cost of lower precision and accuracy.

**Q7 — Was it affected by dimensionality?**
Less than KNN. SVM's margin maximisation is controlled by the support vectors — a small subset of training points on the class boundary. The regularisation parameter C controls generalisation, making the classifier robust to additional irrelevant dimensions. However, in extremely high-dimensional spaces (thousands of features), SVMs can become less efficient; at 24 features, this is not a concern.

**Q8 — Was it prone to overfitting or underfitting?**
SVM is resistant to overfitting in this setting. The soft-margin formulation with regularisation parameter C balances fitting training data against maximising the margin. Because it was subsampled to 20,000 training rows and achieved AUC 0.8113 on the full 45,895-row test set, it clearly generalised beyond the subsample. The near-identical performance of linear and RBF kernels (0.8113 vs 0.7935) argues against overfitting to nonlinear training noise — if the RBF had overfitted, it would have scored higher on training data but lower on test data by a wider margin.

---

## Data Characteristic Investigation (Task 8)

This section investigates how the five classifiers respond to six key data characteristics present in the CDC Diabetes Health Indicators dataset. Each characteristic is discussed across all algorithms where relevant.

---

### Feature Scaling

Feature scaling has dramatically different impact across algorithms. KNN, Naive Bayes, and SVM all require scaled features and use the StandardScaler-transformed split (common.get_scaled_split()) in this pipeline: KNN's Euclidean distance is dominated by large-range unscaled features; SVM's margin calculation depends on feature magnitudes; and GaussianNB's Gaussian parameter estimates are more stable with standardised inputs. Decision Tree and Random Forest are completely invariant to scaling — they operate on threshold comparisons that are unaffected by monotone transformations — and therefore use the unscaled split (common.get_split()). In practice, applying StandardScaler to tree models changes nothing about predictions, while failing to scale KNN or SVM would drastically distort results.

---

### Feature Selection

The Random Forest importance ranking reveals that signal is concentrated in a small subset of the 24 features. The top four — Age (0.1268), BMI (0.1206), Income (0.0864), GenHlth (0.0858) — account for roughly 43% of the total predictive signal. All three engineered features entered the top-12: TotalUnhealthyDays (rank 5, importance 0.0630), CardioRiskScore (rank 7, importance 0.0570), BMI_category (rank 11, importance 0.0347). This suggests that aggressive feature selection (retaining only the top 8–10 features) would likely have minimal impact on RF and SVM performance but would benefit KNN significantly by reducing dimensionality and improving distance signal quality. In Naive Bayes, removing correlated features (e.g., removing individual HighBP/HighChol after including CardioRiskScore) would reduce the double-counting problem caused by violated independence.

---

### Class Imbalance

The 15.3% diabetic prevalence is the single most impactful dataset characteristic for algorithm performance. Algorithms differ sharply in how they handle it. Decision Tree, Random Forest, and SVM all used class_weight='balanced', which reweights minority-class errors proportionally to class frequency — this is why all three achieve recall > 0.28, with SVM reaching 0.7678. KNN and GaussianNB lack this mechanism: KNN's recall collapses to 0.1591, indistinguishable from the majority baseline (accuracy 0.8472 vs baseline 0.8471, recall 0.0000). The "accuracy lies" phenomenon is the direct consequence — a model predicting "no diabetes" for every patient would score 0.8471 accuracy, making raw accuracy a useless metric under this imbalance. AUC and recall are the honest metrics: AUC evaluates class discrimination across all thresholds, and recall measures whether the minority class is actually detected.

---

### Number of Features

This dataset has 24 features after engineering (21 original survey columns plus BMI_category, TotalUnhealthyDays, CardioRiskScore). The effect of feature count differs by algorithm. KNN is most sensitive: distance-based methods suffer from the curse of dimensionality as all pairwise distances converge in high-dimensional space, weakening the "nearest neighbour" concept. At 24 features this effect is moderate but measurable — reducing to the top 10 features by RF importance would likely improve KNN's minority-class recall by tightening clusters. Linear SVM handles additional features well because the high-dimensional space can actually improve margin separation (the kernel trick intuition). Decision Tree and Random Forest are robust — feature bagging in RF means each tree only sees approximately 5 of the 24 features at each split, implicitly performing feature selection at the node level and preventing individual noisy features from dominating.

---

### Presence of Noise

The CDC BRFSS dataset is based on self-reported telephone survey responses, introducing substantial noise: respondents may misremember or misreport their BMI, the number of unhealthy days in the past month, fruit and vegetable consumption, or health status. Ensemble methods (Random Forest) tolerate this noise best — averaging across 100+ trees means individual noisy training instances affect at most a fraction of trees, and their contribution is diluted. SVM's margin-based learning is also robust: the decision boundary is determined by support vectors (the points closest to the boundary), and noisy interior points have zero influence on the final hyperplane. A single Decision Tree is the most noise-sensitive: one noisy feature or one mislabelled instance near a decision boundary can cause the tree to choose a wrong split at any level, propagating the error through all subsequent splits. Naive Bayes is moderately robust because it averages class-conditional statistics (mean and variance) across all training instances, so individual noisy records are diluted by the training set size.

---

### Presence of Outliers

BMI is the most outlier-prone feature: clinically plausible BMI ranges from about 12 to 98 in this survey, with a long right tail (severely obese individuals). Tree-based methods (Decision Tree, Random Forest) are inherently robust to outliers because a threshold split only needs to correctly place the boundary somewhere along the feature's range — whether BMI extends to 70 or 98 does not change which side of the split threshold most training points fall on. The engineered feature BMI_category maps raw BMI into ordinal clinical bands (0=underweight/normal, 1=overweight, 2=obese, 3=severely obese), which effectively tames BMI outliers by capping sensitivity at clinical thresholds — any BMI above the "severely obese" threshold is treated equivalently. SVM and KNN are more sensitive to outliers because outliers with extreme feature values are either support vectors (SVM) that directly define the margin, or dominate distance calculations (KNN). StandardScaler partially mitigates this by centering features, but extreme outliers remain as influential high-standardised-score points. Random Forest's importance ranking consistently places BMI at rank 2 (importance 0.1206), confirming it is genuinely informative despite its skew — the ensemble extracts the signal without being destabilised by extreme values.

---

*Numbers cited from: outputs/results/RERUN_METRICS.md (Phase 06, Plan 03 — authoritative regenerated metrics)*


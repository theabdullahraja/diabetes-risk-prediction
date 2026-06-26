"""
Step 3 — Exploratory Data Analysis (EDA).

Produces the charts that reveal the story in the data BEFORE any modeling:
  - 02: BMI distribution, split by diabetes status
  - 03: correlation heatmap (how every feature relates to the target and each other)
  - 04: diabetes rate across key factors (the "what predicts diabetes" panel)
And prints a ranked list of which features correlate most with diabetes.

Runs on the de-duplicated canonical data (same data the models will use).

Run from the project root:
    venv\\Scripts\\python.exe src\\step3_eda.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

import common

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = PROJECT_ROOT / "outputs" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
TARGET = common.TARGET

print("=" * 70)
print("STEP 3 - EXPLORATORY DATA ANALYSIS")
print("=" * 70)

df = common.load_data()  # de-duplicated canonical data
print(f"\nAnalyzing {len(df):,} rows (after dropping exact duplicates).")
print(f"Diabetic rate: {df[TARGET].mean() * 100:.1f}%")

# ----------------------------------------------------------------------
# 02 — BMI distribution by diabetes status
# ----------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(8, 5))
for label, color, name in [(0, "#4C72B0", "No Diabetes"), (1, "#C44E52", "Diabetes")]:
    subset = df[df[TARGET] == label]["BMI"]
    ax.hist(subset, bins=50, alpha=0.6, color=color, label=name, density=True)
ax.set_xlim(10, 60)
ax.set_xlabel("BMI")
ax.set_ylabel("Proportion of group")
ax.set_title("BMI Distribution: Diabetic vs Non-Diabetic")
ax.legend()
fig.tight_layout()
fig.savefig(FIG_DIR / "02_bmi_distribution.png", dpi=120)
plt.close(fig)
print("\n[02] Saved BMI distribution chart.")
print(f"     Mean BMI - non-diabetic: {df[df[TARGET]==0]['BMI'].mean():.1f}"
      f"  |  diabetic: {df[df[TARGET]==1]['BMI'].mean():.1f}")

# ----------------------------------------------------------------------
# 03 — Correlation heatmap
# ----------------------------------------------------------------------
corr = df.corr()
fig, ax = plt.subplots(figsize=(13, 11))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0,
            square=True, cbar_kws={"shrink": 0.7}, annot_kws={"size": 7}, ax=ax)
ax.set_title("Correlation Heatmap (all features)")
fig.tight_layout()
fig.savefig(FIG_DIR / "03_correlation_heatmap.png", dpi=120)
plt.close(fig)
print("\n[03] Saved correlation heatmap.")

# Ranked correlation of each feature with the target.
target_corr = corr[TARGET].drop(TARGET).sort_values(key=np.abs, ascending=False)
print("\n[03b] Which features correlate most with diabetes? (ranked)")
for feat, val in target_corr.items():
    arrow = "+" if val > 0 else "-"
    print(f"      {arrow} {feat:<22} {val:+.3f}")

# ----------------------------------------------------------------------
# 04 — Diabetes rate across key factors (the insight panel)
# ----------------------------------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(13, 10))

# (a) by General Health (1=excellent .. 5=poor)
genhlth = df.groupby("GenHlth")[TARGET].mean() * 100
axes[0, 0].bar(genhlth.index, genhlth.values, color="#C44E52")
axes[0, 0].set_title("Diabetes rate by self-rated General Health")
axes[0, 0].set_xlabel("GenHlth (1=Excellent ... 5=Poor)")
axes[0, 0].set_ylabel("% with diabetes")

# (b) by Age bracket (1=18-24 .. 13=80+)
age = df.groupby("Age")[TARGET].mean() * 100
axes[0, 1].bar(age.index, age.values, color="#DD8452")
axes[0, 1].set_title("Diabetes rate by Age bracket")
axes[0, 1].set_xlabel("Age code (1=18-24 ... 13=80+)")
axes[0, 1].set_ylabel("% with diabetes")

# (c) by BMI band
bmi_bins = pd.cut(df["BMI"], bins=[0, 18.5, 25, 30, 35, 40, 100],
                  labels=["<18.5", "18.5-25", "25-30", "30-35", "35-40", "40+"])
bmi_rate = df.groupby(bmi_bins, observed=True)[TARGET].mean() * 100
axes[1, 0].bar(range(len(bmi_rate)), bmi_rate.values, color="#55A868")
axes[1, 0].set_xticks(range(len(bmi_rate)))
axes[1, 0].set_xticklabels(bmi_rate.index, rotation=0)
axes[1, 0].set_title("Diabetes rate by BMI band")
axes[1, 0].set_xlabel("BMI band")
axes[1, 0].set_ylabel("% with diabetes")

# (d) by High Blood Pressure (0/1)
hbp = df.groupby("HighBP")[TARGET].mean() * 100
axes[1, 1].bar(["No High BP", "High BP"], hbp.values, color="#8172B3")
axes[1, 1].set_title("Diabetes rate by High Blood Pressure")
axes[1, 1].set_ylabel("% with diabetes")

fig.suptitle("What predicts diabetes? Diabetes rate across key factors", fontsize=13)
fig.tight_layout()
fig.savefig(FIG_DIR / "04_diabetes_rate_by_factor.png", dpi=120)
plt.close(fig)
print("\n[04] Saved diabetes-rate-by-factor panel.")
print(f"     Diabetes rate with High BP: {hbp[1]:.1f}%  vs without: {hbp[0]:.1f}%")

print("\n" + "=" * 70)
print("EDA COMPLETE - 3 charts saved to outputs/figures/")
print("=" * 70)

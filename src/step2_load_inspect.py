"""
Step 2 — Load and inspect the diabetes dataset.

This is the "know your data before you touch it" step. It loads the CSV
and prints everything we need to confirm the data is what we expect:
shape, columns, data types, missing values, duplicates, and a statistical
summary. It also saves a chart of the class imbalance.

Run from the project root:
    venv\\Scripts\\python.exe src\\step2_load_inspect.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Save charts to file instead of opening a window (terminal-safe).
import matplotlib.pyplot as plt
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CSV_PATH = PROJECT_ROOT / "data" / "diabetes_binary_health_indicators_BRFSS2015.csv"
FIG_DIR = PROJECT_ROOT / "outputs" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 70)
print("STEP 2 - LOAD & INSPECT")
print("=" * 70)

# --- Load ---------------------------------------------------------------
df = pd.read_csv(CSV_PATH)
print(f"\n[1] Shape: {df.shape[0]:,} rows  x  {df.shape[1]} columns")

# --- First look ---------------------------------------------------------
print("\n[2] First 5 rows:")
print(df.head())

# --- Column types -------------------------------------------------------
print("\n[3] Column data types:")
print(df.dtypes)

# --- Missing values -----------------------------------------------------
missing = df.isnull().sum()
print(f"\n[4] Missing values: {missing.sum()} total")
if missing.sum() == 0:
    print("    -> Zero missing values. Confirmed clean. (No imputation needed.)")
else:
    print(missing[missing > 0])

# --- Duplicates ---------------------------------------------------------
dup_count = df.duplicated().sum()
print(f"\n[5] Duplicate rows: {dup_count:,}")
print("    -> NOTE: with 21 mostly-binary features and 253k people, identical")
print("       answers are expected survey collisions, not data errors.")
print("       Decision on keeping/dropping is made in Phase 2 (preprocessing).")

# --- Statistical summary ------------------------------------------------
print("\n[6] Statistical summary (key columns):")
with pd.option_context("display.max_columns", None, "display.width", 120):
    print(df.describe().round(2))

# --- Target distribution (class imbalance) ------------------------------
target = "Diabetes_binary"
counts = df[target].value_counts().sort_index()
pct = df[target].value_counts(normalize=True).sort_index() * 100
print(f"\n[7] Target distribution ('{target}'):")
print(f"    0 = No Diabetes : {counts[0]:,}  ({pct[0]:.1f}%)")
print(f"    1 = Diabetes    : {counts[1]:,}  ({pct[1]:.1f}%)")
print(f"    -> Imbalance ratio ~ {pct[0] / pct[1]:.1f} : 1  (this drives our whole metrics story)")

# Save the imbalance chart.
fig, ax = plt.subplots(figsize=(6, 4))
ax.bar(["No Diabetes (0)", "Diabetes (1)"], counts.values, color=["#4C72B0", "#C44E52"])
for i, v in enumerate(counts.values):
    ax.text(i, v, f"{v:,}\n({pct.iloc[i]:.1f}%)", ha="center", va="bottom", fontsize=10)
ax.set_title("Class Imbalance: Diabetes vs No Diabetes")
ax.set_ylabel("Number of people")
ax.set_ylim(0, counts.max() * 1.15)
fig.tight_layout()
out = FIG_DIR / "01_class_imbalance.png"
fig.savefig(out, dpi=120)
plt.close(fig)
print(f"\n[8] Saved chart: {out.relative_to(PROJECT_ROOT)}")

print("\n" + "=" * 70)
print("INSPECTION COMPLETE")
print("=" * 70)

"""
common.py — the shared foundation every model script imports.

WHY THIS FILE EXISTS:
If each model script split the data its own way, the models would be compared
on different test sets — an unfair, invalid comparison. So the train/test split
lives HERE, once, with a fixed random_state. Every script calls get_split() and
receives the IDENTICAL split. This also puts leakage prevention in one place:
the scaler is fitted on the training data ONLY, never on the test data.

Three things this file guarantees:
  1. One canonical split (fair comparison across all models).
  2. No data leakage (scaler sees only training data).
  3. One documented duplicate-handling decision (see DROP_DUPLICATES below).
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# --- Configuration (single source of truth) -----------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
CSV_PATH = PROJECT_ROOT / "data" / "diabetes_binary_health_indicators_BRFSS2015.csv"
TARGET = "Diabetes_binary"
RANDOM_STATE = 42      # Fixing this makes every split reproducible & identical.
TEST_SIZE = 0.2        # 80% train / 20% test.

# DUPLICATE DECISION (PREP-03):
# The dataset has 24,206 exact-duplicate rows. They are legitimate survey
# collisions (different people giving identical yes/no answers), NOT errors.
# BUT: with a random split, an exact-duplicate row can land in BOTH train and
# test, letting the model "see the answer" at test time — a subtle leakage that
# inflates test scores. Because our whole project rests on a TRUSTWORTHY
# comparison, we drop exact duplicates. This is the conservative, defensible
# choice. Effect on class balance is small and reported in step3_eda.py.
DROP_DUPLICATES = True


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add three engineered features to df (in-place, returns df for chaining).

    BMI_category  — ordinal clinical BMI band (0=underweight/normal, 1=overweight,
                    2=obese, 3=severely obese) using WHO/CDC thresholds via pd.cut.
    TotalUnhealthyDays — MentHlth + PhysHlth (0-60); combined wellbeing burden.
    CardioRiskScore    — count of HighBP + HighChol + HeartDiseaseorAttack + Stroke
                         + Smoker (0-5); metabolic-syndrome proxy.
    """
    df["BMI_category"] = pd.cut(
        df["BMI"],
        bins=[0, 25, 30, 35, np.inf],
        labels=[0, 1, 2, 3],
        right=False,
    ).astype(int)

    df["TotalUnhealthyDays"] = (df["MentHlth"] + df["PhysHlth"]).astype(int)

    df["CardioRiskScore"] = (
        df["HighBP"]
        + df["HighChol"]
        + df["HeartDiseaseorAttack"]
        + df["Stroke"]
        + df["Smoker"]
    ).astype(int)

    return df


def load_data(drop_duplicates: bool = DROP_DUPLICATES) -> pd.DataFrame:
    """Load the dataset. Drops exact-duplicate rows by default (see note above)."""
    df = pd.read_csv(CSV_PATH)
    if drop_duplicates:
        df = df.drop_duplicates().reset_index(drop=True)
    df = engineer_features(df)
    return df


def get_split(test_size: float = TEST_SIZE):
    """
    Return the ONE canonical stratified split: X_train, X_test, y_train, y_test
    (as pandas objects, so feature names are preserved for interpretation).
    Stratified = the 14% diabetic rate is preserved in both train and test.
    Used by tree-based models and regression that don't need scaling.
    """
    df = load_data()
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    return train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=RANDOM_STATE
    )


def get_scaled_split(test_size: float = TEST_SIZE):
    """
    Same canonical split, but with features standardized (mean 0, std 1).
    The scaler is fitted on X_train ONLY, then applied to X_test — this is the
    leakage-safe way. Returns scaled X_train, X_test as DataFrames (names kept),
    plus y_train, y_test, and the fitted scaler.
    Used by SVM and K-Means, which are sensitive to feature scale.
    """
    X_train, X_test, y_train, y_test = get_split(test_size)
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train), columns=X_train.columns, index=X_train.index
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test), columns=X_test.columns, index=X_test.index
    )
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler


if __name__ == "__main__":
    # Quick self-test: prove the split is reproducible, leak-free, and includes engineered features.
    df = load_data()
    print(f"Rows after dedup: {len(df):,}  (raw was 253,680)")
    print(f"Columns ({len(df.columns)}): {list(df.columns)}")
    engineered = {"BMI_category", "TotalUnhealthyDays", "CardioRiskScore"}
    assert engineered <= set(df.columns), f"Missing engineered cols: {engineered - set(df.columns)}"
    print(f"Engineered features present: {sorted(engineered)}")
    Xtr, Xte, ytr, yte = get_split()
    print(f"Train: {len(Xtr):,} rows   Test: {len(Xte):,} rows")
    assert "CardioRiskScore" in Xtr.columns, "CardioRiskScore missing from split"
    print(f"Diabetic rate  train: {ytr.mean():.3f}   test: {yte.mean():.3f}  (should match)")
    Xtr_s, Xte_s, _, _, scaler = get_scaled_split()
    print(f"Scaled train mean ~0: {Xtr_s.mean().mean():.4f}   std ~1: {Xtr_s.std().mean():.3f}")
    print("common.py OK - split is canonical, stratified, leak-free, and includes 3 engineered features.")

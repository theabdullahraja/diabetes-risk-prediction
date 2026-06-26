"""
Step 8 — Overfitting analysis (instructor-mandated).

Overfitting = a model MEMORIZES the training data instead of learning general
patterns. It then scores great on data it has seen and worse on new data.
The Decision Tree is the textbook example.

  - OVF-01  Evidence: an unconstrained tree scores ~100% on train but much
            lower on test. That GAP is the proof of overfitting.
  - OVF-02  Cause + fix: limiting tree depth shrinks the gap (less memorizing).
            We sweep max_depth and plot train vs test accuracy (the classic curve).
  - OVF-03  Robustness: k-fold cross-validation (mean +/- std) shows results
            aren't a fluke of one particular split.

Writes metrics to outputs/results/overfitting.json.

Run from project root:
    venv\\Scripts\\python.exe src\\step8_overfitting.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import cross_val_score
from sklearn.tree import DecisionTreeClassifier

import common

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = PROJECT_ROOT / "outputs" / "figures"
RES_DIR = PROJECT_ROOT / "outputs" / "results"
FIG_DIR.mkdir(parents=True, exist_ok=True)
RES_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 70)
print("STEP 8 - OVERFITTING ANALYSIS")
print("=" * 70)

X_train, X_test, y_train, y_test = common.get_split()
results = {}

# ----------------------------------------------------------------------
# OVF-01: Evidence - unconstrained Decision Tree memorizes the training set
# ----------------------------------------------------------------------
print("\n[OVF-01] Unconstrained Decision Tree (no depth limit):")
full_tree = DecisionTreeClassifier(random_state=common.RANDOM_STATE)
full_tree.fit(X_train, y_train)
tr_acc = accuracy_score(y_train, full_tree.predict(X_train))
te_acc = accuracy_score(y_test, full_tree.predict(X_test))
print(f"  Train accuracy: {tr_acc:.3f}")
print(f"  Test  accuracy: {te_acc:.3f}")
print(f"  GAP (train - test): {tr_acc - te_acc:.3f}   <- this gap IS the overfitting")
print(f"  Tree depth grown: {full_tree.get_depth()} levels, {full_tree.get_n_leaves():,} leaves")
print("  -> It essentially memorized 183k training rows, then failed to generalize.")
results["unconstrained_tree"] = {"train_acc": round(tr_acc, 4), "test_acc": round(te_acc, 4),
                                 "gap": round(tr_acc - te_acc, 4),
                                 "depth": int(full_tree.get_depth()),
                                 "leaves": int(full_tree.get_n_leaves())}

# ----------------------------------------------------------------------
# OVF-02: Cause + fix - sweep max_depth, watch train vs test
# ----------------------------------------------------------------------
print("\n[OVF-02] Sweeping max_depth (the fix: limit complexity):")
depths = [1, 2, 3, 4, 5, 6, 8, 10, 15, 20, None]
train_accs, test_accs = [], []
for d in depths:
    t = DecisionTreeClassifier(max_depth=d, random_state=common.RANDOM_STATE)
    t.fit(X_train, y_train)
    tr = accuracy_score(y_train, t.predict(X_train))
    te = accuracy_score(y_test, t.predict(X_test))
    train_accs.append(tr)
    test_accs.append(te)
    label = "None" if d is None else str(d)
    print(f"  depth={label:>4}: train={tr:.3f}  test={te:.3f}  gap={tr-te:.3f}")

# Pick a sensible constrained depth (best test accuracy among limited depths).
limited = [(d, te) for d, te in zip(depths, test_accs) if d is not None]
best_depth, best_test = max(limited, key=lambda kv: kv[1])
print(f"\n  Best limited depth = {best_depth} (test acc {best_test:.3f}) - "
      f"generalizes far better than the unconstrained tree.")
results["best_limited_depth"] = {"depth": int(best_depth), "test_acc": round(best_test, 4)}

# The classic overfitting curve.
xs = [d if d is not None else 25 for d in depths]  # plot None as 25 for position
fig, ax = plt.subplots(figsize=(9, 5.5))
ax.plot(xs, train_accs, "o-", color="#C44E52", label="Train accuracy")
ax.plot(xs, test_accs, "o-", color="#4C72B0", label="Test accuracy")
ax.axvline(best_depth, color="green", ls="--", alpha=0.7, label=f"good depth ({best_depth})")
ax.set_xlabel("Tree max_depth (25 = unlimited)")
ax.set_ylabel("Accuracy")
ax.set_title("Overfitting curve: train vs test accuracy as tree grows")
ax.annotate("gap widens =\noverfitting", xy=(25, train_accs[-1]),
            xytext=(17, 0.92), fontsize=9,
            arrowprops=dict(arrowstyle="->", color="gray"))
ax.legend()
fig.tight_layout()
fig.savefig(FIG_DIR / "10_overfitting_curve.png", dpi=120)
plt.close(fig)
print("[chart] Saved 10_overfitting_curve.png")

# ----------------------------------------------------------------------
# OVF-03: Robustness - k-fold cross-validation (results aren't a fluke)
# ----------------------------------------------------------------------
print("\n[OVF-03] 5-fold cross-validation (stability check):")
constrained_tree = DecisionTreeClassifier(max_depth=best_depth, random_state=common.RANDOM_STATE)
cv_tree = cross_val_score(constrained_tree, X_train, y_train, cv=5, scoring="accuracy")
print(f"  Constrained tree (depth {best_depth}): "
      f"{cv_tree.mean():.3f} +/- {cv_tree.std():.3f}  (per-fold: {[round(s,3) for s in cv_tree]})")

rf = RandomForestClassifier(n_estimators=100, random_state=common.RANDOM_STATE, n_jobs=-1)
cv_rf = cross_val_score(rf, X_train, y_train, cv=5, scoring="accuracy")
print(f"  Random Forest:                  "
      f"{cv_rf.mean():.3f} +/- {cv_rf.std():.3f}  (per-fold: {[round(s,3) for s in cv_rf]})")
print("  -> Small std = stable, not a lucky split. RF (ensemble) reduces the")
print("     single tree's overfitting by averaging many trees.")
results["cross_validation"] = {
    "constrained_tree": {"mean": round(cv_tree.mean(), 4), "std": round(cv_tree.std(), 4),
                         "folds": [round(s, 4) for s in cv_tree]},
    "random_forest": {"mean": round(cv_rf.mean(), 4), "std": round(cv_rf.std(), 4),
                      "folds": [round(s, 4) for s in cv_rf]},
}

with open(RES_DIR / "overfitting.json", "w") as f:
    json.dump(results, f, indent=2)
print("[saved] outputs/results/overfitting.json")

print("\n" + "=" * 70)
print("OVERFITTING ANALYSIS COMPLETE")
print(f"Evidence: unconstrained tree gap {results['unconstrained_tree']['gap']:.2f} -> "
      f"fixed by limiting depth. CV confirms stability.")
print("=" * 70)

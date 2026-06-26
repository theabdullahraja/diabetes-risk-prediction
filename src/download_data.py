"""
Download the CDC Diabetes Health Indicators dataset and place the
imbalanced 253k-row version into ./data/.

Uses kagglehub, which downloads public Kaggle datasets WITHOUT needing
an API token or login. The dataset ships three CSVs; we want the
imbalanced binary one (the realistic 86/14 split) per our project decision.

Run from the project root:
    venv\\Scripts\\python.exe src\\download_data.py
"""

import shutil
from pathlib import Path

import kagglehub

# The file we want (the imbalanced binary target version).
TARGET_CSV = "diabetes_binary_health_indicators_BRFSS2015.csv"

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DATA_DIR.mkdir(exist_ok=True)

dest = DATA_DIR / TARGET_CSV
if dest.exists():
    print(f"[skip] Already downloaded: {dest}")
else:
    print("Downloading dataset from Kaggle (no login needed)...")
    # Returns the local path to the cached, unzipped dataset folder.
    cache_dir = Path(kagglehub.dataset_download("alexteboul/diabetes-health-indicators-dataset"))
    print(f"Downloaded to cache: {cache_dir}")

    # Find our specific CSV inside the cache and copy it into ./data/.
    matches = list(cache_dir.rglob(TARGET_CSV))
    if not matches:
        raise FileNotFoundError(
            f"Could not find {TARGET_CSV} in {cache_dir}. "
            f"Files present: {[p.name for p in cache_dir.rglob('*.csv')]}"
        )
    shutil.copy(matches[0], dest)
    print(f"[done] Copied to: {dest}")

print(f"\nDataset ready at: {dest}")
print(f"File size: {dest.stat().st_size / 1_000_000:.1f} MB")


from pathlib import Path
import pandas as pd

from train_model import make_dataset

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "data_external"
OUTPUT_DIR.mkdir(exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "external_validation_dataset.csv"

# Different seed from the original dataset.
df = make_dataset(samples_per_class=2500, seed=2027)

# Save only to the new folder.
df.to_csv(OUTPUT_FILE, index=False)

print("=" * 55)
print("EXTERNAL SYNTHETIC VALIDATION DATASET")
print("=" * 55)
print("Dataset shape:", df.shape)
print("\nClass distribution:")
print(df["label"].value_counts().sort_index())
print("\nSaved to:", OUTPUT_FILE)
print("\nOriginal dataset was not modified.")

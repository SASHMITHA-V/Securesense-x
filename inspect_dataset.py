
import pandas as pd
from pathlib import Path

file_path = Path("data/combined_dataset.csv")

if not file_path.exists():
    print("ERROR: Dataset not found!")
    raise SystemExit

df = pd.read_csv(file_path)

print("\n========== SECURESENSE-X DATASET ==========")
print("Shape:", df.shape)

print("\nColumns:")
print(df.columns.tolist())

print("\nMissing values:")
print(df.isnull().sum())

print("\nClass distribution:")
print(df["label"].value_counts().sort_index())

print("\nFirst five records:")
print(df.head())

print("\nDataset inspection completed.")

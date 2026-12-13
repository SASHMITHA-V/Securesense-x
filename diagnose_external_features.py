
import numpy as np
import pandas as pd

from evaluate_external_validation import create_trust_features

TRAIN_FILE = "data/combined_dataset.csv"
VALIDATION_FILE = "data_external/external_validation_dataset.csv"

train = pd.read_csv(TRAIN_FILE)
validation = pd.read_csv(VALIDATION_FILE)

X_train = train.drop(columns=["label"])
X_validation = validation.drop(columns=["label"])

# Apply exactly the same feature engineering
X_train_features = create_trust_features(X_train)
X_validation_features = create_trust_features(X_validation)

print("=" * 65)
print("FEATURE DISTRIBUTION DIAGNOSTIC")
print("=" * 65)

print("\nTraining feature count:", X_train_features.shape[1])
print("Validation feature count:", X_validation_features.shape[1])

same_order = list(X_train_features.columns) == list(X_validation_features.columns)
print("Feature names and order identical:", same_order)

if not same_order:
    print("\nTraining columns:", list(X_train_features.columns))
    print("\nValidation columns:", list(X_validation_features.columns))
    raise ValueError("Feature columns do not match.")

results = []

for class_id, class_name in [
    (0, "NORMAL"),
    (1, "TAMPERING"),
    (2, "SPOOFING")
]:
    train_class = X_train_features.loc[train["label"] == class_id]
    validation_class = X_validation_features.loc[
        validation["label"] == class_id
    ]

    for feature in X_train_features.columns:
        train_mean = train_class[feature].mean()
        train_std = train_class[feature].std()

        validation_mean = validation_class[feature].mean()
        validation_std = validation_class[feature].std()

        denominator = train_std if train_std > 1e-12 else np.nan

        standardized_shift = (
            validation_mean - train_mean
        ) / denominator

        results.append({
            "Class": class_name,
            "Feature": feature,
            "Training_Mean": train_mean,
            "Validation_Mean": validation_mean,
            "Training_Std": train_std,
            "Validation_Std": validation_std,
            "Standardized_Mean_Shift": standardized_shift
        })

result_df = pd.DataFrame(results)

result_df.to_csv(
    "external_feature_distribution_comparison.csv",
    index=False
)

for class_name in ["NORMAL", "TAMPERING", "SPOOFING"]:
    subset = result_df[result_df["Class"] == class_name].copy()

    subset["Absolute_Shift"] = (
        subset["Standardized_Mean_Shift"].abs()
    )

    print(f"\n\nTOP 10 FEATURE SHIFTS: {class_name}")

    print(
        subset.sort_values(
            "Absolute_Shift",
            ascending=False
        )[
            [
                "Feature",
                "Training_Mean",
                "Validation_Mean",
                "Standardized_Mean_Shift"
            ]
        ].head(10).to_string(index=False)
    )

print("\n\nDiagnostic completed.")
print("Saved: external_feature_distribution_comparison.csv")

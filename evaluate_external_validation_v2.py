
from pathlib import Path
import json
import time

import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# =====================================================
# 1. PATHS AND CONFIGURATION
# =====================================================

BASE_DIR = Path(__file__).resolve().parent

TRAIN_FILE = BASE_DIR / "data_training_v2" / "training_dataset_v2.csv"
TEST_FILE = (
    BASE_DIR / "data_external" /
    "external_validation_dataset.csv"
)

RESULT_DIR = BASE_DIR / "results_external_validation_v2"
MODEL_DIR = BASE_DIR / "models_external_validation_v2"

RESULT_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)

RANDOM_STATE = 42

CLASS_NAMES = ["NORMAL", "TAMPERING", "SPOOFING"]
LABELS = [0, 1, 2]

FEATURES = [
    "temperature", "humidity", "light",
    "accel_x", "accel_y", "accel_z",
    "gyro_x", "gyro_y", "gyro_z",
    "temperature_delta", "humidity_delta", "light_delta",
    "motion_magnitude", "enclosure_open", "flatline_score"
]


# =====================================================
# 2. LOAD DATA
# =====================================================

def load_data(path):
    if not path.exists():
        raise FileNotFoundError(f"Missing dataset: {path}")

    df = pd.read_csv(path)

    required = FEATURES + ["label"]

    if not set(required).issubset(df.columns):
        raise ValueError(f"Required columns missing in {path}")

    if df[required].isnull().any().any():
        raise ValueError(f"Missing values found in {path}")

    if set(df["label"].unique()) != set(LABELS):
        raise ValueError(f"Unexpected labels in {path}")

    return df[FEATURES].astype(float), df["label"].astype(int)


# =====================================================
# 3. CONTEXT FEATURE FUSION
# =====================================================

def create_context_features(X):
    data = X.copy()

    data["environmental_change_index"] = (
        np.abs(data["temperature_delta"]) / 5.0
        + np.abs(data["humidity_delta"]) / 10.0
        + np.abs(data["light_delta"]) / 100.0
    ) / 3.0

    data["motion_deviation"] = np.abs(
        data["motion_magnitude"] - 9.81
    )

    data["sensor_integrity_risk"] = (
        data["flatline_score"].clip(0, 1)
    )

    data["physical_access_indicator"] = (
        data["enclosure_open"].clip(0, 1)
    )

    return data


# =====================================================
# 4. ADAPTIVE SENSOR TRUST
# =====================================================

def create_trust_features(X):
    data = create_context_features(X)

    temperature_trust = np.exp(
        -np.abs(data["temperature_delta"]) / 5.0
    )

    humidity_trust = np.exp(
        -np.abs(data["humidity_delta"]) / 10.0
    )

    light_trust = np.exp(
        -np.abs(data["light_delta"]) / 100.0
    )

    motion_trust = np.exp(
        -np.abs(data["motion_magnitude"] - 9.81) / 2.0
    )

    integrity_trust = (
        1.0 - data["flatline_score"].clip(0, 1)
    )

    enclosure_trust = (
        1.0 - 0.5 * data["enclosure_open"].clip(0, 1)
    )

    data["trusted_temperature"] = (
        data["temperature"] * temperature_trust
    )
    data["trusted_humidity"] = (
        data["humidity"] * humidity_trust
    )
    data["trusted_light"] = (
        data["light"] * light_trust
    )

    for axis in ["accel_x", "accel_y", "accel_z"]:
        data[f"trusted_{axis}"] = data[axis] * motion_trust

    for axis in ["gyro_x", "gyro_y", "gyro_z"]:
        data[f"trusted_{axis}"] = data[axis] * motion_trust

    data["temperature_trust"] = temperature_trust
    data["humidity_trust"] = humidity_trust
    data["light_trust"] = light_trust
    data["motion_trust"] = motion_trust
    data["integrity_trust"] = integrity_trust
    data["enclosure_trust"] = enclosure_trust

    return data


# =====================================================
# 5. MODEL DEFINITIONS
# =====================================================

def make_proposed_mlp():
    return Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", MLPClassifier(
            hidden_layer_sizes=(64, 32, 16),
            activation="relu",
            solver="adam",
            alpha=0.001,
            learning_rate_init=0.001,
            max_iter=500,
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=25,
            random_state=RANDOM_STATE
        ))
    ])


def make_random_forest():
    return RandomForestClassifier(
        n_estimators=180,
        max_depth=12,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1
    )


# =====================================================
# 6. METRICS
# =====================================================

def calculate_metrics(y_true, y_pred):
    matrix = confusion_matrix(
        y_true, y_pred, labels=LABELS
    )

    normal_total = matrix[0].sum()
    false_alarms = normal_total - matrix[0, 0]

    attack_total = matrix[1:, :].sum()
    attack_misses = matrix[1:, 0].sum()

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(
            precision_score(
                y_true, y_pred,
                average="macro", zero_division=0
            )
        ),
        "recall_macro": float(
            recall_score(
                y_true, y_pred,
                average="macro", zero_division=0
            )
        ),
        "f1_macro": float(
            f1_score(
                y_true, y_pred,
                average="macro", zero_division=0
            )
        ),
        "false_alarm_rate": float(
            false_alarms / normal_total
        ),
        "attack_miss_rate": float(
            attack_misses / attack_total
        ),
        "confusion_matrix": matrix.tolist(),
        "classification_report": classification_report(
            y_true, y_pred,
            labels=LABELS,
            target_names=CLASS_NAMES,
            output_dict=True,
            zero_division=0
        )
    }


# =====================================================
# 7. TRAIN AND EVALUATE
# =====================================================

def run_model(name, model, X_train, X_test, y_train, y_test,
              model_filename):

    print(f"\nTraining {name}...")

    start = time.perf_counter()
    model.fit(X_train, y_train)
    training_seconds = time.perf_counter() - start

    start = time.perf_counter()
    predictions = model.predict(X_test)
    prediction_seconds = time.perf_counter() - start

    metrics = calculate_metrics(y_test, predictions)

    model_path = MODEL_DIR / model_filename
    import joblib
    joblib.dump(model, model_path, compress=3)

    metrics["training_time_seconds"] = training_seconds
    metrics["prediction_time_seconds"] = prediction_seconds
    metrics["model_size_kb"] = model_path.stat().st_size / 1024
    metrics["prediction_time_ms_per_sample"] = (
        prediction_seconds * 1000 / len(X_test)
    )

    print(f"{name} accuracy: {metrics['accuracy'] * 100:.4f}%")
    print(f"{name} macro F1: {metrics['f1_macro'] * 100:.4f}%")
    print(
        f"{name} attack miss rate: "
        f"{metrics['attack_miss_rate'] * 100:.4f}%"
    )

    return metrics


# =====================================================
# 8. MAIN
# =====================================================

def main():
    print("=" * 60)
    print("SECURESENSE-X VERSION 2 EXTERNAL SYNTHETIC VALIDATION")
    print("=" * 60)

    X_train, y_train = load_data(TRAIN_FILE)
    X_test, y_test = load_data(TEST_FILE)

    print("Training samples:", len(X_train))
    print("Validation samples:", len(X_test))

    print("\nTraining class distribution:")
    print(y_train.value_counts().sort_index())

    print("\nValidation class distribution:")
    print(y_test.value_counts().sort_index())

    # Proposed model: context + adaptive trust features
    X_train_trust = create_trust_features(X_train)
    X_test_trust = create_trust_features(X_test)

    print("\nProposed model feature count:", X_train_trust.shape[1])
    print("Random Forest feature count:", X_train.shape[1])

    mlp = make_proposed_mlp()

    mlp_results = run_model(
        "Optimized MLP 64-32-16",
        mlp,
        X_train_trust,
        X_test_trust,
        y_train,
        y_test,
        "optimized_mlp_64_32_16.joblib"
    )

    rf = make_random_forest()

    rf_results = run_model(
        "Original Random Forest",
        rf,
        X_train,
        X_test,
        y_train,
        y_test,
        "original_random_forest.joblib"
    )

    # Performance table
    rows = []

    for name, result in [
        ("Optimized MLP (64,32,16)", mlp_results),
        ("Random Forest (original)", rf_results)
    ]:
        rows.append({
            "Model": name,
            "Accuracy (%)": result["accuracy"] * 100,
            "Macro Precision (%)": result["precision_macro"] * 100,
            "Macro Recall (%)": result["recall_macro"] * 100,
            "Macro F1 (%)": result["f1_macro"] * 100,
            "False Alarm Rate (%)": result["false_alarm_rate"] * 100,
            "Attack Miss Rate (%)": result["attack_miss_rate"] * 100,
            "Prediction Time (ms/sample)": result[
                "prediction_time_ms_per_sample"
            ],
            "Training Time (seconds)": result[
                "training_time_seconds"
            ],
            "Model Size (KB)": result["model_size_kb"]
        })

    table = pd.DataFrame(rows)
    table.to_csv(
        RESULT_DIR / "external_validation_comparison.csv",
        index=False
    )

    # Confusion matrices and classification reports
    for name, result in [
        ("optimized_mlp", mlp_results),
        ("random_forest", rf_results)
    ]:
        matrix = pd.DataFrame(
            result["confusion_matrix"],
            index=[f"Actual {c}" for c in CLASS_NAMES],
            columns=[f"Predicted {c}" for c in CLASS_NAMES]
        )

        matrix.to_csv(
            RESULT_DIR / f"{name}_confusion_matrix.csv"
        )

        pd.DataFrame(
            result["classification_report"]
        ).transpose().to_csv(
            RESULT_DIR / f"{name}_classification_report.csv"
        )

    report = {
        "training_dataset": str(TRAIN_FILE),
        "validation_dataset": str(TEST_FILE),
        "training_samples": len(X_train),
        "validation_samples": len(X_test),
        "validation_seed": 2027,
        "validation_type": "Version 2 synthetic data generated with seed 2027 using the controlled mixture generator",
        "proposed_model": mlp_results,
        "random_forest": rf_results,
        "limitations": [
            "Validation data is synthetic, not physical sensor data.",
            "Validation uses the same data-generation distributions as training.",
            "This does not establish generalization to real-world sensor environments.",
            "Energy consumption was not measured."
        ]
    }

    (RESULT_DIR / "external_validation_report.json").write_text(
        json.dumps(report, indent=4)
    )

    print("\n" + "=" * 60)
    print("EXTERNAL VALIDATION COMPLETED")
    print("=" * 60)

    print("\nPERFORMANCE COMPARISON")
    print(table.round(4).to_string(index=False))

    print("\nResults saved in:", RESULT_DIR)
    print("Models saved in:", MODEL_DIR)
    print("\nOriginal datasets and model files were not overwritten.")


if __name__ == "__main__":
    main()


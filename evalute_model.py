
from pathlib import Path
import json
import time
import gc
import warnings

import joblib
import numpy as np
import pandas as pd
import psutil

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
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

# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "data" / "combined_dataset.csv"
MODEL_DIR = BASE_DIR / "models"
RESULT_DIR = BASE_DIR / "results"

MODEL_DIR.mkdir(exist_ok=True)
RESULT_DIR.mkdir(exist_ok=True)

RANDOM_STATE = 42
TEST_SIZE = 0.25

CLASS_NAMES = ["NORMAL", "TAMPERING", "SPOOFING"]
LABELS = [0, 1, 2]

FEATURES = [
    "temperature", "humidity", "light",
    "accel_x", "accel_y", "accel_z",
    "gyro_x", "gyro_y", "gyro_z",
    "temperature_delta", "humidity_delta", "light_delta",
    "motion_magnitude", "enclosure_open", "flatline_score"
]


# ============================================================
# 2. LOAD AND VALIDATE EXISTING DATASET
# ============================================================

def load_dataset():

    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_FILE}"
        )

    df = pd.read_csv(DATA_FILE)

    required_columns = FEATURES + ["label"]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    if df[required_columns].isnull().any().any():
        raise ValueError(
            "Dataset contains missing values."
        )

    if set(df["label"].unique()) != set(LABELS):
        raise ValueError(
            "Expected labels 0, 1 and 2."
        )

    X = df[FEATURES].astype(float)
    y = df["label"].astype(int)

    print("\nDataset loaded successfully.")
    print("Dataset shape:", df.shape)
    print("\nClass distribution:")
    print(y.value_counts().sort_index())

    return X, y


# ============================================================
# 3. CONTEXT FEATURE FUSION
# ============================================================

def create_context_features(X):

    data = X.copy()

    # Environmental context
    data["environmental_change_index"] = (
        np.abs(data["temperature_delta"]) / 5.0
        + np.abs(data["humidity_delta"]) / 10.0
        + np.abs(data["light_delta"]) / 100.0
    ) / 3.0

    # Physical context
    data["motion_deviation"] = np.abs(
        data["motion_magnitude"] - 9.81
    )

    # Sensor integrity context
    data["sensor_integrity_risk"] = (
        data["flatline_score"].clip(0, 1)
    )

    # Enclosure context
    data["physical_access_indicator"] = (
        data["enclosure_open"].clip(0, 1)
    )

    return data


# ============================================================
# 4. ADAPTIVE SENSOR TRUST
# ============================================================

def create_trust_features(X):

    data = create_context_features(X)

    # Reliability scores based on sensor consistency.
    # These are predefined experimental heuristics.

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

    # Adaptive trust-weighted sensor measurements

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
        data[f"trusted_{axis}"] = (
            data[axis] * motion_trust
        )

    for axis in ["gyro_x", "gyro_y", "gyro_z"]:
        data[f"trusted_{axis}"] = (
            data[axis] * motion_trust
        )

    # Make reliability scores available to the classifier

    data["temperature_trust"] = temperature_trust
    data["humidity_trust"] = humidity_trust
    data["light_trust"] = light_trust
    data["motion_trust"] = motion_trust
    data["integrity_trust"] = integrity_trust
    data["enclosure_trust"] = enclosure_trust

    return data


# ============================================================
# 5. MODEL DEFINITIONS
# ============================================================

def make_mlp():

    return Pipeline([
        ("scaler", StandardScaler()),

        ("classifier", MLPClassifier(
            hidden_layer_sizes=(24, 12),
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


# ============================================================
# 6. CLASSIFICATION METRICS
# ============================================================

def calculate_metrics(y_true, y_pred):

    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=LABELS
    )

    # NORMAL-class false positive rate:
    # Actual NORMAL samples incorrectly predicted
    # as either TAMPERING or SPOOFING.

    normal_total = matrix[0].sum()

    normal_false_alarms = (
        normal_total - matrix[0, 0]
    )

    false_alarm_rate = (
        normal_false_alarms / normal_total
        if normal_total else 0.0
    )

    # Attack miss rate:
    # Actual attack samples predicted as NORMAL.

    attack_total = matrix[1:, :].sum()

    attack_misses = matrix[1:, 0].sum()

    attack_miss_rate = (
        attack_misses / attack_total
        if attack_total else 0.0
    )

    report = classification_report(
        y_true,
        y_pred,
        labels=LABELS,
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0
    )

    return {
        "accuracy": float(
            accuracy_score(y_true, y_pred)
        ),

        "precision_macro": float(
            precision_score(
                y_true, y_pred,
                average="macro",
                zero_division=0
            )
        ),

        "recall_macro": float(
            recall_score(
                y_true, y_pred,
                average="macro",
                zero_division=0
            )
        ),

        "f1_macro": float(
            f1_score(
                y_true, y_pred,
                average="macro",
                zero_division=0
            )
        ),

        "false_alarm_rate": float(
            false_alarm_rate
        ),

        "attack_miss_rate": float(
            attack_miss_rate
        ),

        "confusion_matrix": matrix.tolist(),

        "classification_report": report
    }


# ============================================================
# 7. LATENCY MEASUREMENT
# ============================================================

def measure_latency(model, X_test, repetitions=30):

    # Warm-up
    model.predict(X_test)

    timings = []

    for _ in range(repetitions):

        start = time.perf_counter()

        model.predict(X_test)

        elapsed = time.perf_counter() - start

        timings.append(
            (elapsed * 1000) / len(X_test)
        )

    return {
        "median_latency_ms_per_sample": float(
            np.median(timings)
        ),

        "p95_latency_ms_per_sample": float(
            np.percentile(timings, 95)
        ),

        "throughput_samples_per_second": float(
            1000 / np.median(timings)
        )
    }


# ============================================================
# 8. TRAIN AND EVALUATE ONE MODEL
# ============================================================

def evaluate_model(name, model, X_train, X_test,
                   y_train, y_test, model_filename):

    print(f"\nTraining: {name}")

    process = psutil.Process()

    start_memory = (
        process.memory_info().rss / (1024 ** 2)
    )

    start_time = time.perf_counter()

    model.fit(X_train, y_train)

    training_time = time.perf_counter() - start_time

    y_pred = model.predict(X_test)

    metrics = calculate_metrics(y_test, y_pred)

    latency = measure_latency(model, X_test)

    model_path = MODEL_DIR / model_filename

    joblib.dump(model, model_path, compress=3)

    model_size_kb = model_path.stat().st_size / 1024

    end_memory = (
        process.memory_info().rss / (1024 ** 2)
    )

    metrics["training_time_seconds"] = float(
        training_time
    )

    metrics["model_size_kb"] = float(
        model_size_kb
    )

    metrics["process_rss_before_mb"] = float(
        start_memory
    )

    metrics["process_rss_after_mb"] = float(
        end_memory
    )

    metrics["process_rss_change_mb"] = float(
        end_memory - start_memory
    )

    metrics.update(latency)

    print(f"{name} Accuracy: {metrics['accuracy']:.4f}")
    print(f"{name} Macro F1: {metrics['f1_macro']:.4f}")
    print(
        f"{name} False Alarm Rate: "
        f"{metrics['false_alarm_rate']:.4f}"
    )

    return metrics


# ============================================================
# 9. SAVE CONFUSION MATRIX TABLES
# ============================================================

def save_confusion_matrix(name, matrix):

    table = pd.DataFrame(
        matrix,
        index=[
            "Actual NORMAL",
            "Actual TAMPERING",
            "Actual SPOOFING"
        ],
        columns=[
            "Predicted NORMAL",
            "Predicted TAMPERING",
            "Predicted SPOOFING"
        ]
    )

    filename = (
        "table_7_proposed_confusion_matrix.csv"
        if name == "proposed"
        else "table_8_random_forest_confusion_matrix.csv"
    )

    table.to_csv(RESULT_DIR / filename)


# ============================================================
# 10. MAIN EVALUATION
# ============================================================

def main():

    print("\n========================================")
    print("       SECURESENSE-X EVALUATION")
    print("========================================")

    X, y = load_dataset()

    # Same stratified split for all models.
    # Test data is not used during model fitting.

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )

    print("\nTraining samples:", len(X_train))
    print("Testing samples:", len(X_test))

    # Feature configurations

    X_context = create_context_features(X)
    X_trust = create_trust_features(X)

    Xc_train = X_context.loc[X_train.index]
    Xc_test = X_context.loc[X_test.index]

    Xt_train = X_trust.loc[X_train.index]
    Xt_test = X_trust.loc[X_test.index]

    # --------------------------------------------------------
    # A. Proposed full model
    # Context fusion + Adaptive Sensor Trust + MLP
    # --------------------------------------------------------

    proposed = make_mlp()

    proposed_results = evaluate_model(
        "Proposed Context-Fused Adaptive Trust MLP",
        proposed,
        Xt_train,
        Xt_test,
        y_train,
        y_test,
        "proposed_context_trust_mlp.joblib"
    )

    # --------------------------------------------------------
    # B. Random Forest baseline
    # --------------------------------------------------------

    rf = make_random_forest()

    rf_results = evaluate_model(
        "Random Forest Baseline",
        rf,
        X_train,
        X_test,
        y_train,
        y_test,
        "random_forest_baseline.joblib"
    )

    # --------------------------------------------------------
    # C. Ablation 1: Sensor-only MLP
    # --------------------------------------------------------

    sensor_only = make_mlp()

    sensor_results = evaluate_model(
        "Sensor Only MLP",
        sensor_only,
        X_train,
        X_test,
        y_train,
        y_test,
        "ablation_sensor_only.joblib"
    )

    # --------------------------------------------------------
    # D. Ablation 2: Context fusion without adaptive trust
    # --------------------------------------------------------

    context_only = make_mlp()

    context_results = evaluate_model(
        "Context Fusion Without Adaptive Trust",
        context_only,
        Xc_train,
        Xc_test,
        y_train,
        y_test,
        "ablation_context_only.joblib"
    )

    # --------------------------------------------------------
    # E. Confusion matrices
    # --------------------------------------------------------

    save_confusion_matrix(
        "proposed",
        proposed_results["confusion_matrix"]
    )

    save_confusion_matrix(
        "random_forest",
        rf_results["confusion_matrix"]
    )

    # --------------------------------------------------------
    # F. Table 6: Performance comparison
    # --------------------------------------------------------

    performance_rows = []

    for name, result in [
        ("Proposed Context-Fused TinyML", proposed_results),
        ("Random Forest", rf_results)
    ]:

        performance_rows.append({
            "Model": name,
            "Accuracy (%)": result["accuracy"] * 100,
            "Macro Precision (%)": result["precision_macro"] * 100,
            "Macro Recall (%)": result["recall_macro"] * 100,
            "Macro F1 (%)": result["f1_macro"] * 100,
            "False Alarm Rate (%)": result["false_alarm_rate"] * 100,
            "Attack Miss Rate (%)": result["attack_miss_rate"] * 100,
            "Median Latency (ms/sample)": result[
                "median_latency_ms_per_sample"
            ],
            "P95 Latency (ms/sample)": result[
                "p95_latency_ms_per_sample"
            ]
        })

    performance_table = pd.DataFrame(performance_rows)

    performance_table.to_csv(
        RESULT_DIR / "table_6_performance_comparison.csv",
        index=False
    )

    # --------------------------------------------------------
    # G. Table 9: Resource measurements
    # --------------------------------------------------------

    resource_rows = []

    for name, result in [
        ("Proposed Context-Fused TinyML", proposed_results),
        ("Random Forest", rf_results)
    ]:

        resource_rows.append({
            "Model": name,
            "Model Size (KB)": result["model_size_kb"],
            "Training Time (seconds)": result[
                "training_time_seconds"
            ],
            "Median Inference (ms/sample)": result[
                "median_latency_ms_per_sample"
            ],
            "P95 Inference (ms/sample)": result[
                "p95_latency_ms_per_sample"
            ],
            "Throughput (samples/second)": result[
                "throughput_samples_per_second"
            ],
            "Process RSS After Evaluation (MB)": result[
                "process_rss_after_mb"
            ]
        })

    resource_table = pd.DataFrame(resource_rows)

    resource_table.to_csv(
        RESULT_DIR / "table_9_resource_comparison.csv",
        index=False
    )

    # --------------------------------------------------------
    # H. Table 10: Ablation comparison
    # --------------------------------------------------------

    ablation_rows = []

    for name, result in [
        ("Sensor-only MLP", sensor_results),
        ("Context fusion without adaptive trust", context_results),
        ("Context fusion with adaptive sensor trust", proposed_results)
    ]:

        ablation_rows.append({
            "Model Configuration": name,
            "Accuracy (%)": result["accuracy"] * 100,
            "Macro Precision (%)": result["precision_macro"] * 100,
            "Macro Recall (%)": result["recall_macro"] * 100,
            "Macro F1 (%)": result["f1_macro"] * 100
        })

    ablation_table = pd.DataFrame(ablation_rows)

    ablation_table.to_csv(
        RESULT_DIR / "table_10_ablation_study.csv",
        index=False
    )

    # --------------------------------------------------------
    # I. Save detailed classification reports
    # --------------------------------------------------------

    for name, result in [
        ("proposed", proposed_results),
        ("random_forest", rf_results)
    ]:

        report = pd.DataFrame(
            result["classification_report"]
        ).transpose()

        report.to_csv(
            RESULT_DIR / f"{name}_classification_report.csv"
        )

    # --------------------------------------------------------
    # J. Save complete results in JSON
    # --------------------------------------------------------

    all_results = {
        "dataset": {
            "total_samples": len(X),
            "training_samples": len(X_train),
            "testing_samples": len(X_test),
            "random_state": RANDOM_STATE,
            "test_size": TEST_SIZE,
            "class_names": CLASS_NAMES
        },

        "proposed_model": proposed_results,
        "random_forest": rf_results,

        "ablation": {
            "sensor_only": sensor_results,
            "context_without_trust": context_results,
            "context_with_trust": proposed_results
        },

        "methodology_notes": [
            "Dataset is synthetic.",
            "Same stratified split was used for all models.",
            "False alarm rate is defined as NORMAL-class false positive rate.",
            "Adaptive trust scores use predefined heuristic formulas.",
            "Energy consumption was not measured.",
            "Process RSS is process-level memory, not isolated model RAM.",
            "Hardware deployment and real-world validation are not established by this experiment."
        ]
    }

    (RESULT_DIR / "complete_evaluation_results.json").write_text(
        json.dumps(all_results, indent=4)
    )

    print("\n========================================")
    print("       EVALUATION COMPLETED")
    print("========================================")

    print("\nTABLE 6: PERFORMANCE COMPARISON")
    print(performance_table.round(4).to_string(index=False))

    print("\nTABLE 9: RESOURCE COMPARISON")
    print(resource_table.round(4).to_string(index=False))

    print("\nTABLE 10: ABLATION STUDY")
    print(ablation_table.round(4).to_string(index=False))

    print("\nAll results saved in:")
    print(RESULT_DIR)


if __name__ == "__main__":
    main()


from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier
from scipy.stats import ttest_rel
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

warnings.filterwarnings("default")

# ------------------------------------------------------------
# 1. PROJECT CONFIGURATION
# ------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "data_training_v2" / "training_dataset_v2.csv"
RESULT_DIR = BASE_DIR / "results_cv_comparison_v2"
RESULT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
N_SPLITS = 5

CLASS_NAMES = ["NORMAL", "TAMPERING", "SPOOFING"]
LABELS = [0, 1, 2]

FEATURES = [
    "temperature", "humidity", "light",
    "accel_x", "accel_y", "accel_z",
    "gyro_x", "gyro_y", "gyro_z",
    "temperature_delta", "humidity_delta", "light_delta",
    "motion_magnitude", "enclosure_open", "flatline_score",
]


# ------------------------------------------------------------
# 2. LOAD AND VALIDATE DATASET
# ------------------------------------------------------------

def load_dataset():
    if not DATA_FILE.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_FILE}")

    df = pd.read_csv(DATA_FILE)
    required_columns = FEATURES + ["label"]

    missing = [column for column in required_columns if column not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    if df[required_columns].isnull().any().any():
        raise ValueError("Dataset contains missing values.")

    if set(df["label"].unique()) != set(LABELS):
        raise ValueError("Expected class labels 0, 1, and 2.")

    X = df[FEATURES].astype(float)
    y = df["label"].astype(int)

    print(f"Dataset: {df.shape[0]} rows, {df.shape[1]} columns")
    print("Class distribution:")
    print(y.value_counts().sort_index().rename(index=dict(enumerate(CLASS_NAMES))))
    return X, y


# ------------------------------------------------------------
# 3. FEATURE ENGINEERING (MATCHES evaluate_models.py)
# ------------------------------------------------------------

def create_context_features(X):
    data = X.copy()

    data["environmental_change_index"] = (
        np.abs(data["temperature_delta"]) / 5.0
        + np.abs(data["humidity_delta"]) / 10.0
        + np.abs(data["light_delta"]) / 100.0
    ) / 3.0

    data["motion_deviation"] = np.abs(data["motion_magnitude"] - 9.81)
    data["sensor_integrity_risk"] = data["flatline_score"].clip(0, 1)
    data["physical_access_indicator"] = data["enclosure_open"].clip(0, 1)

    return data


def create_trust_features(X):
    data = create_context_features(X)

    temperature_trust = np.exp(-np.abs(data["temperature_delta"]) / 5.0)
    humidity_trust = np.exp(-np.abs(data["humidity_delta"]) / 10.0)
    light_trust = np.exp(-np.abs(data["light_delta"]) / 100.0)
    motion_trust = np.exp(-np.abs(data["motion_magnitude"] - 9.81) / 2.0)

    integrity_trust = 1.0 - data["flatline_score"].clip(0, 1)
    enclosure_trust = 1.0 - 0.5 * data["enclosure_open"].clip(0, 1)

    data["trusted_temperature"] = data["temperature"] * temperature_trust
    data["trusted_humidity"] = data["humidity"] * humidity_trust
    data["trusted_light"] = data["light"] * light_trust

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


# ------------------------------------------------------------
# 4. PROPOSED MLP (MATCHES ORIGINAL CONFIGURATION)
# ------------------------------------------------------------

def make_mlp(fold_number):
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
            random_state=RANDOM_STATE + fold_number,
        )),
    ])
def make_random_forest():
    return RandomForestClassifier(
        n_estimators=180,
        max_depth=12,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )


# ------------------------------------------------------------
# 5. METRICS
# ------------------------------------------------------------

def calculate_metrics(y_true, y_pred):
    matrix = confusion_matrix(y_true, y_pred, labels=LABELS)

    normal_total = matrix[0].sum()
    false_alarms = normal_total - matrix[0, 0]
    false_alarm_rate = false_alarms / normal_total if normal_total else 0.0

    attack_total = matrix[1:, :].sum()
    attack_misses = matrix[1:, 0].sum()
    attack_miss_rate = attack_misses / attack_total if attack_total else 0.0

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(
            precision_score(y_true, y_pred, labels=LABELS,
                            average="macro", zero_division=0)
        ),
        "recall_macro": float(
            recall_score(y_true, y_pred, labels=LABELS,
                         average="macro", zero_division=0)
        ),
        "f1_macro": float(
            f1_score(y_true, y_pred, labels=LABELS,
                     average="macro", zero_division=0)
        ),
        "false_alarm_rate": float(false_alarm_rate),
        "attack_miss_rate": float(attack_miss_rate),
        "confusion_matrix": matrix.tolist(),
    }


# ------------------------------------------------------------
# 6. RUN STRATIFIED 5-FOLD CROSS-VALIDATION
# ------------------------------------------------------------

def main():
    print("\n==============================================")
    print("SECURESENSE-X: PROPOSED MLP 5-FOLD CV")
    print("==============================================")

    X, y = load_dataset()
    X_proposed = create_trust_features(X)

    splitter = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    fold_rows = []
    all_true = []
    all_pred = []
    fold_details = []

    for fold_number, (train_indices, validation_indices) in enumerate(
        splitter.split(X_proposed, y), start=1
    ):
        print(f"\n----- Fold {fold_number}/{N_SPLITS} -----")

        X_train = X_proposed.iloc[train_indices]
        X_validation = X_proposed.iloc[validation_indices]
        y_train = y.iloc[train_indices]
        y_validation = y.iloc[validation_indices]

        print(f"Training rows: {len(train_indices)}")
        print(f"Validation rows: {len(validation_indices)}")

        model = make_mlp(fold_number)
        model.fit(X_train, y_train)

        predictions = model.predict(X_validation)
        metrics = calculate_metrics(y_validation, predictions)

        classifier = model.named_steps["classifier"]
        metrics["training_iterations"] = int(classifier.n_iter_)

        row = {"fold": fold_number}
        row.update({
            key: value for key, value in metrics.items()
            if key != "confusion_matrix"
        })
        fold_rows.append(row)

        all_true.extend(y_validation.tolist())
        all_pred.extend(predictions.tolist())

        fold_details.append({
            "fold": fold_number,
            "training_samples": int(len(train_indices)),
            "validation_samples": int(len(validation_indices)),
            **metrics,
        })

        print(f"Accuracy: {metrics['accuracy'] * 100:.4f}%")
        print(f"Macro F1: {metrics['f1_macro'] * 100:.4f}%")
        print(f"False alarm rate: {metrics['false_alarm_rate'] * 100:.4f}%")
        print(f"Attack miss rate: {metrics['attack_miss_rate'] * 100:.4f}%")
        print(f"Training iterations: {classifier.n_iter_}")

    # Per-fold metrics
    fold_df = pd.DataFrame(fold_rows)
    fold_csv = RESULT_DIR / "fold_results.csv"
    fold_df.to_csv(fold_csv, index=False)

    metric_columns = [
        "accuracy",
        "precision_macro",
        "recall_macro",
        "f1_macro",
        "false_alarm_rate",
        "attack_miss_rate",
    ]

    summary_rows = []
    for metric in metric_columns:
        values = fold_df[metric].astype(float)
        summary_rows.append({
            "metric": metric,
            "mean": float(values.mean()),
            "standard_deviation": float(values.std(ddof=1)),
            "mean_percent": float(values.mean() * 100),
            "standard_deviation_percentage_points": float(values.std(ddof=1) * 100),
        })

    summary_df = pd.DataFrame(summary_rows)
    summary_csv = RESULT_DIR / "summary_results.csv"
    summary_df.to_csv(summary_csv, index=False)

    # Pooled out-of-fold predictions: every sample is predicted once.
    pooled_metrics = calculate_metrics(all_true, all_pred)
    pooled_report = classification_report(
        all_true,
        all_pred,
        labels=LABELS,
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )

    pooled_matrix_df = pd.DataFrame(
        pooled_metrics["confusion_matrix"],
        index=[f"Actual {name}" for name in CLASS_NAMES],
        columns=[f"Predicted {name}" for name in CLASS_NAMES],
    )
    pooled_matrix_df.to_csv(RESULT_DIR / "pooled_confusion_matrix.csv")

    report_df = pd.DataFrame(pooled_report).transpose()
    report_df.to_csv(RESULT_DIR / "pooled_classification_report.csv")

    output = {
        "experiment": "SecureSense-X proposed context-fused adaptive sensor trust MLP",
        "dataset": {
            "file": "data/combined_dataset.csv",
            "total_samples": int(len(X)),
            "number_of_features_before_engineering": int(X.shape[1]),
            "number_of_features_after_engineering": int(X_proposed.shape[1]),
            "class_distribution": {
                str(label): int(count)
                for label, count in y.value_counts().sort_index().items()
            },
            "synthetic_dataset": True,
        },
        "cross_validation": {
            "method": "StratifiedKFold",
            "folds": N_SPLITS,
            "shuffle": True,
            "random_state": RANDOM_STATE,
            "samples_per_validation_fold": int(len(X) / N_SPLITS),
            "preprocessing": "StandardScaler fitted inside each fold's Pipeline",
        },
        "model_configuration": {
            "hidden_layer_sizes": [64, 32, 16],
            "activation": "relu",
            "solver": "adam",
            "alpha": 0.001,
            "learning_rate_init": 0.001,
            "max_iter": 500,
            "early_stopping": True,
            "validation_fraction": 0.15,
            "n_iter_no_change": 25,
        },
        "fold_results": fold_details,
        "cross_fold_summary": summary_rows,
        "pooled_out_of_fold_metrics": pooled_metrics,
        "pooled_classification_report": pooled_report,
        "methodology_notes": [
            "All 7,500 dataset rows participate in stratified five-fold cross-validation.",
            "Each row is used for validation once and for training in the other four folds.",
            "StandardScaler is fitted separately within each fold using its training partition.",
            "Context and adaptive trust features reproduce the formulas in evaluate_models.py.",
            "Adaptive trust values are predefined experimental heuristics, not calibrated hardware reliability measurements.",
            "The dataset is synthetic; this experiment does not establish physical hardware validation.",
            "This script evaluates the existing MLP configuration; it does not optimize hyperparameters.",
            "The Random Forest baseline and existing results are not modified.",
            "Pooled out-of-fold metrics are calculated from one validation prediction per sample.",
        ],
    }

    json_path = RESULT_DIR / "cross_validation_report.json"
    json_path.write_text(json.dumps(output, indent=4), encoding="utf-8")

    print("\n==============================================")
    print("5-FOLD CROSS-VALIDATION COMPLETED")
    print("==============================================")
    print("\nMean and standard deviation across folds:")
    print(summary_df.to_string(index=False))
    print("\nPooled out-of-fold metrics:")
    for metric in metric_columns:
        print(f"{metric}: {pooled_metrics[metric]:.6f}")

    print("\nFiles saved in:")
    print(RESULT_DIR)
    print("\nGenerated files:")
    print(f"- {fold_csv.name}")
    print(f"- {summary_csv.name}")
    print("- pooled_confusion_matrix.csv")
    print("- pooled_classification_report.csv")
    print(f"- {json_path.name}")

def main():
    print("\n==============================================")
    print("SECURESENSE-X: PAIRED 5-FOLD MLP vs RF")
    print("==============================================")

    X, y = load_dataset()

    # Separate feature sets for the two models
    X_mlp = create_trust_features(X)
    X_rf = X.copy()

    splitter = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    fold_rows = []
    mlp_accuracies = []
    rf_accuracies = []

    mlp_true, mlp_pred = [], []
    rf_true, rf_pred = [], []

    for fold_number, (train_indices, validation_indices) in enumerate(
        splitter.split(X, y), start=1
    ):
        print(f"\n----- Fold {fold_number}/{N_SPLITS} -----")

        y_train = y.iloc[train_indices]
        y_validation = y.iloc[validation_indices]

        # MLP: 34 engineered features
        X_mlp_train = X_mlp.iloc[train_indices]
        X_mlp_validation = X_mlp.iloc[validation_indices]

        mlp = make_mlp(fold_number)
        mlp.fit(X_mlp_train, y_train)
        mlp_predictions = mlp.predict(X_mlp_validation)

        mlp_metrics = calculate_metrics(
            y_validation, mlp_predictions
        )

        # RF: original 15 sensor features
        X_rf_train = X_rf.iloc[train_indices]
        X_rf_validation = X_rf.iloc[validation_indices]

        rf = make_random_forest()
        rf.fit(X_rf_train, y_train)
        rf_predictions = rf.predict(X_rf_validation)

        rf_metrics = calculate_metrics(
            y_validation, rf_predictions
        )

        mlp_accuracies.append(mlp_metrics["accuracy"])
        rf_accuracies.append(rf_metrics["accuracy"])

        mlp_true.extend(y_validation.tolist())
        mlp_pred.extend(mlp_predictions.tolist())

        rf_true.extend(y_validation.tolist())
        rf_pred.extend(rf_predictions.tolist())

        row = {"fold": fold_number}

        for metric in [
            "accuracy",
            "precision_macro",
            "recall_macro",
            "f1_macro",
            "false_alarm_rate",
            "attack_miss_rate",
        ]:
            row[f"MLP_{metric}"] = mlp_metrics[metric]
            row[f"RF_{metric}"] = rf_metrics[metric]

        row["accuracy_difference_MLP_minus_RF"] = (
            mlp_metrics["accuracy"] - rf_metrics["accuracy"]
        )

        fold_rows.append(row)

        print(
            f"MLP accuracy: {mlp_metrics['accuracy'] * 100:.4f}%"
        )
        print(
            f"RF accuracy:  {rf_metrics['accuracy'] * 100:.4f}%"
        )

    # Save paired fold results
    fold_df = pd.DataFrame(fold_rows)
    fold_df.to_csv(
        RESULT_DIR / "paired_fold_results.csv",
        index=False
    )

    # Calculate paired t-test on fold accuracies
    t_statistic, p_value = ttest_rel(
        mlp_accuracies,
        rf_accuracies
    )

    differences = np.array(mlp_accuracies) - np.array(rf_accuracies)

    comparison = {
        "method": "Paired t-test",
        "metric": "Accuracy",
        "number_of_pairs": N_SPLITS,
        "degrees_of_freedom": N_SPLITS - 1,
        "MLP_mean_accuracy_percent": float(
            np.mean(mlp_accuracies) * 100
        ),
        "RF_mean_accuracy_percent": float(
            np.mean(rf_accuracies) * 100
        ),
        "mean_difference_percentage_points": float(
            np.mean(differences) * 100
        ),
        "t_statistic": float(t_statistic),
        "p_value": float(p_value),
        "significance_level": 0.05,
        "significant_at_0.05": bool(p_value < 0.05),
        "interpretation": (
            "Statistically significant difference detected."
            if p_value < 0.05
            else "No statistically significant difference detected."
        ),
        "limitation": (
            "Only five CV folds were used. Fold scores are dependent "
            "because training sets overlap. Interpret the conventional "
            "paired t-test cautiously."
        ),
    }

    with open(
        RESULT_DIR / "paired_t_test_results.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(comparison, file, indent=4)

    pd.DataFrame([comparison]).to_csv(
        RESULT_DIR / "paired_t_test_results.csv",
        index=False
    )

    # Pooled classification reports
    for name, true_values, predictions in [
        ("MLP", mlp_true, mlp_pred),
        ("RF", rf_true, rf_pred),
    ]:
        matrix = confusion_matrix(
            true_values, predictions, labels=LABELS
        )

        pd.DataFrame(
            matrix,
            index=CLASS_NAMES,
            columns=CLASS_NAMES
        ).to_csv(
            RESULT_DIR / f"{name.lower()}_confusion_matrix.csv"
        )

        report = classification_report(
            true_values,
            predictions,
            labels=LABELS,
            target_names=CLASS_NAMES,
            output_dict=True,
            zero_division=0,
        )

        pd.DataFrame(report).transpose().to_csv(
            RESULT_DIR / f"{name.lower()}_classification_report.csv"
        )

    print("\n==============================================")
    print("PAIRED T-TEST RESULTS")
    print("==============================================")
    print(f"MLP mean accuracy: {np.mean(mlp_accuracies) * 100:.4f}%")
    print(f"RF mean accuracy:  {np.mean(rf_accuracies) * 100:.4f}%")
    print(f"Mean difference:   {np.mean(differences) * 100:.4f} percentage points")
    print(f"t-statistic:       {t_statistic:.6f}")
    print(f"p-value:           {p_value:.6f}")
    print(f"Significant at 0.05: {p_value < 0.05}")

    print("\nResults saved in:")
    print(RESULT_DIR)


if __name__ == "__main__":
    main()
